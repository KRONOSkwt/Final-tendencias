"""FastAPI application serving UNSW-NB15 BI metrics and live hybrid inference."""

from contextlib import asynccontextmanager
import json
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
import shap
import torch

from api.schemas import PredictRequest, PredictResponse, ShapDriver
from ml.config import FEATURE_COLS, FEATURE_DESCRIPTIONS, METRICS_DIR, MODELS_DIR
from ml.models import NetworkAutoencoder, compute_reconstruction_errors
from ml.preprocessing import clean_flow_dataframe


class HybridModelRegistry:
    """In-memory container for trained models, preprocessors, and BI reports."""

    def __init__(self) -> None:
        self.loaded = False
        self.bi_report: dict[str, Any] = {}
        self.sample_flows: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}
        self.tree_prep: Any = None
        self.lgbm_bin: Any = None
        self.xgb_bin: Any = None
        self.lgbm_multi: Any = None
        self.cat_encoder: Any = None
        self.ae_prep: Any = None
        self.ae_model: NetworkAutoencoder | None = None
        self.explainer: Any = None

    def load(self) -> None:
        """Load trained artifacts from disk."""
        report_path = METRICS_DIR / "bi_report.json"
        samples_path = METRICS_DIR / "sample_flows.json"
        if not report_path.exists():
            raise FileNotFoundError(f"Missing BI report at {report_path}. Run `python -m ml.train` first.")

        self.bi_report = json.loads(report_path.read_text(encoding="utf-8"))
        self.sample_flows = json.loads(samples_path.read_text(encoding="utf-8"))
        self.metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))

        self.tree_prep = joblib.load(MODELS_DIR / "tree_preprocessor.joblib")
        self.lgbm_bin = joblib.load(MODELS_DIR / "lgbm_binary.joblib")
        self.xgb_bin = joblib.load(MODELS_DIR / "xgb_binary.joblib")
        self.lgbm_multi = joblib.load(MODELS_DIR / "lgbm_multiclass.joblib")
        self.cat_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
        self.ae_prep = joblib.load(MODELS_DIR / "ae_preprocessor.joblib")

        ckpt = torch.load(MODELS_DIR / "autoencoder.pt", map_location="cpu", weights_only=True)
        ae_model = NetworkAutoencoder(
            input_dim=int(ckpt["input_dim"]), latent_dim=int(ckpt["latent_dim"])
        )
        ae_model.load_state_dict(ckpt["state_dict"])
        ae_model.eval()
        self.ae_model = ae_model

        winner = self.metadata.get("winner_binary_model", "LightGBM")
        base_model = self.lgbm_bin if winner == "LightGBM" else self.xgb_bin
        self.explainer = shap.TreeExplainer(base_model)
        self.loaded = True


registry = HybridModelRegistry()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if (METRICS_DIR / "bi_report.json").exists():
        registry.load()
    yield


app = FastAPI(
    title="UNSW-NB15 Hybrid IDS API",
    description="Supervised Gradient Boosting + Unsupervised Autoencoder BI & Inference API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_loaded() -> None:
    if not registry.loaded:
        if (METRICS_DIR / "bi_report.json").exists():
            registry.load()
        else:
            raise HTTPException(
                status_code=503,
                detail="Trained artifacts not found. Run `python -m ml.train` first.",
            )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "artifacts_loaded": registry.loaded,
        "dataset": registry.bi_report.get("dataset_name", "UNSW-NB15"),
    }


@app.get("/api/bi-report")
def get_bi_report() -> dict[str, Any]:
    _ensure_loaded()
    return registry.bi_report


@app.get("/api/samples")
def get_sample_flows() -> list[dict[str, Any]]:
    _ensure_loaded()
    return registry.sample_flows


@app.post("/api/predict", response_model=PredictResponse)
def predict_flow(payload: PredictRequest) -> PredictResponse:
    _ensure_loaded()
    assert registry.ae_model is not None

    row = {col: payload.features.get(col, 0) for col in FEATURE_COLS}
    raw_df = pd.DataFrame([row])
    cleaned_df = clean_flow_dataframe(raw_df, include_targets=False)

    x_tree = pd.DataFrame(
        registry.tree_prep.transform(cleaned_df[FEATURE_COLS]),
        columns=FEATURE_COLS,
    )
    lgbm_prob = float(registry.lgbm_bin.predict_proba(x_tree)[0, 1])
    xgb_prob = float(registry.xgb_bin.predict_proba(x_tree)[0, 1])

    sup_thr = float(
        payload.supervised_threshold
        if payload.supervised_threshold is not None
        else registry.metadata["lgbm_threshold"]
    )
    sup_attack = lgbm_prob >= sup_thr

    multi_probs = registry.lgbm_multi.predict_proba(x_tree)[0]
    top_indices = np.argsort(multi_probs)[::-1][:3]
    top_categories = [
        {
            "category": str(registry.cat_encoder.classes_[idx]),
            "probability": round(float(multi_probs[idx]), 4),
        }
        for idx in top_indices
    ]
    predicted_category = str(top_categories[0]["category"])

    x_ae = registry.ae_prep.transform(cleaned_df[FEATURE_COLS])
    ae_mse = float(compute_reconstruction_errors(registry.ae_model, x_ae)[0])
    ae_thr = float(
        payload.autoencoder_threshold
        if payload.autoencoder_threshold is not None
        else registry.metadata["ae_threshold"]
    )
    ae_anomaly = ae_mse >= ae_thr

    shap_vals = registry.explainer.shap_values(x_tree)
    if isinstance(shap_vals, list):
        row_shap = np.asarray(shap_vals[1])[0]
    else:
        arr = np.asarray(shap_vals)
        row_shap = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    top_shap_idx = np.argsort(np.abs(row_shap))[::-1][:6]
    drivers = [
        ShapDriver(
            feature=FEATURE_COLS[idx],
            description=FEATURE_DESCRIPTIONS.get(
                FEATURE_COLS[idx], "Network flow metric"
            ),
            value=cleaned_df.iloc[0][FEATURE_COLS[idx]].item()
            if hasattr(cleaned_df.iloc[0][FEATURE_COLS[idx]], "item")
            else cleaned_df.iloc[0][FEATURE_COLS[idx]],
            shap_value=round(float(row_shap[idx]), 4),
        )
        for idx in top_shap_idx
    ]

    if sup_attack and ae_anomaly:
        verdict = "Confirmed Threat (Supervised + Autoencoder)"
    elif sup_attack:
        verdict = f"Known Attack Pattern ({predicted_category})"
    elif ae_anomaly:
        verdict = "Zero-Day / Behavioral Anomaly (Autoencoder)"
    else:
        verdict = "Normal Network Traffic"

    return PredictResponse(
        hybrid_verdict=verdict,
        hybrid_is_attack=bool(sup_attack or ae_anomaly),
        lightgbm_probability=round(lgbm_prob, 4),
        xgboost_probability=round(xgb_prob, 4),
        supervised_is_attack=bool(sup_attack),
        supervised_threshold=round(sup_thr, 4),
        predicted_category=predicted_category,
        top_categories=top_categories,
        autoencoder_mse=round(ae_mse, 5),
        autoencoder_threshold=round(ae_thr, 5),
        autoencoder_is_anomaly=bool(ae_anomaly),
        top_shap_drivers=drivers,
    )
