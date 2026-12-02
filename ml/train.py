"""End-to-end hybrid IDS training, zero-day experiment, and BI artifact export."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import xgboost as xgb

from ml.config import (
    BINARY_TARGET,
    FEATURE_COLS,
    FEATURE_DESCRIPTIONS,
    METRICS_DIR,
    MODELS_DIR,
    MULTICLASS_TARGET,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_TEST_PATH,
    RAW_TRAIN_PATH,
    ZERO_DAY_CATEGORY,
)
from ml.metrics import (
    compute_binary_metrics,
    compute_curves,
    compute_per_category_detection,
    compute_threshold_sweep,
)
from ml.models import (
    AutoencoderTrainConfig,
    compute_reconstruction_errors,
    train_autoencoder,
)
from ml.preprocessing import (
    build_autoencoder_preprocessor,
    build_tree_preprocessor,
    deduplicate_and_purge_overlap,
)


def _calibrate_f1_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Select decision threshold maximizing F1 on validation predictions."""
    candidates = np.linspace(0.15, 0.85, 71)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        metrics = compute_binary_metrics(y_true, y_scores, float(thr))
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_thr = float(thr)
    return round(best_thr, 4)


def _build_histogram_bins(
    normal_scores: np.ndarray, attack_scores: np.ndarray, bins: int = 30
) -> list[dict[str, Any]]:
    """Build capped density histogram comparing normal vs attack reconstruction errors."""
    upper = float(np.quantile(np.concatenate([normal_scores, attack_scores]), 0.97))
    upper = max(upper, 1e-3)
    edges = np.linspace(0.0, upper, bins + 1)

    norm_clipped = np.clip(normal_scores, 0.0, upper)
    atk_clipped = np.clip(attack_scores, 0.0, upper)
    norm_hist, _ = np.histogram(norm_clipped, bins=edges, density=False)
    atk_hist, _ = np.histogram(atk_clipped, bins=edges, density=False)

    norm_total = max(int(norm_hist.sum()), 1)
    atk_total = max(int(atk_hist.sum()), 1)
    result: list[dict[str, Any]] = []
    for idx in range(bins):
        result.append(
            {
                "bin_start": round(float(edges[idx]), 4),
                "bin_end": round(float(edges[idx + 1]), 4),
                "normal_pct": round(float(norm_hist[idx] / norm_total), 5),
                "attack_pct": round(float(atk_hist[idx] / atk_total), 5),
            }
        )
    return result


def _compute_shap_summary(
    model: Any,
    x_test_tree: pd.DataFrame,
    y_test: np.ndarray,
    sample_size: int = 1500,
) -> list[dict[str, Any]]:
    """Compute mean absolute SHAP importance on a stratified test sample."""
    _, x_sample, _, _ = train_test_split(
        x_test_tree,
        y_test,
        test_size=min(sample_size, len(x_test_tree)),
        stratify=y_test,
        random_state=RANDOM_SEED,
    )
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_sample)
    if isinstance(shap_values, list):
        shap_matrix = np.asarray(shap_values[1])
    else:
        shap_matrix = np.asarray(shap_values)
        if shap_matrix.ndim == 3:
            shap_matrix = shap_matrix[:, :, 1]

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    mean_signed = np.mean(shap_matrix, axis=0)
    ranking = np.argsort(mean_abs)[::-1][:15]

    items: list[dict[str, Any]] = []
    for idx in ranking:
        feat_name = str(x_sample.columns[idx])
        items.append(
            {
                "feature": feat_name,
                "description": FEATURE_DESCRIPTIONS.get(
                    feat_name, "Network flow metric"
                ),
                "mean_abs_shap": round(float(mean_abs[idx]), 5),
                "mean_signed_shap": round(float(mean_signed[idx]), 5),
            }
        )
    return items


def _export_sample_flows(clean_test: pd.DataFrame) -> list[dict[str, Any]]:
    """Export representative real unseen flows across all categories for live testing."""
    samples: list[dict[str, Any]] = []
    rng = np.random.default_rng(RANDOM_SEED)
    for category, group in clean_test.groupby(MULTICLASS_TARGET):
        take = 15 if category == "Normal" else min(10, len(group))
        picked_idx = rng.choice(group.index.to_numpy(), size=take, replace=False)
        for idx in picked_idx:
            row = clean_test.loc[idx]
            flow = {col: row[col].item() if hasattr(row[col], "item") else row[col] for col in FEATURE_COLS}
            samples.append(
                {
                    "sample_id": f"{str(category).lower()}-{int(idx)}",
                    "true_label": int(row[BINARY_TARGET]),
                    "true_category": str(row[MULTICLASS_TARGET]),
                    "features": flow,
                }
            )
    return samples


def run_training_pipeline() -> dict[str, Any]:
    """Execute cleaning, model training, evaluation, and artifact generation."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and cleaning UNSW-NB15 splits...")
    raw_train = pd.read_csv(RAW_TRAIN_PATH)
    raw_test = pd.read_csv(RAW_TEST_PATH)
    clean_train, clean_test, audit = deduplicate_and_purge_overlap(raw_train, raw_test)

    clean_train.to_csv(PROCESSED_DATA_DIR / "clean_train.csv.gz", index=False, compression="gzip")
    clean_test.to_csv(PROCESSED_DATA_DIR / "clean_test.csv.gz", index=False, compression="gzip")

    # Stratified train/val split strictly within training data (never touching test).
    train_fit, train_val = train_test_split(
        clean_train,
        test_size=0.15,
        stratify=clean_train[MULTICLASS_TARGET],
        random_state=RANDOM_SEED,
    )

    print("[2/6] Fitting preprocessors...")
    tree_prep = build_tree_preprocessor()
    x_fit_tree = pd.DataFrame(
        tree_prep.fit_transform(train_fit[FEATURE_COLS]),
        columns=FEATURE_COLS,
    )
    x_val_tree = pd.DataFrame(
        tree_prep.transform(train_val[FEATURE_COLS]),
        columns=FEATURE_COLS,
    )
    x_test_tree = pd.DataFrame(
        tree_prep.transform(clean_test[FEATURE_COLS]),
        columns=FEATURE_COLS,
    )

    y_fit_bin = train_fit[BINARY_TARGET].to_numpy()
    y_val_bin = train_val[BINARY_TARGET].to_numpy()
    y_test_bin = clean_test[BINARY_TARGET].to_numpy()

    pos_weight = float((y_fit_bin == 0).sum() / max((y_fit_bin == 1).sum(), 1))

    print("[3/6] Training LightGBM and XGBoost binary classifiers...")
    lgbm_bin = lgb.LGBMClassifier(
        n_estimators=700,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=100000,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        scale_pos_weight=pos_weight,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_bin.fit(
        x_fit_tree,
        y_fit_bin,
        eval_set=[(x_val_tree, y_val_bin)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    xgb_bin = xgb.XGBClassifier(
        n_estimators=700,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_bin.fit(
        x_fit_tree,
        y_fit_bin,
        eval_set=[(x_val_tree, y_val_bin)],
        verbose=False,
    )

    lgbm_val_scores = lgbm_bin.predict_proba(x_val_tree)[:, 1]
    xgb_val_scores = xgb_bin.predict_proba(x_val_tree)[:, 1]
    lgbm_thr = _calibrate_f1_threshold(y_val_bin, lgbm_val_scores)
    xgb_thr = _calibrate_f1_threshold(y_val_bin, xgb_val_scores)

    lgbm_test_scores = lgbm_bin.predict_proba(x_test_tree)[:, 1]
    xgb_test_scores = xgb_bin.predict_proba(x_test_tree)[:, 1]

    print("[4/6] Training LightGBM multiclass classifier and computing SHAP...")
    cat_encoder = LabelEncoder()
    y_fit_multi = cat_encoder.fit_transform(train_fit[MULTICLASS_TARGET])
    y_val_multi = cat_encoder.transform(train_val[MULTICLASS_TARGET])
    y_test_multi = cat_encoder.transform(clean_test[MULTICLASS_TARGET])

    lgbm_multi = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(cat_encoder.classes_),
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=47,
        class_weight="balanced",
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_multi.fit(
        x_fit_tree,
        y_fit_multi,
        eval_set=[(x_val_tree, y_val_multi)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    multi_preds = lgbm_multi.predict(x_test_tree)
    multi_report = classification_report(
        y_test_multi,
        multi_preds,
        target_names=list(cat_encoder.classes_),
        output_dict=True,
        zero_division=0,
    )
    multi_cm = confusion_matrix(y_test_multi, multi_preds).tolist()

    lgbm_metrics = compute_binary_metrics(y_test_bin, lgbm_test_scores, lgbm_thr)
    xgb_metrics = compute_binary_metrics(y_test_bin, xgb_test_scores, xgb_thr)
    winner_name = "LightGBM" if lgbm_metrics["pr_auc"] >= xgb_metrics["pr_auc"] else "XGBoost"
    winner_model = lgbm_bin if winner_name == "LightGBM" else xgb_bin
    shap_summary = _compute_shap_summary(winner_model, x_test_tree, y_test_bin)

    print("[5/6] Training PyTorch Autoencoder exclusively on normal traffic...")
    ae_prep = build_autoencoder_preprocessor()
    fit_normal_df = train_fit.loc[train_fit[BINARY_TARGET] == 0, FEATURE_COLS]
    val_normal_df = train_val.loc[train_val[BINARY_TARGET] == 0, FEATURE_COLS]

    x_fit_ae = ae_prep.fit_transform(fit_normal_df)
    x_val_ae_normal = ae_prep.transform(val_normal_df)
    x_test_ae = ae_prep.transform(clean_test[FEATURE_COLS])

    ae_config = AutoencoderTrainConfig()
    ae_model, ae_history = train_autoencoder(x_fit_ae, x_val_ae_normal, ae_config)

    val_normal_errors = compute_reconstruction_errors(ae_model, x_val_ae_normal)
    # Calibrate threshold strictly on unseen normal validation flows (90th percentile).
    ae_threshold = float(np.quantile(val_normal_errors, 0.90))
    ae_test_errors = compute_reconstruction_errors(ae_model, x_test_ae)

    ae_metrics = compute_binary_metrics(y_test_bin, ae_test_errors, ae_threshold)
    ae_curves = compute_curves(y_test_bin, ae_test_errors)
    ae_sweep = compute_threshold_sweep(
        y_test_bin, ae_test_errors, quantiles=np.linspace(0.30, 0.96, 23)
    )
    ae_histogram = _build_histogram_bins(
        ae_test_errors[y_test_bin == 0], ae_test_errors[y_test_bin == 1]
    )

    print(f"[6/6] Running zero-day holdout experiment (held out: {ZERO_DAY_CATEGORY})...")
    fit_no_zd = train_fit[train_fit[MULTICLASS_TARGET] != ZERO_DAY_CATEGORY]
    val_no_zd = train_val[train_val[MULTICLASS_TARGET] != ZERO_DAY_CATEGORY]
    x_fit_zd = pd.DataFrame(tree_prep.transform(fit_no_zd[FEATURE_COLS]), columns=FEATURE_COLS)
    x_val_zd = pd.DataFrame(tree_prep.transform(val_no_zd[FEATURE_COLS]), columns=FEATURE_COLS)
    y_fit_zd = fit_no_zd[BINARY_TARGET].to_numpy()
    y_val_zd = val_no_zd[BINARY_TARGET].to_numpy()

    zd_lgbm = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    zd_lgbm.fit(
        x_fit_zd,
        y_fit_zd,
        eval_set=[(x_val_zd, y_val_zd)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )

    zd_mask = (clean_test[MULTICLASS_TARGET] == ZERO_DAY_CATEGORY).to_numpy()
    normal_mask = (clean_test[BINARY_TARGET] == 0).to_numpy()

    zd_sup_scores = zd_lgbm.predict_proba(x_test_tree[zd_mask])[:, 1]
    zd_sup_detected = int((zd_sup_scores >= lgbm_thr).sum())
    zd_ae_detected = int((ae_test_errors[zd_mask] >= ae_threshold).sum())

    # Hybrid OR-gate: alert if either supervised specialist OR unsupervised AE triggers.
    hybrid_sup_pred = (lgbm_test_scores >= lgbm_thr)
    hybrid_ae_pred = (ae_test_errors >= ae_threshold)
    hybrid_zd_detected = int(( (zd_sup_scores >= lgbm_thr) | (ae_test_errors[zd_mask] >= ae_threshold) ).sum())
    hybrid_all_pred = (hybrid_sup_pred | hybrid_ae_pred).astype(int)
    hybrid_recall = float(((hybrid_all_pred == 1) & (y_test_bin == 1)).sum() / max((y_test_bin == 1).sum(), 1))
    hybrid_fpr = float(((hybrid_all_pred == 1) & (y_test_bin == 0)).sum() / max((y_test_bin == 0).sum(), 1))

    # Persist trained models for live inference API.
    joblib.dump(tree_prep, MODELS_DIR / "tree_preprocessor.joblib")
    joblib.dump(lgbm_bin, MODELS_DIR / "lgbm_binary.joblib")
    joblib.dump(xgb_bin, MODELS_DIR / "xgb_binary.joblib")
    joblib.dump(lgbm_multi, MODELS_DIR / "lgbm_multiclass.joblib")
    joblib.dump(cat_encoder, MODELS_DIR / "label_encoder.joblib")
    joblib.dump(ae_prep, MODELS_DIR / "ae_preprocessor.joblib")
    torch.save(
        {
            "state_dict": ae_model.state_dict(),
            "input_dim": ae_model.input_dim,
            "latent_dim": ae_model.latent_dim,
            "threshold": ae_threshold,
            "val_normal_p50": float(np.quantile(val_normal_errors, 0.50)),
            "val_normal_p90": ae_threshold,
            "val_normal_p95": float(np.quantile(val_normal_errors, 0.95)),
            "val_normal_p99": float(np.quantile(val_normal_errors, 0.99)),
        },
        MODELS_DIR / "autoencoder.pt",
    )
    model_metadata = {
        "winner_binary_model": winner_name,
        "lgbm_threshold": lgbm_thr,
        "xgb_threshold": xgb_thr,
        "ae_threshold": ae_threshold,
        "feature_cols": FEATURE_COLS,
        "categorical_cols": ["proto", "service", "state"],
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    # Save BI report and sample flows.
    bi_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "UNSW-NB15",
        "data_audit": audit,
        "models": {
            "lightgbm": {
                "paradigm": "Supervised Gradient Boosting",
                "hyperparameters": {
                    "n_estimators_used": int(lgbm_bin.best_iteration_ or lgbm_bin.n_estimators),
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "scale_pos_weight": round(pos_weight, 4),
                },
                "metrics": lgbm_metrics,
                "curves": compute_curves(y_test_bin, lgbm_test_scores),
                "threshold_sweep": compute_threshold_sweep(
                    y_test_bin, lgbm_test_scores, quantiles=np.linspace(0.10, 0.90, 17)
                ),
                "per_category": compute_per_category_detection(
                    clean_test[MULTICLASS_TARGET], lgbm_test_scores, lgbm_thr
                ),
            },
            "xgboost": {
                "paradigm": "Supervised Gradient Boosting",
                "hyperparameters": {
                    "n_estimators_used": int(xgb_bin.best_iteration + 1 if hasattr(xgb_bin, "best_iteration") else 700),
                    "learning_rate": 0.05,
                    "max_depth": 8,
                    "scale_pos_weight": round(pos_weight, 4),
                },
                "metrics": xgb_metrics,
                "curves": compute_curves(y_test_bin, xgb_test_scores),
                "threshold_sweep": compute_threshold_sweep(
                    y_test_bin, xgb_test_scores, quantiles=np.linspace(0.10, 0.90, 17)
                ),
                "per_category": compute_per_category_detection(
                    clean_test[MULTICLASS_TARGET], xgb_test_scores, xgb_thr
                ),
            },
            "autoencoder": {
                "paradigm": "Unsupervised Deep Learning (Normal-Only)",
                "hyperparameters": {
                    "architecture": f"{ae_model.input_dim}-64-32-{ae_model.latent_dim}-32-64-{ae_model.input_dim}",
                    "epochs_trained": len(ae_history),
                    "learning_rate": ae_config.learning_rate,
                    "threshold_calibration": "90th percentile of unseen normal validation MSE",
                },
                "metrics": ae_metrics,
                "curves": ae_curves,
                "threshold_sweep": ae_sweep,
                "per_category": compute_per_category_detection(
                    clean_test[MULTICLASS_TARGET], ae_test_errors, ae_threshold
                ),
                "training_history": ae_history,
                "error_histogram": ae_histogram,
                "normal_quantiles": {
                    "p50": round(float(np.quantile(val_normal_errors, 0.50)), 5),
                    "p90": round(ae_threshold, 5),
                    "p95": round(float(np.quantile(val_normal_errors, 0.95)), 5),
                    "p99": round(float(np.quantile(val_normal_errors, 0.99)), 5),
                },
            },
        },
        "multiclass": {
            "classes": list(cat_encoder.classes_),
            "macro_f1": round(float(multi_report["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(multi_report["weighted avg"]["f1-score"]), 4),
            "per_class": [
                {
                    "category": cls_name,
                    "precision": round(float(multi_report[cls_name]["precision"]), 4),
                    "recall": round(float(multi_report[cls_name]["recall"]), 4),
                    "f1": round(float(multi_report[cls_name]["f1-score"]), 4),
                    "support": int(multi_report[cls_name]["support"]),
                }
                for cls_name in cat_encoder.classes_
            ],
            "confusion_matrix": multi_cm,
        },
        "shap_global": shap_summary,
        "zero_day_experiment": {
            "held_out_category": ZERO_DAY_CATEGORY,
            "held_out_test_count": int(zd_mask.sum()),
            "normal_test_count": int(normal_mask.sum()),
            "supervised_blind_detected": zd_sup_detected,
            "supervised_blind_recall": round(float(zd_sup_detected / max(int(zd_mask.sum()), 1)), 4),
            "autoencoder_detected": zd_ae_detected,
            "autoencoder_recall": round(float(zd_ae_detected / max(int(zd_mask.sum()), 1)), 4),
            "hybrid_detected": hybrid_zd_detected,
            "hybrid_recall": round(float(hybrid_zd_detected / max(int(zd_mask.sum()), 1)), 4),
            "hybrid_overall_recall": round(hybrid_recall, 4),
            "hybrid_overall_fpr": round(hybrid_fpr, 4),
        },
    }

    (METRICS_DIR / "bi_report.json").write_text(json.dumps(bi_report, indent=2), encoding="utf-8")
    sample_flows = _export_sample_flows(clean_test)
    (METRICS_DIR / "sample_flows.json").write_text(json.dumps(sample_flows, indent=2), encoding="utf-8")

    print("Training pipeline complete. BI report saved to artifacts/metrics/bi_report.json")
    return bi_report


if __name__ == "__main__":
    run_training_pipeline()
