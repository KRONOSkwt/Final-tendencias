"""Unit and integration tests for cleaning, leakage prevention, and API inference."""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from ml.config import FEATURE_COLS, METRICS_DIR
from ml.preprocessing import clean_flow_dataframe, deduplicate_and_purge_overlap


def _make_raw_row(idx: int, label: int = 0, attack_cat: str = "Normal", **overrides) -> dict:
    row = {col: 1 for col in FEATURE_COLS}
    row.update(
        {
            "id": idx,
            "proto": "tcp",
            "service": "-",
            "state": "FIN",
            "is_ftp_login": 0,
            "is_sm_ips_ports": 0,
            "attack_cat": attack_cat,
            "label": label,
        }
    )
    row.update(overrides)
    return row


def test_clean_flow_dataframe_normalizes_service_and_flags() -> None:
    raw = pd.DataFrame([_make_raw_row(1, is_ftp_login=4, is_sm_ips_ports=2, service="-")])
    cleaned = clean_flow_dataframe(raw, include_targets=True)
    assert "id" not in cleaned.columns
    assert cleaned.loc[0, "service"] == "none"
    assert cleaned.loc[0, "is_ftp_login"] == 1
    assert cleaned.loc[0, "is_sm_ips_ports"] == 1


def test_deduplicate_and_purge_overlap_eliminates_leakage() -> None:
    shared = _make_raw_row(1, dur=0.5, sbytes=120)
    unique_test = _make_raw_row(2, dur=3.2, sbytes=900, label=1, attack_cat="Exploits")
    raw_train = pd.DataFrame([shared, _make_raw_row(99, dur=0.5, sbytes=120)])
    raw_test = pd.DataFrame([_make_raw_row(50, dur=0.5, sbytes=120), unique_test, unique_test])

    clean_tr, clean_te, audit = deduplicate_and_purge_overlap(raw_train, raw_test)
    assert len(clean_tr) == 1
    assert len(clean_te) == 1
    assert audit["cleaned"]["test_overlap_purged"] == 1
    assert np.isclose(clean_te.loc[0, "dur"], 3.2)


def test_api_health_bi_report_and_predict() -> None:
    if not (METRICS_DIR / "bi_report.json").exists():
        return
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["artifacts_loaded"] is True

        report = client.get("/api/bi-report")
        assert report.status_code == 200
        data = report.json()
        assert "lightgbm" in data["models"]
        assert "autoencoder" in data["models"]
        assert "zero_day_experiment" in data

        samples = client.get("/api/samples")
        assert samples.status_code == 200
        first = samples.json()[0]

        pred = client.post("/api/predict", json={"features": first["features"]})
        assert pred.status_code == 200
        body = pred.json()
        assert 0.0 <= body["lightgbm_probability"] <= 1.0
        assert body["autoencoder_mse"] >= 0.0
        assert len(body["top_shap_drivers"]) == 6
