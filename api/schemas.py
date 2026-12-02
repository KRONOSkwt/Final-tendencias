"""Pydantic request and response models for the hybrid IDS API."""

from typing import Any
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Single network flow inference request."""

    features: dict[str, Any]
    supervised_threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    autoencoder_threshold: float | None = Field(default=None, gt=0.0)


class ShapDriver(BaseModel):
    """Single local SHAP explanation driver for one network flow."""

    feature: str
    description: str
    value: Any
    shap_value: float


class PredictResponse(BaseModel):
    """Combined supervised, multiclass, and unsupervised prediction output."""

    hybrid_verdict: str
    hybrid_is_attack: bool
    lightgbm_probability: float
    xgboost_probability: float
    supervised_is_attack: bool
    supervised_threshold: float
    predicted_category: str
    top_categories: list[dict[str, float | str]]
    autoencoder_mse: float
    autoencoder_threshold: float
    autoencoder_is_anomaly: bool
    top_shap_drivers: list[ShapDriver]
