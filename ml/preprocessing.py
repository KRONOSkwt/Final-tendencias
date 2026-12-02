"""Data cleaning, anti-leakage deduplication, and feature preprocessors."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from ml.config import (
    BINARY_TARGET,
    CATEGORICAL_COLS,
    FEATURE_COLS,
    ID_COL,
    MULTICLASS_TARGET,
    NUMERIC_COLS,
    SKEWED_NUMERIC_COLS,
)


def _log1p_clip(values: np.ndarray) -> np.ndarray:
    """Apply log1p safely to non-negative heavy-tailed network counters."""
    return np.log1p(np.clip(values, a_min=0.0, a_max=None))


def _clip_scaled(values: np.ndarray) -> np.ndarray:
    """Bound z-scores to prevent extreme numerical outliers from overflowing MSE."""
    return np.clip(values, -25.0, 25.0)


def clean_flow_dataframe(df: pd.DataFrame, include_targets: bool = True) -> pd.DataFrame:
    """Normalize raw UNSW-NB15 flows and fix documented upstream quirks."""
    cleaned = df.copy()
    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    for col in CATEGORICAL_COLS:
        series = cleaned[col].astype("string").str.strip().fillna("unknown")
        if col == "service":
            series = series.replace("-", "none")
        cleaned[col] = series.astype(str)

    for col in NUMERIC_COLS:
        series = pd.to_numeric(cleaned[col], errors="coerce")
        series = series.replace([np.inf, -np.inf], np.nan)
        cleaned[col] = series

    # Upstream extraction records values > 1 (e.g. 2, 4) for boolean flag is_ftp_login.
    cleaned["is_ftp_login"] = (cleaned["is_ftp_login"].fillna(0) > 0).astype(int)
    cleaned["is_sm_ips_ports"] = (cleaned["is_sm_ips_ports"].fillna(0) > 0).astype(int)

    if include_targets:
        cleaned[BINARY_TARGET] = cleaned[BINARY_TARGET].astype(int)
        cleaned[MULTICLASS_TARGET] = (
            cleaned[MULTICLASS_TARGET].astype("string").str.strip().fillna("Normal").astype(str)
        )
        ordered_cols = FEATURE_COLS + [MULTICLASS_TARGET, BINARY_TARGET]
    else:
        ordered_cols = FEATURE_COLS

    return cleaned[ordered_cols]


def deduplicate_and_purge_overlap(
    raw_train: pd.DataFrame, raw_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Deduplicate splits and remove exact train feature vectors from test."""
    train_clean = clean_flow_dataframe(raw_train, include_targets=True)
    test_clean = clean_flow_dataframe(raw_test, include_targets=True)

    train_dedup = train_clean.drop_duplicates().reset_index(drop=True)
    test_dedup = test_clean.drop_duplicates().reset_index(drop=True)

    # Identify exact feature-vector matches present in training data.
    train_keys = pd.util.hash_pandas_object(train_dedup[FEATURE_COLS], index=False)
    test_keys = pd.util.hash_pandas_object(test_dedup[FEATURE_COLS], index=False)
    overlap_mask = test_keys.isin(set(train_keys.tolist()))
    test_strict = test_dedup.loc[~overlap_mask].reset_index(drop=True)

    audit: dict[str, Any] = {
        "raw": {
            "train_rows": int(len(raw_train)),
            "test_rows": int(len(raw_test)),
            "train_nulls": int(raw_train.isna().sum().sum()),
            "test_nulls": int(raw_test.isna().sum().sum()),
            "train_attack_rate": float(raw_train[BINARY_TARGET].mean()),
            "test_attack_rate": float(raw_test[BINARY_TARGET].mean()),
        },
        "cleaned": {
            "train_rows_after_dedup": int(len(train_dedup)),
            "train_duplicates_removed": int(len(raw_train) - len(train_dedup)),
            "test_rows_after_dedup": int(len(test_dedup)),
            "test_duplicates_removed": int(len(raw_test) - len(test_dedup)),
            "test_overlap_purged": int(overlap_mask.sum()),
            "test_rows_final": int(len(test_strict)),
            "train_attack_rate": float(train_dedup[BINARY_TARGET].mean()),
            "test_attack_rate": float(test_strict[BINARY_TARGET].mean()),
        },
        "categories": {
            "train_raw": raw_train[MULTICLASS_TARGET].value_counts().to_dict(),
            "train_clean": train_dedup[MULTICLASS_TARGET].value_counts().to_dict(),
            "test_raw": raw_test[MULTICLASS_TARGET].value_counts().to_dict(),
            "test_clean": test_strict[MULTICLASS_TARGET].value_counts().to_dict(),
        },
        "cleaning_rules": [
            "Dropped synthetic row index 'id' to prevent index memorization.",
            "Normalized '-' in 'service' to explicit category 'none'.",
            "Binarized anomalous values (>1) in 'is_ftp_login' and 'is_sm_ips_ports'.",
            "Removed exact duplicate flows within train and test splits.",
            "Purged exact train feature vectors from test split to eliminate leakage.",
            "Enforced unknown-category safety (unseen test states 'ACC', 'CLO').",
        ],
    }
    return train_dedup, test_strict, audit


def build_tree_preprocessor() -> ColumnTransformer:
    """Build 1:1 feature preprocessor for gradient boosted trees and SHAP."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_COLS),
            ("num", num_pipe, NUMERIC_COLS),
        ],
        verbose_feature_names_out=False,
    )


def build_autoencoder_preprocessor() -> ColumnTransformer:
    """Build log-scaled dense preprocessor fit strictly on normal traffic."""
    linear_numeric_cols = [c for c in NUMERIC_COLS if c not in SKEWED_NUMERIC_COLS]

    skewed_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(_log1p_clip, validate=False)),
            ("scaler", StandardScaler()),
            ("clip", FunctionTransformer(_clip_scaled, validate=False)),
        ]
    )
    linear_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clip", FunctionTransformer(_clip_scaled, validate=False)),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=16,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("skewed_num", skewed_pipe, SKEWED_NUMERIC_COLS),
            ("linear_num", linear_pipe, linear_numeric_cols),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )
