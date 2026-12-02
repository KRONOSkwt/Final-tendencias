"""Shared evaluation metrics and BI curve serialization helpers."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: np.ndarray, y_scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute security-oriented classification metrics at a decision threshold."""
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = max(int(tn + fp + fn + tp), 1)
    fpr = float(fp / max(fp + tn, 1))
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "pr_auc": float(average_precision_score(y_true, y_scores)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((tp + tn) / total),
        "false_positive_rate": fpr,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def downsample_curve(
    x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 120
) -> list[dict[str, float]]:
    """Downsample curve coordinates evenly for lightweight frontend plotting."""
    if len(x_vals) <= max_points:
        indices = np.arange(len(x_vals))
    else:
        indices = np.linspace(0, len(x_vals) - 1, max_points, dtype=int)
    return [
        {"x": round(float(x_vals[i]), 5), "y": round(float(y_vals[i]), 5)}
        for i in indices
    ]


def compute_curves(y_true: np.ndarray, y_scores: np.ndarray) -> dict[str, Any]:
    """Compute downsampled ROC and Precision-Recall curves."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    return {
        "roc": downsample_curve(fpr, tpr),
        "pr": downsample_curve(recall[::-1], precision[::-1]),
    }


def compute_threshold_sweep(
    y_true: np.ndarray, y_scores: np.ndarray, quantiles: np.ndarray | None = None
) -> list[dict[str, float]]:
    """Evaluate precision, recall, F1, and FPR across score thresholds."""
    if quantiles is None:
        quantiles = np.linspace(0.05, 0.95, 19)

    thresholds = np.unique(np.quantile(y_scores, quantiles))
    rows: list[dict[str, float]] = []
    for thr in thresholds:
        metrics = compute_binary_metrics(y_true, y_scores, float(thr))
        rows.append(
            {
                "threshold": round(float(thr), 5),
                "recall": round(metrics["recall"], 4),
                "precision": round(metrics["precision"], 4),
                "f1": round(metrics["f1"], 4),
                "fpr": round(metrics["false_positive_rate"], 4),
            }
        )
    return rows


def compute_per_category_detection(
    attack_categories: pd.Series,
    y_scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Compute detection rate (recall on attacks, specificity on Normal) per category."""
    y_pred = (y_scores >= threshold).astype(int)
    frame = pd.DataFrame(
        {"attack_cat": attack_categories.to_numpy(), "pred": y_pred}
    )
    results: list[dict[str, Any]] = []
    for category, group in frame.groupby("attack_cat"):
        total = int(len(group))
        flagged = int(group["pred"].sum())
        if category == "Normal":
            rate = float((total - flagged) / max(total, 1))
            metric_name = "specificity"
        else:
            rate = float(flagged / max(total, 1))
            metric_name = "detection_rate"
        results.append(
            {
                "category": str(category),
                "count": total,
                "flagged_as_attack": flagged,
                "rate": round(rate, 4),
                "metric_type": metric_name,
            }
        )
    results.sort(key=lambda item: (item["category"] == "Normal", -item["count"]))
    return results
