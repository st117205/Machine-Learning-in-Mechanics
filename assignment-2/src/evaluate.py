"""Metrics, threshold selection and error summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict

from .models import CV

COST_FP = 10
COST_FN = 500


def score_method(estimator) -> str:
    if hasattr(estimator, "predict_proba"):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    return "predict"


def predict_scores(estimator, x) -> np.ndarray:
    """Continuous scores for ROC, PR and threshold analysis."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(x))[:, 1]
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x)).ravel()
    return np.asarray(estimator.predict(x), dtype=float)


def default_threshold(estimator) -> float:
    return 0.5 if hasattr(estimator, "predict_proba") else 0.0


def threshold_curve(y_true, scores, cost_fp: int = COST_FP, cost_fn: int = COST_FN) -> pd.DataFrame:
    """Score every candidate threshold, including the all-negative rule."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 401)))
    candidates = np.concatenate(
        ([float(scores.min()) - 1e-12], candidates, [float(scores.max()) + 1e-12])
    )
    rows = []
    for threshold in candidates:
        predicted = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(threshold),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "cost": float(cost_fp * fp + cost_fn * fn),
                "accuracy": float(accuracy_score(y_true, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
                "precision": float(precision_score(y_true, predicted, zero_division=0)),
                "recall": float(recall_score(y_true, predicted, zero_division=0)),
                "f1": float(f1_score(y_true, predicted, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def best_cost_threshold(y_true, scores):
    """Choose the cheapest threshold on out-of-fold scores only."""
    curve = threshold_curve(y_true, scores)
    ordered = curve.sort_values(
        ["cost", "f1", "balanced_accuracy"],
        ascending=[True, False, False],
    )
    row = ordered.iloc[0]
    return float(row["threshold"]), row, curve


def metrics_at_threshold(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "cost": float(COST_FP * fp + COST_FN * fn),
    }


def oof_scores(estimator, x, y) -> np.ndarray:
    """Out-of-fold scores; the model is refitted inside every fold."""
    method = score_method(estimator)
    scores = cross_val_predict(estimator, x, y, cv=CV, method=method, n_jobs=1)
    scores = np.asarray(scores)
    if scores.ndim == 2:
        scores = scores[:, 1]
    return scores.ravel()


def confusion_counts(metrics: dict) -> dict:
    return {key: metrics[key] for key in ["tn", "fp", "fn", "tp"]}


def error_feature_shift(
    x: pd.DataFrame,
    y_true,
    scores,
    threshold: float,
    top_n: int = 12,
) -> pd.DataFrame:
    """Describe which anonymized features differ most between error groups.

    The comparison is descriptive. Feature names are withheld by Scania, so
    the result gives directions, not physical mechanisms.
    """
    y_true = np.asarray(y_true, dtype=int)
    predicted = (np.asarray(scores) >= threshold).astype(int)
    filled = x.fillna(x.median(numeric_only=True))
    scale = filled.quantile(0.75) - filled.quantile(0.25)
    scale = scale.replace(0, np.nan)
    rows = []
    for left_name, left_mask, right_name, right_mask in [
        ("FN", (y_true == 1) & (predicted == 0), "TP", (y_true == 1) & (predicted == 1)),
        ("FP", (y_true == 0) & (predicted == 1), "TN", (y_true == 0) & (predicted == 0)),
    ]:
        if left_mask.sum() == 0 or right_mask.sum() == 0:
            continue
        left_median = filled.loc[left_mask].median()
        right_median = filled.loc[right_mask].median()
        effect = ((left_median - right_median) / scale).replace([np.inf, -np.inf], np.nan)
        for feature in effect.abs().sort_values(ascending=False).head(top_n).index:
            rows.append(
                {
                    "group": left_name,
                    "feature": feature,
                    "median_error": float(left_median[feature]),
                    "median_reference": float(right_median[feature]),
                    "robust_shift": float(effect[feature]),
                    "n_error": int(left_mask.sum()),
                    "n_reference": int(right_mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def permutation_table(estimator, x, y, n_repeats: int = 5, random_state: int = 42) -> pd.DataFrame:
    result = permutation_importance(
        estimator,
        x,
        y,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "feature": x.columns,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    )
    return table.sort_values("importance", ascending=False).reset_index(drop=True)
