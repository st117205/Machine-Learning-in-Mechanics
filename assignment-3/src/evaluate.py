from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler


def scores_from_estimator(model, X):
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)
        return s[:, 1]
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        s = np.asarray(s)
        if s.ndim > 1:
            s = s[:, 1]
        return s
    # fallback
    return model.predict(X).astype(float)


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }
    # AUCs are threshold-independent but useful to carry around
    try:
        out["roc_auc"] = roc_auc_score(y_true, scores)
    except Exception:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = average_precision_score(y_true, scores)
    except Exception:
        out["pr_auc"] = float("nan")
    return out


def evaluate_model(name, model, X, y, threshold: float) -> dict:
    scores = scores_from_estimator(model, X)
    m = threshold_metrics(y, scores, threshold)
    m["model"] = name
    return m, scores


def choose_threshold(y_true, scores, strategy: str = "f1") -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    # candidate thresholds from quantiles / unique scores
    uniq = np.unique(scores)
    if len(uniq) > 400:
        qs = np.linspace(0, 1, 401)
        cand = np.unique(np.quantile(scores, qs))
    else:
        cand = uniq
    best_t = 0.5
    best_val = -1.0
    best_rec = -1.0
    for t in cand:
        pred = (scores >= t).astype(int)
        if strategy == "f1":
            val = f1_score(y_true, pred, zero_division=0)
            rec = recall_score(y_true, pred, zero_division=0)
            # tie-breaker: higher recall, then threshold closer to median
            if (val > best_val) or (val == best_val and rec > best_rec):
                best_val, best_rec, best_t = val, rec, float(t)
        elif strategy == "balanced_accuracy":
            val = balanced_accuracy_score(y_true, pred)
            if val > best_val:
                best_val, best_t = val, float(t)
    return float(best_t)


def roc_pr_curves(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc_score(y_true, scores),
        "precision": prec,
        "recall": rec,
        "pr_auc": average_precision_score(y_true, scores),
    }


def threshold_curve(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    uniq = np.unique(scores)
    if len(uniq) > 300:
        cand = np.unique(np.quantile(scores, np.linspace(0, 1, 301)))
    else:
        cand = uniq
    rows = []
    for t in cand:
        pred = (scores >= t).astype(int)
        rows.append({
            "threshold": float(t),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        })
    return pd.DataFrame(rows)


def fit_evaluation_scaler(X_train):
    """Масштаб, в котором сравниваются исходные и восстановленные признаки."""
    return StandardScaler().fit(np.asarray(X_train, dtype=float))


def standardized_reconstruction_mse(X_original, X_reconstructed, scaler) -> np.ndarray:
    """MSE по строкам после приведения обеих матриц к одной шкале.

    Масштаб берётся только по обучающей части. Все методы сжатия сравниваются
    в одних и тех же стандартизованных единицах, независимо от того, было ли
    стандартизовано само сжатие.
    """
    original = np.asarray(X_original, dtype=float)
    reconstructed = np.asarray(X_reconstructed, dtype=float)
    if original.shape != reconstructed.shape:
        raise ValueError("Исходные и восстановленные данные должны иметь форму")
    return np.mean(
        (scaler.transform(original) - scaler.transform(reconstructed)) ** 2,
        axis=1,
    )
