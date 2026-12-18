from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

from .models import RANDOM_STATE, make_model


def cv_scores(model, X, y, cv):
    # return out-of-fold scores
    method = "predict_proba"
    if not hasattr(model, "predict_proba"):
        method = "decision_function"
    oof = cross_val_predict(model, X, y, cv=cv, method=method, n_jobs=1)
    oof = np.asarray(oof)
    if oof.ndim == 2:
        oof = oof[:, 1]
    return oof


def cv_pr_auc(model, X, y, cv):
    vals = cross_val_score(model, X, y, cv=cv, scoring="average_precision", n_jobs=1)
    return vals


def tree_complexity_curve(X, y, cv):
    rows = []
    for depth in [2, 3, 4, 5, 6, 8, None]:
        m = make_model("tree", max_depth=depth, min_samples_leaf=5)
        # manual CV to collect train/test scores
        train_scores = []
        val_scores = []
        for tr, va in cv.split(X, y):
            mm = clone(m)
            mm.fit(X.iloc[tr], y.iloc[tr])
            train_scores.append(average_precision_score(y.iloc[tr], score_vec(mm, X.iloc[tr])))
            val_scores.append(average_precision_score(y.iloc[va], score_vec(mm, X.iloc[va])))
        rows.append({
            "param": "max_depth",
            "value": str(depth),
            "value_num": 99 if depth is None else depth,
            "train_pr_auc": float(np.mean(train_scores)),
            "val_pr_auc": float(np.mean(val_scores)),
        })
    for leaf in [1, 2, 5, 10, 20, 40]:
        m = make_model("tree", max_depth=None, min_samples_leaf=leaf)
        train_scores = []
        val_scores = []
        for tr, va in cv.split(X, y):
            mm = clone(m)
            mm.fit(X.iloc[tr], y.iloc[tr])
            train_scores.append(average_precision_score(y.iloc[tr], score_vec(mm, X.iloc[tr])))
            val_scores.append(average_precision_score(y.iloc[va], score_vec(mm, X.iloc[va])))
        rows.append({
            "param": "min_samples_leaf",
            "value": str(leaf),
            "value_num": leaf,
            "train_pr_auc": float(np.mean(train_scores)),
            "val_pr_auc": float(np.mean(val_scores)),
        })
    return pd.DataFrame(rows)


def score_vec(model, X):
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)[:, 1]
    else:
        s = model.decision_function(X)
    return np.asarray(s)


def forest_n_estimators_curve(X, y, cv):
    rows = []
    for n in [10, 30, 60, 100, 200]:
        vals = []
        for rs in [0, 1, 2, 3, 4]:
            m = make_model("forest", n_estimators=n, random_state=rs, max_depth=5, min_samples_leaf=5)
            s = cross_val_score(m, X, y, cv=cv, scoring="average_precision", n_jobs=1)
            vals.append(float(np.mean(s)))
        rows.append({"n_estimators": n, "mean_pr_auc": float(np.mean(vals)), "std_pr_auc": float(np.std(vals)), "values": vals})
    # one tree baseline
    tree_vals = []
    for rs in [0, 1, 2, 3, 4]:
        m = make_model("tree", random_state=rs, max_depth=5, min_samples_leaf=5)
        s = cross_val_score(m, X, y, cv=cv, scoring="average_precision", n_jobs=1)
        tree_vals.append(float(np.mean(s)))
    rows.append({"n_estimators": 1, "mean_pr_auc": float(np.mean(tree_vals)), "std_pr_auc": float(np.std(tree_vals)), "values": tree_vals, "is_tree": True})
    return pd.DataFrame(rows)


def boosting_iteration_curve(X, y):
    # use a single stratified holdout from training for the curve (fast, clear)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    tr, va = next(cv.split(X, y))
    Xtr, Xva = X.iloc[tr], X.iloc[va]
    ytr, yva = y.iloc[tr], y.iloc[va]
    rows = []
    for lr in [0.03, 0.1]:
        for n in [20, 50, 100, 200, 300]:
            m = make_model("hgb", learning_rate=lr, max_iter=n, max_leaf_nodes=31, min_samples_leaf=20)
            m.fit(Xtr, ytr)
            rows.append({
                "learning_rate": lr,
                "n_iter": n,
                "train_pr_auc": average_precision_score(ytr, score_vec(m, Xtr)),
                "val_pr_auc": average_precision_score(yva, score_vec(m, Xva)),
            })
    return pd.DataFrame(rows)


def permutation_importance_table(model, X, y, n_repeats=5):
    r = permutation_importance(model, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean, "importance_std": r.importances_std})
    return imp.sort_values("importance_mean", ascending=False).reset_index(drop=True)
