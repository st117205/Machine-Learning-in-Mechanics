"""Small experiments that show how the tree models behave."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import CV, RANDOM_STATE, make_model


def holdout(x, y):
    return train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def _tree_error(model, x, y) -> float:
    return float(1.0 - balanced_accuracy_score(y, model.predict(x)))


def tree_complexity(x, y) -> tuple[pd.DataFrame, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame]]:
    x_train, x_val, y_train, y_val = holdout(x, y)
    depth_rows = []
    for depth in [1, 2, 3, 4, 5, 6, 8, 10, None]:
        model = make_model("tree", max_depth=depth, min_samples_leaf=1)
        model.fit(x_train, y_train)
        depth_rows.append(
            {
                "max_depth": -1 if depth is None else depth,
                "depth_label": "None" if depth is None else str(depth),
                "train_error": _tree_error(model, x_train, y_train),
                "validation_error": _tree_error(model, x_val, y_val),
            }
        )

    leaf_rows = []
    for leaf in [1, 2, 5, 10, 20, 50, 100, 200]:
        model = make_model("tree", max_depth=None, min_samples_leaf=leaf)
        model.fit(x_train, y_train)
        leaf_rows.append(
            {
                "min_samples_leaf": leaf,
                "train_error": _tree_error(model, x_train, y_train),
                "validation_error": _tree_error(model, x_val, y_val),
            }
        )
    return pd.DataFrame(depth_rows), pd.DataFrame(leaf_rows), (x_train, x_val, y_train, y_val)


def forest_estimators(x, y) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    x_train, x_val, y_train, y_val = holdout(x, y)
    rows = []
    for trees in [10, 25, 50, 100, 200]:
        for seed in [0, 1, 2]:
            model = make_model("forest", n_estimators=trees, random_state=seed)
            model.fit(x_train, y_train)
            rows.append(
                {
                    "n_estimators": trees,
                    "seed": seed,
                    "validation_error": _tree_error(model, x_val, y_val),
                }
            )
    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby("n_estimators")["validation_error"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "mean_error", "std": "std_error"})
    )
    tree = make_model("tree", max_depth=None, min_samples_leaf=1)
    tree.fit(x_train, y_train)
    single_tree_error = _tree_error(tree, x_val, y_val)
    return summary, raw, single_tree_error


def boosting_iterations(x, y) -> pd.DataFrame:
    x_train, x_val, y_train, y_val = holdout(x, y)
    rows = []
    for learning_rate in [0.05, 0.2]:
        for iterations in [25, 50, 100, 200, 300]:
            model = make_model(
                "hgb",
                learning_rate=learning_rate,
                max_iter=iterations,
                early_stopping=False,
            )
            model.fit(x_train, y_train)
            probability = model.predict_proba(x_val)[:, 1]
            rows.append(
                {
                    "learning_rate": learning_rate,
                    "max_iter": iterations,
                    "validation_log_loss": float(log_loss(y_val, probability)),
                }
            )
    return pd.DataFrame(rows)


def _with_scaling(model):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", clone(model.named_steps["model"])),
        ]
    )


def scaling_check(x, y) -> pd.DataFrame:
    rows = []
    for name in ["tree", "forest"]:
        base = make_model(name)
        variants = [("без масштабирования", base), ("со стандартизацией", _with_scaling(base))]
        for label, model in variants:
            scores = cross_val_score(
                model,
                x,
                y,
                cv=CV,
                scoring="average_precision",
                n_jobs=1,
            )
            rows.append(
                {
                    "model": "Решающее дерево" if name == "tree" else "Случайный лес",
                    "variant": label,
                    "cv_pr_auc_mean": float(np.mean(scores)),
                    "cv_pr_auc_std": float(np.std(scores)),
                }
            )
    return pd.DataFrame(rows)
