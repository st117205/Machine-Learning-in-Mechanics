"""Reproduce the full Assignment 2 study.

Run from assignment-2:  py -m src.main

The command reads the original UCI files, fits every model, tunes the
hyperparameters on the 60 000 training rows, evaluates the untouched 16 000
test rows once and builds the PDF report.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from .data import load_data, split_summary
from .evaluate import (
    COST_FP,
    COST_FN,
    best_cost_threshold,
    default_threshold,
    error_feature_shift,
    metrics_at_threshold,
    oof_scores,
    permutation_table,
    predict_scores,
    score_method,
    threshold_curve,
)
from .experiments import (
    boosting_iterations,
    forest_estimators,
    scaling_check,
    tree_complexity,
)
from .models import (
    DISPLAY_NAMES,
    MODEL_ORDER,
    PRIMARY_METRIC_NAME,
    RANDOM_STATE,
    make_model,
    make_search,
    search_space_table,
)
from .plots import (
    boosting_hyperparameters_plot,
    boosting_iterations_plot,
    class_balance_plot,
    class_metrics_plot,
    confusion_matrix_plot,
    cost_threshold_plot,
    cv_comparison_plot,
    forest_estimators_plot,
    forest_hyperparameters_plot,
    grid_heatmap,
    missing_values_plot,
    permutation_plot,
    pr_curves_plot,
    random_search_plot,
    roc_curves_plot,
    scaling_check_plot,
    score_distribution_plot,
    threshold_metrics_plot,
    tree_complexity_plot,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SELECTION_CRITERION = (
    "Основная метрика: PR-AUC (average precision) на стратифицированной "
    "3-фолдовой кросс-валидации обучающей части. Тестовая часть не участвует "
    "в выборе модели и гиперпараметров. Рабочий порог выбирается по "
    "out-of-fold оценкам и критерию 10·FP + 500·FN."
)


def _format_params(params: dict) -> str:
    parts = []
    for key, value in params.items():
        key = key.replace("model__", "")
        if isinstance(value, float):
            value = f"{value:g}"
        parts.append(f"{key}={value}")
    return ", ".join(parts)


def _save_search(search, name: str) -> pd.DataFrame:
    table = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    table.to_csv(OUT / f"cv_results_{name}.csv", index=False)
    return table


def _curves_for(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": precision,
        "recall": recall,
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def _write_threshold_effect(final_name: str, y_test, scores, final_threshold: float, final_default: float, oof_curve: pd.DataFrame) -> pd.DataFrame:
    f1_threshold = float(oof_curve.sort_values(["f1", "balanced_accuracy"], ascending=False).iloc[0]["threshold"])
    default_label = "Порог 0.5" if abs(final_default - 0.5) < 1e-12 else "Порог 0"
    rows = []
    for label, threshold in [
        ("Рабочий порог (OOF)", final_threshold),
        (default_label, final_default),
        ("Максимум F1 (OOF)", f1_threshold),
    ]:
        result = metrics_at_threshold(y_test, scores, threshold)
        rows.append({"model": final_name, "rule": label, **result})
    return pd.DataFrame(rows)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection_criterion.txt").write_text(SELECTION_CRITERION, encoding="utf-8")

    x_train, x_test, y_train, y_test = load_data()
    data_summary = split_summary(x_train, x_test, y_train, y_test)
    data_summary.to_csv(OUT / "data_summary.csv", index=False)
    print(data_summary.to_string(index=False), flush=True)

    class_balance_plot(data_summary, OUT / "class_balance.png")
    missing_values_plot(x_train, OUT / "missing_values.png")

    # Behaviour of a single tree, a forest and boosting. These experiments use
    # a stratified 80/20 split of the training rows, never the test rows.
    print("\nTree and ensemble diagnostics...", flush=True)
    depth, leaf, _ = tree_complexity(x_train, y_train)
    depth.to_csv(OUT / "tree_depth.csv", index=False)
    leaf.to_csv(OUT / "tree_leaf.csv", index=False)
    tree_complexity_plot(depth, leaf, OUT / "tree_complexity.png")

    forest_summary, forest_raw, single_tree_error = forest_estimators(x_train, y_train)
    forest_summary.to_csv(OUT / "forest_estimators.csv", index=False)
    forest_raw.to_csv(OUT / "forest_estimators_raw.csv", index=False)
    forest_estimators_plot(forest_summary, single_tree_error, OUT / "forest_estimators.png")

    boosting_curve = boosting_iterations(x_train, y_train)
    boosting_curve.to_csv(OUT / "boosting_iterations.csv", index=False)
    boosting_iterations_plot(boosting_curve, OUT / "boosting_iterations.png")

    scaling = scaling_check(x_train, y_train)
    scaling.to_csv(OUT / "scaling_check.csv", index=False)
    scaling_check_plot(scaling, OUT / "scaling_check.png")

    # Main comparison. Every search sees only the 60 000 training rows.
    print("\nHyperparameter search...", flush=True)
    rows = []
    estimators = {}
    oof_curves = {}
    oof_store = {}
    test_scores = {}
    search_tables = {}

    for name in MODEL_ORDER:
        print(f"  {DISPLAY_NAMES[name]}...", flush=True)
        if name == "dummy":
            estimator = make_model("dummy").fit(x_train, y_train)
            std = 0.0
            params = {"strategy": "prior"}
        else:
            search = make_search(name)
            search.fit(x_train, y_train)
            estimator = search.best_estimator_
            std = float(search.cv_results_["std_test_score"][search.best_index_])
            params = dict(search.best_params_)
            search_tables[name] = _save_search(search, name)

        scores_oof = oof_scores(estimator, x_train, y_train)
        threshold, best_row, oof_curve = best_cost_threshold(y_train, scores_oof)
        oof_metrics = metrics_at_threshold(y_train, scores_oof, threshold)
        scores_test = predict_scores(estimator, x_test)
        default = default_threshold(estimator)
        test_metrics = metrics_at_threshold(y_test, scores_test, threshold)
        default_metrics = metrics_at_threshold(y_test, scores_test, default)

        oof_curves[name] = oof_curve
        oof_store[name] = scores_oof
        test_scores[name] = scores_test
        estimators[name] = estimator
        rows.append(
            {
                "model": name,
                "label": DISPLAY_NAMES[name],
                "best_params": _format_params(params),
                "cv_pr_auc": float(average_precision_score(y_train, scores_oof)),
                "cv_pr_auc_std": std,
                "cv_roc_auc": float(roc_auc_score(y_train, scores_oof)),
                "threshold": float(threshold),
                "default_threshold": float(default),
                "test_accuracy": test_metrics["accuracy"],
                "test_balanced_accuracy": test_metrics["balanced_accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_cost": test_metrics["cost"],
                "test_cost_default": default_metrics["cost"],
                "tn": test_metrics["tn"],
                "fp": test_metrics["fp"],
                "fn": test_metrics["fn"],
                "tp": test_metrics["tp"],
                "score_method": score_method(estimator),
            }
        )
        print(
            f"    CV PR-AUC {rows[-1]['cv_pr_auc']:.3f}; "
            f"test PR-AUC {test_metrics['pr_auc']:.3f}; "
            f"cost {test_metrics['cost']:.0f}",
            flush=True,
        )

    comparison = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    confusion = comparison[["label", "tn", "fp", "fn", "tp", "test_cost"]].copy()
    confusion.to_csv(OUT / "confusion_counts.csv", index=False)
    search_space = pd.DataFrame(search_space_table())
    search_space.to_csv(OUT / "search_space.csv", index=False)

    selected = comparison.iloc[0]
    final_name = selected["model"]
    final_label = selected["label"]
    final_estimator = estimators[final_name]
    final_threshold = float(selected["threshold"])
    final_default = float(selected["default_threshold"])
    final_test_scores = test_scores[final_name]
    final_metrics = metrics_at_threshold(y_test, final_test_scores, final_threshold)
    final_oof_curve = oof_curves[final_name]
    final_test_curve = threshold_curve(y_test, final_test_scores)

    print(f"\nSelected model by CV {PRIMARY_METRIC_NAME}: {final_label}", flush=True)
    print(
        f"Test: accuracy {final_metrics['accuracy']:.3f}, "
        f"balanced accuracy {final_metrics['balanced_accuracy']:.3f}, "
        f"precision {final_metrics['precision']:.3f}, "
        f"recall {final_metrics['recall']:.3f}, "
        f"F1 {final_metrics['f1']:.3f}, "
        f"ROC-AUC {final_metrics['roc_auc']:.3f}, "
        f"PR-AUC {final_metrics['pr_auc']:.3f}, "
        f"cost {final_metrics['cost']:.0f}",
        flush=True,
    )

    # Final model diagnostics.
    final_scores_frame = pd.DataFrame({"y_true": y_test.to_numpy(), "score": final_test_scores})
    final_scores_frame.to_csv(OUT / "test_scores_final.csv", index=False)
    oof_frame = pd.DataFrame({"y_true": y_train.to_numpy(), "score": oof_store[final_name]})
    oof_frame.to_csv(OUT / "oof_scores_final.csv", index=False)

    threshold_effect = _write_threshold_effect(
        final_label, y_test, final_test_scores, final_threshold, final_default, final_oof_curve
    )
    threshold_effect.to_csv(OUT / "threshold_effect.csv", index=False)
    confusion_matrix_plot(final_metrics, OUT / "confusion_matrix.png")
    class_metrics_plot(final_metrics, OUT / "class_metrics.png")
    threshold_metrics_plot(final_oof_curve, final_threshold, final_default, OUT / "threshold_metrics.png")
    cost_threshold_plot(
        final_oof_curve,
        final_test_curve,
        final_threshold,
        final_default,
        OUT / "cost_vs_threshold.png",
    )
    score_distribution_plot(y_test, final_test_scores, final_threshold, OUT / "score_distribution.png")

    # Permutation importance is measured on a stratified test subset. The
    # subset keeps the computation bounded and still uses rows never seen in
    # training. The full test set is used for all reported metrics.
    importance_size = min(4000, len(y_test) // 2)
    imp_x, _, imp_y, _ = train_test_split(
        x_test,
        y_test,
        train_size=importance_size,
        random_state=RANDOM_STATE,
        stratify=y_test,
    )
    importance = permutation_table(final_estimator, imp_x, imp_y, n_repeats=5)
    importance.to_csv(OUT / "permutation_importance.csv", index=False)
    permutation_plot(importance, OUT / "permutation_importance.png")

    error_shift = error_feature_shift(x_test, y_test, final_test_scores, final_threshold)
    error_shift.to_csv(OUT / "error_feature_shift.csv", index=False)

    # ROC and PR curves for the main models.
    roc_curves = {}
    pr_curves = {}
    for name in MODEL_ORDER:
        cur = _curves_for(y_test, test_scores[name])
        roc_curves[name] = (cur["fpr"], cur["tpr"], cur["roc_auc"], DISPLAY_NAMES[name])
        pr_curves[name] = (cur["recall"], cur["precision"], cur["pr_auc"], DISPLAY_NAMES[name])
    roc_curves_plot(roc_curves, OUT / "roc_curves.png")
    pr_curves_plot(pr_curves, float(y_test.mean()), OUT / "pr_curves.png")

    # Hyperparameter views.
    forest_table = search_tables.get("forest")
    if forest_table is not None:
        forest_hyperparameters_plot(forest_table, forest_summary, OUT / "forest_hyperparameters.png")
        grid_heatmap(forest_table, OUT / "forest_grid.png")
    hgb_table = search_tables.get("hgb")
    if hgb_table is not None:
        boosting_hyperparameters_plot(hgb_table, OUT / "boosting_hyperparameters.png")
        random_search_plot(hgb_table, OUT / "hgb_random_search.png")

    cv_comparison_plot(comparison, OUT / "cv_comparison.png")

    # Compact machine-readable summary for the PDF builder.
    summary = {
        "selected_model": final_name,
        "selected_label": final_label,
        "selected_threshold": final_threshold,
        "selected_default_threshold": final_default,
        "selected_metrics": final_metrics,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_positive": int(y_train.sum()),
        "test_positive": int(y_test.sum()),
        "cost_fp": COST_FP,
        "cost_fn": COST_FN,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    from .report import build_report

    pdf = build_report()
    print(f"\nReport built: {pdf}", flush=True)


if __name__ == "__main__":
    main()
