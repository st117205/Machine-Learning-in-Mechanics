"""Figures for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COLORS = {
    "dummy": "#8c8c8c",
    "logistic": "#2f5597",
    "knn": "#d97706",
    "svm": "#7c3aed",
    "tree": "#0f766e",
    "forest": "#15803d",
    "hgb": "#b91c1c",
}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def class_balance_plot(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(summary))
    negative = summary["negative"].to_numpy()
    positive = summary["positive"].to_numpy()
    ax.bar(x - 0.18, negative, width=0.36, label="Другая подсистема", color="#94a3b8")
    ax.bar(x + 0.18, positive, width=0.36, label="Отказ APS", color="#dc2626")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["Обучение", "Тест"])
    ax.set_ylabel("Число объектов, логарифмическая шкала")
    for index, row in summary.reset_index(drop=True).iterrows():
        ax.text(index - 0.18, row["negative"] * 1.12, f"{int(row['negative']):,}".replace(",", " "), ha="center", va="bottom", fontsize=8)
        ax.text(index + 0.18, row["positive"] * 1.12, f"{int(row['positive']):,}".replace(",", " "), ha="center", va="bottom", fontsize=8)
        ax.text(index, max(row["negative"], row["positive"]) * 2.4, f"APS: {row['positive_share']:.1%}", ha="center", fontsize=8, color="#7f1d1d")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Дисбаланс классов")
    _save(fig, path)


def missing_values_plot(x: pd.DataFrame, path: Path, top: int = 20) -> None:
    rates = x.isna().mean().sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    y = np.arange(len(rates))
    ax.barh(y, rates.to_numpy() * 100, color="#64748b")
    ax.set_yticks(y)
    ax.set_yticklabels(rates.index, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Доля пропусков, %")
    ax.set_title("Признаки с наибольшей долей пропусков")
    _save(fig, path)


def cv_comparison_plot(table: pd.DataFrame, path: Path) -> None:
    data = table.sort_values("cv_pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    y = np.arange(len(data))
    ax.barh(y, data["cv_pr_auc"], xerr=data["cv_pr_auc_std"], color=[COLORS.get(key, "#475569") for key in data["model"]], alpha=0.9, error_kw={"elinewidth": 1})
    ax.set_yticks(y)
    ax.set_yticklabels(data["label"])
    ax.set_xlabel("PR-AUC на кросс-валидации")
    ax.set_xlim(0, 1)
    for index, value in enumerate(data["cv_pr_auc"]):
        ax.text(value + 0.01, index, f"{value:.3f}", va="center", fontsize=8)
    ax.set_title("Сравнение по основной метрике")
    _save(fig, path)


def tree_complexity_plot(depth: pd.DataFrame, leaf: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    positions = np.arange(len(depth))
    axes[0].plot(positions, depth["train_error"], marker="o", label="Обучение", color="#1d4ed8")
    axes[0].plot(positions, depth["validation_error"], marker="o", label="Проверка", color="#dc2626")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(depth["depth_label"])
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Ошибка, 1 − balanced accuracy")
    axes[0].set_title("Глубина дерева")
    axes[0].legend(frameon=False)

    axes[1].plot(leaf["min_samples_leaf"], leaf["train_error"], marker="o", label="Обучение", color="#1d4ed8")
    axes[1].plot(leaf["min_samples_leaf"], leaf["validation_error"], marker="o", label="Проверка", color="#dc2626")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("min_samples_leaf, логарифмическая шкала")
    axes[1].set_ylabel("Ошибка, 1 − balanced accuracy")
    axes[1].set_title("Минимум объектов в листе")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def forest_estimators_plot(summary: pd.DataFrame, single_tree_error: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(summary["n_estimators"], summary["mean_error"], marker="o", color="#15803d", label="Случайный лес, среднее")
    ax.fill_between(
        summary["n_estimators"],
        summary["mean_error"] - summary["std_error"],
        summary["mean_error"] + summary["std_error"],
        color="#15803d",
        alpha=0.18,
        label="Разброс по random_state",
    )
    ax.axhline(single_tree_error, color="#0f766e", linestyle="--", label="Одно дерево")
    ax.set_xscale("log")
    ax.set_xlabel("Число деревьев, логарифмическая шкала")
    ax.set_ylabel("Ошибка, 1 − balanced accuracy")
    ax.set_title("Лес: число деревьев и разброс")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def boosting_iterations_plot(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for learning_rate, group in table.groupby("learning_rate"):
        ax.plot(group["max_iter"], group["validation_log_loss"], marker="o", label=f"learning_rate = {learning_rate:g}")
    ax.set_xlabel("Число итераций")
    ax.set_ylabel("Log loss на проверке")
    ax.set_title("Бустинг: число итераций и темп обучения")
    ax.legend(frameon=False)
    _save(fig, path)


def forest_hyperparameters_plot(search: pd.DataFrame, estimators: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))
    depth = search.copy()
    depth["max_depth"] = depth["param_model__max_depth"].map(lambda value: "None" if pd.isna(value) else str(int(value)) if isinstance(value, (int, float)) else str(value))
    depth_mean = depth.groupby("max_depth")["mean_test_score"].mean().reset_index()
    depth_mean["order"] = depth_mean["max_depth"].map({"3": 3, "4": 4, "5": 5, "6": 6, "8": 8, "None": 9})
    depth_mean = depth_mean.sort_values("order")
    axes[0].plot(depth_mean["max_depth"], depth_mean["mean_test_score"], marker="o", color="#15803d")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("CV PR-AUC")
    axes[0].set_title("Глубина леса")

    leaf = search.groupby("param_model__min_samples_leaf")["mean_test_score"].mean().reset_index()
    axes[1].plot(leaf["param_model__min_samples_leaf"], leaf["mean_test_score"], marker="o", color="#15803d")
    axes[1].set_xlabel("min_samples_leaf")
    axes[1].set_ylabel("CV PR-AUC")
    axes[1].set_title("Минимум в листе")

    axes[2].errorbar(estimators["n_estimators"], estimators["mean_error"], yerr=estimators["std_error"], marker="o", color="#15803d", capsize=3)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("n_estimators")
    axes[2].set_ylabel("Ошибка проверки")
    axes[2].set_title("Число деревьев")
    fig.tight_layout()
    _save(fig, path)


def boosting_hyperparameters_plot(search: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))
    panels = [
        ("param_model__learning_rate", "learning_rate", "Темп обучения"),
        ("param_model__max_iter", "max_iter", "Число итераций"),
        ("param_model__max_leaf_nodes", "max_leaf_nodes", "Максимум листьев"),
        ("param_model__min_samples_leaf", "min_samples_leaf", "Минимум в листе"),
    ]
    for ax, (column, label, title) in zip(axes.ravel(), panels):
        grouped = search.groupby(column)["mean_test_score"].mean().reset_index().sort_values(column)
        ax.plot(grouped[column], grouped["mean_test_score"], marker="o", color="#b91c1c")
        ax.set_xlabel(label)
        ax.set_ylabel("CV PR-AUC")
        ax.set_title(title)
        if label in {"learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf"}:
            ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save(fig, path)


def grid_heatmap(search: pd.DataFrame, path: Path) -> None:
    data = search.copy()
    data["max_depth_label"] = data["param_model__max_depth"].map(
        lambda value: "None" if pd.isna(value) else str(int(value)) if isinstance(value, (int, float)) else str(value)
    )
    pivot = data.pivot_table(
        index="max_depth_label",
        columns="param_model__min_samples_leaf",
        values="mean_test_score",
        aggfunc="mean",
    )
    order = [label for label in ["3", "4", "5", "6", "8", "None"] if label in pivot.index]
    pivot = pivot.loc[order]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    image = ax.imshow(pivot.to_numpy(), cmap="YlGn", aspect="auto")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels([str(column) for column in pivot.columns])
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("min_samples_leaf")
    ax.set_ylabel("max_depth")
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iloc[row, column]
            ax.text(column, row, f"{value:.3f}", ha="center", va="center", fontsize=8, color="#1f2937")
    fig.colorbar(image, ax=ax, label="CV PR-AUC")
    ax.set_title("Сетка случайного леса")
    _save(fig, path)


def random_search_plot(search: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    best = search.sort_values("mean_test_score", ascending=False).iloc[0]
    for ax, (xcol, ycol, xlabel, ylabel) in zip(
        axes,
        [
            ("param_model__learning_rate", "param_model__max_iter", "learning_rate", "max_iter"),
            ("param_model__max_leaf_nodes", "param_model__min_samples_leaf", "max_leaf_nodes", "min_samples_leaf"),
        ],
    ):
        scatter = ax.scatter(
            search[xcol],
            search[ycol],
            c=search["mean_test_score"],
            cmap="viridis",
            s=55,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.scatter([best[xcol]], [best[ycol]], marker="*", s=220, color="#dc2626", edgecolor="white", zorder=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title("Случайный поиск бустинга")
        fig.colorbar(scatter, ax=ax, label="CV PR-AUC")
    fig.tight_layout()
    _save(fig, path)


def scaling_check_plot(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    labels = table["model"] + "\n" + table["variant"]
    positions = np.arange(len(table))
    ax.bar(positions, table["cv_pr_auc_mean"], yerr=table["cv_pr_auc_std"], color=["#0f766e", "#99f6e4", "#15803d", "#bbf7d0"], capsize=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("CV PR-AUC")
    ax.set_ylim(0, 1)
    ax.set_title("Нужна ли стандартизация деревьям")
    _save(fig, path)


def roc_curves_plot(curves: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for key, (fpr, tpr, auc_value, label) in curves.items():
        ax.plot(fpr, tpr, color=COLORS.get(key, "#475569"), linewidth=1.8, label=f"{label}: AUC {auc_value:.3f}")
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("ROC-кривые на тесте")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _save(fig, path)


def pr_curves_plot(curves: dict, prevalence: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for key, (recall, precision, ap, label) in curves.items():
        ax.plot(recall, precision, color=COLORS.get(key, "#475569"), linewidth=1.8, label=f"{label}: AP {ap:.3f}")
    ax.axhline(prevalence, color="#94a3b8", linestyle="--", linewidth=1, label=f"Доля APS {prevalence:.1%}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision–recall на тесте")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    _save(fig, path)


def confusion_matrix_plot(metrics: dict, path: Path) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Другая", "APS"])
    ax.set_yticklabels(["Другая", "APS"])
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    for row in range(2):
        for column in range(2):
            count = int(matrix[row, column])
            share = normalized[row, column]
            color = "white" if share > 0.55 else "#111827"
            ax.text(column, row, f"{count}\n{share:.1%}", ha="center", va="center", color=color, fontsize=10)
    fig.colorbar(image, ax=ax, label="Доля строки")
    ax.set_title("Матрица ошибок, нормировка по строкам")
    _save(fig, path)


def class_metrics_plot(metrics: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    labels = ["Другая", "APS"]
    precision = [metrics["tn"] / max(metrics["tn"] + metrics["fn"], 1), metrics["tp"] / max(metrics["tp"] + metrics["fp"], 1)]
    recall = [metrics["tn"] / max(metrics["tn"] + metrics["fp"], 1), metrics["tp"] / max(metrics["tp"] + metrics["fn"], 1)]
    f1 = [2 * p * r / max(p + r, 1e-12) for p, r in zip(precision, recall)]
    x = np.arange(2)
    ax.bar(x - 0.22, precision, width=0.22, label="Precision", color="#2f5597")
    ax.bar(x, recall, width=0.22, label="Recall", color="#d97706")
    ax.bar(x + 0.22, f1, width=0.22, label="F1", color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение")
    ax.set_title("Качество по классам")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    _save(fig, path)


def threshold_metrics_plot(curve: pd.DataFrame, threshold: float, default: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(curve["threshold"], curve["precision"], label="Precision", color="#2f5597")
    ax.plot(curve["threshold"], curve["recall"], label="Recall", color="#d97706")
    ax.plot(curve["threshold"], curve["f1"], label="F1", color="#b91c1c")
    ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="Рабочий порог")
    ax.axvline(default, color="#94a3b8", linestyle=":", linewidth=1.2, label="Порог 0.5")
    ax.set_xlabel("Порог вероятности")
    ax.set_ylabel("Значение")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision, recall и F1 от порога")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def cost_threshold_plot(
    oof_curve: pd.DataFrame,
    test_curve: pd.DataFrame,
    threshold: float,
    default: float,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=False)
    for ax, curve, title in [
        (axes[0], oof_curve, "Выбор порога по OOF"),
        (axes[1], test_curve, "Проверка на тесте"),
    ]:
        ax.plot(curve["threshold"], curve["cost"], color="#b91c1c", linewidth=1.8)
        ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="Рабочий порог")
        ax.axvline(default, color="#94a3b8", linestyle=":", linewidth=1.2, label="Порог 0.5")
        ax.set_xlabel("Порог вероятности")
        ax.set_ylabel("Стоимость 10·FP + 500·FN")
        ax.set_title(title)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def score_distribution_plot(y_true, scores, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores)
    bins = np.linspace(scores.min(), scores.max(), 45)
    ax.hist(scores[y_true == 0], bins=bins, alpha=0.55, label="Другая", color="#94a3b8", density=True)
    ax.hist(scores[y_true == 1], bins=bins, alpha=0.65, label="APS", color="#dc2626", density=True)
    ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="Рабочий порог")
    ax.set_yscale("log")
    ax.set_xlabel("Оценка модели")
    ax.set_ylabel("Плотность, логарифмическая шкала")
    ax.set_title("Распределение оценок на тесте")
    ax.legend(frameon=False)
    _save(fig, path)


def permutation_plot(table: pd.DataFrame, path: Path, top: int = 15) -> None:
    data = table.head(top).sort_values("importance")
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    y = np.arange(len(data))
    ax.barh(y, data["importance"], xerr=data["std"], color="#b91c1c", alpha=0.9, error_kw={"elinewidth": 1})
    ax.set_yticks(y)
    ax.set_yticklabels(data["feature"], fontsize=8)
    ax.set_xlabel("Падение PR-AUC при перемешивании")
    ax.set_title("Перестановочная важность признаков")
    _save(fig, path)
