"""Диагностические рисунки на русском языке."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 150,
    }
)


def measured_vs_predicted(y_true, y_pred, r2: float, path: Path) -> None:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    low = min(y_true.min(), y_pred.min()) - 2
    high = max(y_true.max(), y_pred.max()) + 2

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true, y_pred, s=16, alpha=0.55, color="#286090")
    ax.plot([low, high], [low, high], "--", color="#444444", linewidth=1.2, label=r"$y=x$")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Измеренный SPL, дБ")
    ax.set_ylabel("Предсказанный SPL, дБ")
    ax.set_title(f"Измеренное и предсказанное, финальный тест, $R^2={r2:.3f}$")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def residual_diagnostics(frame, residuals, path: Path) -> None:
    residual = np.asarray(residuals, dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [
        ("predicted_spl", "Предсказанный SPL, дБ"),
        ("velocity_m_s", "Скорость U, м/с"),
        ("log_fc_u", r"$\log_{10}(f c/U)$"),
        ("angle_deg", "Угол атаки, град"),
    ]
    for ax, (column, label) in zip(axes.ravel(), panels):
        x = frame[column].to_numpy(dtype=float)
        ax.scatter(x, residual, s=14, alpha=0.5, color="#286090")
        ax.axhline(0.0, color="#444444", linewidth=1.0)
        ax.set_xlabel(label)
        ax.set_ylabel("Остаток, дБ")
    fig.suptitle("Остатки финального теста: измеренное минус предсказанное", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cv_summary_plot(table, path: Path) -> None:
    """CV RMSE всех кандидатов, отсортированных по ошибке."""
    plot_table = table.sort_values("cv_rmse")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    y_pos = np.arange(len(plot_table))
    ax.barh(y_pos, plot_table["cv_rmse"], color="#7a9cc6")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_table["model"])
    ax.invert_yaxis()
    ax.set_xlabel("CV RMSE на обучающей части, дБ")
    ax.set_title("Сравнение моделей по кросс-валидации")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def degree_plot(table, path: Path) -> None:
    """Train/CV RMSE против степени полинома."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    x = table["degree"].to_numpy(dtype=float)
    ax.plot(x, table["train_rmse"], marker="o", label="обучение")
    ax.plot(x, table["cv_rmse"], marker="o", label="CV")
    ax.set_xlabel("Степень полинома")
    ax.set_ylabel("RMSE, дБ")
    ax.set_xticks(x)
    ax.set_title("Ошибка против сложности модели")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def regularization_plot(curves: dict, path: Path) -> None:
    """CV RMSE против силы регуляризации."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, values in curves.items():
        ax.plot(values["x"], values["y"], marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("Сила регуляризации alpha")
    ax.set_ylabel("CV RMSE, дБ")
    ax.set_title("Ошибка проверки против регуляризации")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
