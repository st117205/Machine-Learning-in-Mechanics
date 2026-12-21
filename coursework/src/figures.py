"""Рисунки для отчёта по поправке к аналитическому решению."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"


def _set_style():
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def _save(fig, name: str, path: Optional[Path] = None):
    target = Path(path) if path else FIG_DIR / name
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_fem_surface(frame: pd.DataFrame, path: Optional[Path] = None):
    """Поле K_t по МКЭ в координатах d/W и анизотропии модулей."""
    _set_style()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    contour = ax.tricontourf(
        frame["d_over_w"], frame["log10_Ex_Ey"], frame["kt_fem"],
        levels=14, cmap="viridis",
    )
    ax.scatter(
        frame["d_over_w"], frame["log10_Ex_Ey"],
        s=12, color="white", edgecolor="black", linewidth=0.3,
    )
    fig.colorbar(contour, ax=ax, label=r"$K_t$, МКЭ")
    ax.set_xlabel(r"$d/W$")
    ax.set_ylabel(r"$\log_{10}(E_x/E_y)$")
    ax.set_title("Коэффициент концентрации по МКЭ")
    return _save(fig, "kt_surface.pdf", path)


def plot_residual_surface(frame: pd.DataFrame, path: Optional[Path] = None):
    """Поле поправки к аналитическому решению."""
    _set_style()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    contour = ax.tricontourf(
        frame["d_over_w"], frame["log10_Ex_Ey"], frame["residual"],
        levels=14, cmap="RdBu_r",
    )
    ax.scatter(
        frame["d_over_w"], frame["log10_Ex_Ey"],
        s=12, color="black", linewidth=0.0,
    )
    fig.colorbar(contour, ax=ax, label=r"$K_t^{FEM}-K_t^{\infty}$")
    ax.set_xlabel(r"$d/W$")
    ax.set_ylabel(r"$\log_{10}(E_x/E_y)$")
    ax.set_title("Поправка к формуле Лехницкого")
    return _save(fig, "correction_surface.pdf", path)


def plot_parity(fit_result: dict, path: Optional[Path] = None):
    """Сравнение аналитики, линейной поправки и SVR с МКЭ на отложенной доле."""
    _set_style()
    table = pd.DataFrame(fit_result["test_frame"], columns=[
        "d_over_w", "log10_Ex_Ey", "log10_Ex_Gxy", "nu_xy",
        "kt_fem", "kt_infinite", "residual",
        "kt_analytic", "kt_linear", "kt_svr",
    ])
    y_true = table["kt_fem"].to_numpy(float)
    limit = [float(np.min(y_true)) - 0.15, float(np.max(y_true)) + 0.15]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    axes[0].plot(limit, limit, color="black", linestyle="--", linewidth=1.0, label="Идеальное совпадение")
    axes[0].scatter(y_true, table["kt_analytic"], s=24, color="#999999", label="Аналитика")
    axes[0].scatter(y_true, table["kt_linear"], s=24, color="#2ca02c", label="Линейная поправка")
    axes[0].scatter(y_true, table["kt_svr"], s=24, color="#d62728", label="SVR-поправка")
    axes[0].set_xlim(limit)
    axes[0].set_ylim(limit)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"$K_t$, МКЭ")
    axes[0].set_ylabel(r"$K_t$, модель")
    axes[0].set_title("Отложенная выборка")
    axes[0].legend(loc="upper left", fontsize=7)

    axes[1].scatter(
        table["d_over_w"], np.abs(table["kt_analytic"] - y_true),
        s=24, color="#999999", label="Аналитика",
    )
    axes[1].scatter(
        table["d_over_w"], np.abs(table["kt_linear"] - y_true),
        s=24, color="#2ca02c", label="Линейная поправка",
    )
    axes[1].scatter(
        table["d_over_w"], np.abs(table["kt_svr"] - y_true),
        s=24, color="#d62728", label="SVR-поправка",
    )
    axes[1].set_xlabel(r"$d/W$")
    axes[1].set_ylabel(r"Абсолютная ошибка $|K_t-K_t^{FEM}|$")
    axes[1].set_title("Ошибка по размеру отверстия")
    axes[1].legend(fontsize=7)

    return _save(fig, "parity.pdf", path)


def plot_error_by_ratio(error_frame: pd.DataFrame, path: Optional[Path] = None):
    """Средняя ошибка моделей для каждого отношения d/W."""
    _set_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    x = error_frame["d_over_w"].to_numpy(float)
    ax.plot(x, error_frame["analytic_mae"], marker="o", color="#999999", label="Аналитика")
    ax.plot(x, error_frame["linear_mae"], marker="s", color="#2ca02c", label="Линейная поправка")
    ax.plot(x, error_frame["svr_mae"], marker="^", color="#d62728", label="SVR-поправка")
    ax.set_xlabel(r"$d/W$")
    ax.set_ylabel("MAE для итогового $K_t$")
    ax.set_title("Ошибка аналитики и поправок по геометрии")
    ax.legend()
    return _save(fig, "error_by_ratio.pdf", path)


def plot_mesh_convergence(convergence: pd.DataFrame, path: Optional[Path] = None):
    """Сходимость расчётного K_t при измельчении сетки."""
    _set_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(
        convergence["n_nodes"], convergence["kt_fem"],
        marker="o", color="#1f77b4", label=r"$K_t$, МКЭ",
    )
    for _, row in convergence.iloc[1:].iterrows():
        ax.annotate(
            f"{row['kt_fem']:.3f}",
            (row["n_nodes"], row["kt_fem"]),
            textcoords="offset points", xytext=(6, -12), fontsize=8,
        )
    ax.set_xlabel("Число узлов сетки")
    ax.set_ylabel(r"$K_t$")
    ax.set_title("Сходимость методики МКЭ")
    ax.legend()
    return _save(fig, "mesh_convergence.pdf", path)
