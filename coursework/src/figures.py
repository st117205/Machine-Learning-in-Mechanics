"""Рисунки для отчёта."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .data import lehnitskii_kt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"


def _set_style():
    plt.rcParams.update(
        {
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
        }
    )


def plot_analytic_surface(path=None):
    """Поверхность K_t при фиксированной нормальной Пуассона."""
    _set_style()
    grid_r = np.linspace(-0.6, 1.2, 160)
    grid_g = np.linspace(np.log10(2.0), np.log10(20.0), 160)
    rr, gg = np.meshgrid(grid_r, grid_g)
    kt = lehnitskii_kt(np.power(10.0, rr), np.power(10.0, gg), 0.28)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    contour = ax.contourf(rr, gg, kt, levels=18, cmap="viridis")
    fig.colorbar(contour, ax=ax, label=r"$K_t$")
    ax.set_xlabel(r"$\log_{10}(E_x/E_y)$")
    ax.set_ylabel(r"$\log_{10}(E_x/G_{xy})$")
    ax.set_title(r"Аналитическое $K_t$ при $\nu_{xy}=0{,}28$")
    fig.tight_layout()

    target = Path(path) if path else FIG_DIR / "kt_surface.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_main_results(y_true, y_pred, path=None):
    """Сравнение предсказаний SVR с аналитическими значениями."""
    _set_style()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_pred - y_true
    limits = [min(y_true.min(), y_pred.min()) - 0.1, max(y_true.max(), y_pred.max()) + 0.1]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    axes[0].scatter(y_true, y_pred, s=26, color="#1f77b4", edgecolor="white", linewidth=0.4)
    axes[0].plot(limits, limits, color="#d62728", linewidth=1.2, linestyle="--")
    axes[0].set_xlim(limits)
    axes[0].set_ylim(limits)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"$K_t$, формула")
    axes[0].set_ylabel(r"$K_t$, SVR")
    axes[0].set_title("Отложенная выборка")

    axes[1].scatter(y_pred, residual, s=26, color="#2ca02c", edgecolor="white", linewidth=0.4)
    axes[1].axhline(0.0, color="#d62728", linewidth=1.2, linestyle="--")
    axes[1].set_xlabel(r"$K_t$, SVR")
    axes[1].set_ylabel(r"Ошибка, $K_t$")
    axes[1].set_title("Остатки")

    fig.tight_layout()
    target = Path(path) if path else FIG_DIR / "svr_fit.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_literature_fem(y_true, y_pred, path=None):
    """Проверка SVR на опубликованных 48 точках FEM."""
    _set_style()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    limits = [min(y_true.min(), y_pred.min()) - 0.03, max(y_true.max(), y_pred.max()) + 0.03]

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.scatter(y_true, y_pred, s=30, color="#9467bd", edgecolor="white", linewidth=0.4)
    ax.plot(limits, limits, color="#d62728", linewidth=1.2, linestyle="--")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$K_t$, FEM")
    ax.set_ylabel(r"$K_t$, SVR")
    ax.set_title("Опубликованная выборка FEM")
    fig.tight_layout()

    target = Path(path) if path else FIG_DIR / "literature_loo.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target
