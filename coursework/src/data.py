"""Формирование конечно-элементной выборки и аналитической базовой модели."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import qmc

from . import fem

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FEATURES = ["log10_Ex_Ey", "log10_Ex_Gxy", "nu_xy", "d_over_w"]
RATIOS = np.array([0.10, 0.18, 0.26, 0.34, 0.42, 0.50], dtype=float)
N_LHS_MATERIALS = 12
SEED = 42


def lehnitskii_kt(ex_ey, ex_gxy, nu_xy):
    """ККН бесконечной ортотропной пластины по формуле Лехницкого."""
    ex_ey = np.asarray(ex_ey, dtype=float)
    ex_gxy = np.asarray(ex_gxy, dtype=float)
    nu_xy = np.asarray(nu_xy, dtype=float)
    radicand = 2.0 * (np.sqrt(ex_ey) - nu_xy) + ex_gxy
    if np.any(radicand <= 0):
        raise ValueError("Подкоренное выражение формулы Лехницкого должно быть положительным")
    return 1.0 + np.sqrt(radicand)


def kirsch_kt(nu_xy):
    """Изотропный предел: K_t = 3 при любой коэффициенте Пуассона."""
    return np.full(np.shape(nu_xy), 3.0, dtype=float)


def material_grid(n_lhs: int = N_LHS_MATERIALS, seed: int = SEED):
    """Материалы латинским гиперкубом плюс четыре изотропных контроля."""
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    unit = sampler.random(n_lhs)

    log_ey = -0.6 + 1.8 * unit[:, 0]
    log_g = np.log10(2.0) + (np.log10(20.0) - np.log10(2.0)) * unit[:, 1]
    nu = 0.05 + 0.35 * unit[:, 2]

    lhs = pd.DataFrame({
        "regime": "ортотропия",
        "Ex_Ey": np.power(10.0, log_ey),
        "Ex_Gxy": np.power(10.0, log_g),
        "nu_xy": nu,
        "log10_Ex_Ey": log_ey,
        "log10_Ex_Gxy": log_g,
    })

    iso_nu = np.array([0.10, 0.20, 0.30, 0.40])
    isotropic = pd.DataFrame({
        "regime": "изотропия",
        "Ex_Ey": np.ones(len(iso_nu)),
        "Ex_Gxy": 2.0 * (1.0 + iso_nu),
        "nu_xy": iso_nu,
        "log10_Ex_Ey": np.zeros(len(iso_nu)),
        "log10_Ex_Gxy": np.log10(2.0 * (1.0 + iso_nu)),
    })
    return pd.concat([lhs, isotropic], ignore_index=True)


def generate_fem_dataset(n_lhs: int = N_LHS_MATERIALS, seed: int = SEED,
                         ratios: Optional[np.ndarray] = None,
                         nr: int = fem.MESH_NR,
                         na_per_quadrant: int = fem.MESH_NA_PER_QUADRANT):
    """Провести серию МКЭ-расчётов и посчитать поправку к аналитике."""
    ratios = RATIOS if ratios is None else np.asarray(ratios, dtype=float)
    materials = material_grid(n_lhs, seed)
    rows = []

    for _, material in materials.iterrows():
        for ratio in ratios:
            result = fem.solve_plate(
                ratio=float(ratio),
                ex_ey=float(material["Ex_Ey"]),
                ex_gxy=float(material["Ex_Gxy"]),
                nu_xy=float(material["nu_xy"]),
                nr=nr,
                na_per_quadrant=na_per_quadrant,
            )
            base = float(lehnitskii_kt(
                material["Ex_Ey"], material["Ex_Gxy"], material["nu_xy"]
            ))
            rows.append({
                "regime": material["regime"],
                "d_over_w": float(ratio),
                "Ex_Ey": float(material["Ex_Ey"]),
                "Ex_Gxy": float(material["Ex_Gxy"]),
                "nu_xy": float(material["nu_xy"]),
                "log10_Ex_Ey": float(material["log10_Ex_Ey"]),
                "log10_Ex_Gxy": float(material["log10_Ex_Gxy"]),
                "kt_infinite": base,
                "kt_fem": result["kt_fem"],
                "residual": result["kt_fem"] - base,
                "sigma_gross_mpa": result["sigma_gross_mpa"],
                "sigma_max_mpa": result["sigma_max_mpa"],
                "n_nodes": result["n_nodes"],
                "n_elements": result["n_elements"],
            })

    return pd.DataFrame(rows)


def write_fem_dataset(path: Optional[Path] = None, **kwargs):
    """Записать расчётную выборку в CSV и вернуть её."""
    frame = generate_fem_dataset(**kwargs)
    target = Path(path) if path else DATA_DIR / "fem_dataset.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, float_format="%.6f")
    return frame


def load_fem_dataset(path: Optional[Path] = None):
    target = Path(path) if path else DATA_DIR / "fem_dataset.csv"
    return pd.read_csv(target)
