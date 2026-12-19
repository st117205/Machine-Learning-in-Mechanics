"""Формирование аналитического набора и загрузка опубликованных данных."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FEATURES = ["log10_Ex_Ey", "log10_Ex_Gxy", "nu_xy"]


def lehnitskii_kt(ex_ey, ex_gxy, nu_xy):
    """ККН для ортотропной пластины при совпадении осей материала и нагрузки."""
    ex_ey = np.asarray(ex_ey, dtype=float)
    ex_gxy = np.asarray(ex_gxy, dtype=float)
    nu_xy = np.asarray(nu_xy, dtype=float)
    radicand = 2.0 * (np.sqrt(ex_ey) - nu_xy) + ex_gxy
    if np.any(radicand <= 0):
        raise ValueError("Подкоренное выражение формулы Лехницкого должно быть положительным")
    return 1.0 + np.sqrt(radicand)


def kirsch_kt(nu_xy):
    """Изотропный предел: K_t = 3 при любой нормальной Пуассона."""
    return np.full(np.shape(nu_xy), 3.0, dtype=float)


def generate_analytic(n_orthotropic=600, seed=42):
    """Генерация аналитического набора методом латинского гиперкуба."""
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    unit = sampler.random(n_orthotropic)

    log_ey = -0.6 + 1.8 * unit[:, 0]
    log_g = np.log10(2.0) + (np.log10(20.0) - np.log10(2.0)) * unit[:, 1]
    nu = 0.05 + 0.35 * unit[:, 2]

    ex_ey = np.power(10.0, log_ey)
    ex_gxy = np.power(10.0, log_g)
    kt = lehnitskii_kt(ex_ey, ex_gxy, nu)

    ortho = pd.DataFrame(
        {
            "regime": "ортотропия",
            "Ex_Ey": ex_ey,
            "Ex_Gxy": ex_gxy,
            "nu_xy": nu,
            "log10_Ex_Ey": log_ey,
            "log10_Ex_Gxy": log_g,
            "Kt": kt,
        }
    )

    iso_nu = np.array([0.10, 0.20, 0.30, 0.40])
    iso = pd.DataFrame(
        {
            "regime": "изотропия",
            "Ex_Ey": np.ones(4),
            "Ex_Gxy": 2.0 * (1.0 + iso_nu),
            "nu_xy": iso_nu,
            "log10_Ex_Ey": np.zeros(4),
            "log10_Ex_Gxy": np.log10(2.0 * (1.0 + iso_nu)),
            "Kt": kirsch_kt(iso_nu),
        }
    )

    return pd.concat([ortho, iso], ignore_index=True)


def write_analytic(path=None):
    """Записать аналитический набор в CSV."""
    frame = generate_analytic()
    target = Path(path) if path else DATA_DIR / "analytic_samples.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, float_format="%.6f")
    return frame


def load_literature_fem():
    """48 точек FEM из таблицы 17.7 работы Ramírez Monares и Juárez (2024)."""
    return pd.read_csv(DATA_DIR / "literature_fem_48.csv")


def load_t700s_fem():
    """Значения K_t по приложенному отчёту для T700S при разных углах волокон."""
    return pd.DataFrame(
        {
            "alpha_deg": [0, 30, 60, 90],
            "sigma_max_pa": [527997, 490355, 376915, 236603],
            "Kt_fem": [5.28, 4.90, 3.77, 2.37],
        }
    )
