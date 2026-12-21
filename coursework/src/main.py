"""Воспроизведение расчёта и сборка отчёта."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import fem, figures, models, report
from .data import (
    FEATURES,
    N_LHS_MATERIALS,
    RATIOS,
    generate_fem_dataset,
    write_fem_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"


def _save_json(name: str, value):
    path = RESULTS_DIR / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _save_table(name: str, frame: pd.DataFrame):
    path = TABLES_DIR / name
    frame.to_csv(path, index=False, float_format="%.6f", encoding="utf-8-sig")
    return path


def _error_by_ratio(fit_result: dict) -> pd.DataFrame:
    columns = FEATURES + [
        "kt_fem", "kt_infinite", "residual",
        "kt_analytic", "kt_linear", "kt_svr",
    ]
    frame = pd.DataFrame(fit_result["test_frame"], columns=columns)
    rows = []
    for ratio, group in frame.groupby("d_over_w", sort=True):
        analytic_error = (group["kt_analytic"] - group["kt_fem"]).abs()
        linear_error = (group["kt_linear"] - group["kt_fem"]).abs()
        svr_error = (group["kt_svr"] - group["kt_fem"]).abs()
        rows.append({
            "d_over_w": float(ratio),
            "n": int(len(group)),
            "analytic_mae": float(analytic_error.mean()),
            "linear_mae": float(linear_error.mean()),
            "svr_mae": float(svr_error.mean()),
            "analytic_error_gt5pct": float((analytic_error / group["kt_fem"] > 0.05).mean()),
            "svr_error_gt5pct": float((svr_error / group["kt_fem"] > 0.05).mean()),
        })
    return pd.DataFrame(rows)


def main():
    dataset = write_fem_dataset()
    convergence = fem.mesh_convergence()

    X = dataset[FEATURES].to_numpy(dtype=float)
    y = dataset["kt_fem"].to_numpy(dtype=float)
    base = dataset["kt_infinite"].to_numpy(dtype=float)
    fit_result = models.fit_residual_models(X, y, base)

    error_by_ratio = _error_by_ratio(fit_result)

    figures_list = [
        figures.plot_fem_surface(dataset),
        figures.plot_residual_surface(dataset),
        figures.plot_parity(fit_result),
        figures.plot_error_by_ratio(error_by_ratio),
        figures.plot_mesh_convergence(convergence),
    ]

    model_table = pd.DataFrame([
        {"model": name, **fit_result["model_metrics"][name]}
        for name in models.MODEL_ORDER
    ])
    correction_table = pd.DataFrame([
        {"model": name, **fit_result["correction_metrics"][name]}
        for name in [models.LINEAR_CORRECTION, models.SVR_CORRECTION]
    ])

    columns = FEATURES + [
        "kt_fem", "kt_infinite", "residual",
        "kt_analytic", "kt_linear", "kt_svr",
    ]
    predictions = pd.DataFrame(fit_result["test_frame"], columns=columns)
    for name in ["kt_analytic", "kt_linear", "kt_svr"]:
        predictions[f"abs_error_{name}"] = (predictions[name] - predictions["kt_fem"]).abs()

    _save_table("model_metrics.csv", model_table)
    _save_table("correction_metrics.csv", correction_table)
    _save_table("predictions.csv", predictions)
    _save_table("error_by_ratio.csv", error_by_ratio)
    _save_table("mesh_convergence.csv", convergence)

    full_metrics = {
        "dataset": {
            "n_total": int(len(dataset)),
            "n_materials": int(dataset[["Ex_Ey", "Ex_Gxy", "nu_xy"]].drop_duplicates().shape[0]),
            "n_lhs_materials": N_LHS_MATERIALS,
            "n_isotropic_materials": 4,
            "n_ratios": len(RATIOS),
            "ratio_min": float(dataset["d_over_w"].min()),
            "ratio_max": float(dataset["d_over_w"].max()),
            "ex_ey_min": float(dataset["Ex_Ey"].min()),
            "ex_ey_max": float(dataset["Ex_Ey"].max()),
            "ex_g_min": float(dataset["Ex_Gxy"].min()),
            "ex_g_max": float(dataset["Ex_Gxy"].max()),
            "nu_min": float(dataset["nu_xy"].min()),
            "nu_max": float(dataset["nu_xy"].max()),
            "kt_infinite_min": float(dataset["kt_infinite"].min()),
            "kt_infinite_max": float(dataset["kt_infinite"].max()),
            "kt_fem_min": float(dataset["kt_fem"].min()),
            "kt_fem_max": float(dataset["kt_fem"].max()),
            "residual_min": float(dataset["residual"].min()),
            "residual_max": float(dataset["residual"].max()),
        },
        "mesh": {
            "selected_nr": fem.MESH_NR,
            "selected_na_per_quadrant": fem.MESH_NA_PER_QUADRANT,
            "kt_finest": float(convergence["kt_fem"].iloc[-1]),
            "kt_selected": float(convergence["kt_fem"].iloc[2]),
            "last_change": float(convergence["delta_prev"].iloc[-1]),
        },
        "best_params": fit_result["best_params"],
        "cv_rmse": fit_result["cv_rmse"],
        "n_train": fit_result["n_train"],
        "n_test": fit_result["n_test"],
        "models": fit_result["model_metrics"],
        "correction_metrics": fit_result["correction_metrics"],
        "improvement": fit_result["improvement"],
        "figures": [path.name for path in figures_list],
    }
    _save_json("metrics.json", full_metrics)

    context = {
        **full_metrics["dataset"],
        **fit_result["improvement"],
        "n_train": fit_result["n_train"],
        "n_test": fit_result["n_test"],
        "best_C": fit_result["best_params"]["C"],
        "best_epsilon": fit_result["best_params"]["epsilon"],
        "cv_rmse": fit_result["cv_rmse"],
        "model_order": models.MODEL_ORDER,
        "metrics": fit_result["model_metrics"],
        "correction_metrics": fit_result["correction_metrics"],
        "mesh": full_metrics["mesh"],
        "mesh_frame": convergence,
        "error_by_ratio": error_by_ratio,
        "n_mesh_levels": len(convergence),
    }

    report.write_latex(context)
    pdf = report.build_pdf()

    svr_rmse = fit_result["model_metrics"][models.SVR_CORRECTION]["rmse"]
    analytic_rmse = fit_result["model_metrics"][models.ANALYTIC_ONLY]["rmse"]
    print(f"МКЭ-расчётов: {len(dataset)}")
    print(f"Лучшие параметры SVR: {fit_result['best_params']}")
    print(f"SVR: RMSE={svr_rmse:.4f}; аналитика: RMSE={analytic_rmse:.4f}")
    print(f"Доля точек с ошибкой аналитики >5%: {fit_result['improvement']['analytic_error_gt5pct']:.3f}")
    print(f"Отчёт: {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
