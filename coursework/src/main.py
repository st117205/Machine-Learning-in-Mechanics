"""Воспроизведение расчёта и сборка отчёта."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures, models, report
from .data import (
    FEATURES,
    DATA_DIR,
    lehnitskii_kt,
    load_literature_fem,
    load_t700s_fem,
    write_analytic,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"

MODEL_ORDER = ["SVR (RBF)", "Полином 2-й степени", "Случайный лес", "Линейная регрессия"]


def _save_json(name, value):
    path = RESULTS_DIR / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_table(name, frame):
    path = TABLES_DIR / name
    frame.to_csv(path, index=False, float_format="%.6f", encoding="utf-8-sig")


def main():
    analytic = write_analytic(DATA_DIR / "analytic_samples.csv")
    literature = load_literature_fem()
    t700 = load_t700s_fem()

    X = analytic[FEATURES].to_numpy(dtype=float)
    y = analytic["Kt"].to_numpy(dtype=float)
    main_fit = models.fit_main_model(X, y)

    lit_X = literature[["L_t", "w_r"]].to_numpy(dtype=float)
    lit_y = literature["Kt_fem"].to_numpy(dtype=float)
    lit_result = models.benchmark_literature(lit_X, lit_y, main_fit["best_params"])

    analytic_t700 = float(
        lehnitskii_kt(230.0 / 15.0, 230.0 / 24.0, 0.28)
    )
    fem_t700 = float(t700.loc[t700["alpha_deg"] == 0, "Kt_fem"].iloc[0])
    diff_t700 = abs(analytic_t700 - fem_t700) / fem_t700 * 100.0

    fig_paths = [
        figures.plot_analytic_surface(),
        figures.plot_main_results(main_fit["y_test"], main_fit["y_pred"]),
        figures.plot_literature_fem(lit_y, lit_result["prediction"]),
    ]

    metrics = main_fit["metrics"]
    svr_rmse = metrics["SVR (RBF)"]["rmse"]
    all_metrics = {
        "best_params": main_fit["best_params"],
        "cv_rmse": main_fit["cv_rmse"],
        "n_train": main_fit["n_train"],
        "n_test": main_fit["n_test"],
        "models": metrics,
        "literature": {k: v for k, v in lit_result.items() if k != "prediction"},
        "t700s": {
            "analytic": analytic_t700,
            "fem": fem_t700,
            "difference_pct": diff_t700,
        },
        "figures": [path.name for path in fig_paths],
    }
    _save_json("metrics.json", all_metrics)

    model_table = pd.DataFrame(
        [
            {"model": name, **metrics[name]}
            for name in MODEL_ORDER
        ]
    )
    _save_table("model_metrics.csv", model_table)

    lit_table = literature.copy()
    lit_table["SVR_LOO_prediction"] = lit_result["prediction"]
    _save_table("literature_predictions.csv", lit_table)

    context = {
        "n_total": int(len(analytic)),
        "n_ortho": int((analytic["regime"] == "ортотропия").sum()),
        "n_iso": int((analytic["regime"] == "изотропия").sum()),
        "n_lit": int(len(literature)),
        "n_test": int(main_fit["n_test"]),
        "r_min": float(analytic["Ex_Ey"].min()),
        "r_max": float(analytic["Ex_Ey"].max()),
        "g_min": float(analytic["Ex_Gxy"].min()),
        "g_max": float(analytic["Ex_Gxy"].max()),
        "nu_min": float(analytic["nu_xy"].min()),
        "nu_max": float(analytic["nu_xy"].max()),
        "kt_min": float(analytic["Kt"].min()),
        "kt_max": float(analytic["Kt"].max()),
        "best_params": main_fit["best_params"],
        "metrics": metrics,
        "model_order": MODEL_ORDER,
        "poly_ratio": metrics["Полином 2-й степени"]["rmse"] / svr_rmse,
        "rf_ratio": metrics["Случайный лес"]["rmse"] / svr_rmse,
        "lin_ratio": metrics["Линейная регрессия"]["rmse"] / svr_rmse,
        "t700_analytic": analytic_t700,
        "t700_fem": fem_t700,
        "t700_diff": diff_t700,
        "lit_metrics": {k: v for k, v in lit_result.items() if k != "prediction"},
    }

    report.write_latex(context)
    pdf = report.build_pdf()

    print(f"Аналитических точек: {len(analytic)}")
    print(f"Лучшие параметры SVR: {main_fit['best_params']}")
    print(f"SVR на отложенной доле: RMSE={svr_rmse:.4f}, R2={metrics['SVR (RBF)']['r2']:.5f}")
    print(f"SVR на литературной выборке: RMSE={lit_result['rmse']:.4f}, R2={lit_result['r2']:.4f}")
    print(f"Отчёт: {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
