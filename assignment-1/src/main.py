"""Воспроизведение анализа и сборка отчёта одной командой.

Запуск из assignment-1:  py -m src.main

Сначала отделяется 20 % данных для финального теста. Все сравнения моделей,
подбор дней и степеней, проверка переноса и диагностика выполняются только
на оставшихся 80 %. Финальный тест используется один раз после выбора модели.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from . import report
from .airfoil import (
    FEATURE_SETS,
    MODEL_ORDER,
    TARGET,
    TARGET_SCALE,
    add_features,
    from_model_target,
    load_data,
    model_grid,
    to_model_target,
)
from .evaluate import (
    bootstrap_physical_coefficients,
    configuration_groups,
    grouped_cv_metrics,
    metrics,
    out_of_fold_predictions,
    residual_by_group,
    transfer_selection_table,
    tune_and_score,
)
from .plots import (
    cv_summary_plot,
    degree_plot,
    measured_vs_predicted,
    regularization_plot,
    residual_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "airfoil_self_noise.dat"
OUT = ROOT / "results"
SEED = 42
FINAL_TEST_SIZE = 0.20
HELD_OUT_VELOCITIES = (55.5, 71.3)
SELECTION_CRITERION = (
    "Выбрать модель с наименьшим худшим RMSE на двух полностью отложенных "
    "скоростях внутри обучающей части; при равенстве сравнить средний RMSE, "
    "затем CV RMSE. Обычная кросс-валидация служит только диагностике."
)

RAW_VARIABLES = {
    "frequency_hz": ("f, Гц", "Гц"),
    "angle_deg": ("α, град", "град"),
    "chord_m": ("c, м", "м"),
    "velocity_m_s": ("U, м/с", "м/с"),
    "delta_star_m": ("δ*, м", "м"),
    "spl_db": ("SPL, дБ", "дБ"),
}


def to_db(scores, scale: str = TARGET_SCALE) -> np.ndarray:
    """Перевести метрику из масштаба обучения обратно в дБ."""
    return np.atleast_1d(from_model_target(scores, scale))


def reset_results() -> None:
    """Удалить производные файлы, чтобы сборка начиналась с чистого каталога."""
    OUT.mkdir(parents=True, exist_ok=True)
    for path in OUT.iterdir():
        if path.is_file():
            path.unlink()


def data_description(frame: pd.DataFrame) -> pd.DataFrame:
    """Диапазоны исходных переменных для отчёта."""
    rows = []
    for column, (name, unit) in RAW_VARIABLES.items():
        rows.append(
            {
                "variable": name,
                "unit": unit,
                "min": float(frame[column].min()),
                "max": float(frame[column].max()),
            }
        )
    return pd.DataFrame(rows)


def fit_search(name: str, X: pd.DataFrame, y_fit: np.ndarray):
    """Построить конвейер и подобрать параметры только на переданных данных."""
    pipeline, grid = model_grid(name)
    search, table = tune_and_score(pipeline, grid, X, y_fit, seed=SEED)
    return search, table


def main() -> None:
    reset_results()
    (OUT / "selection_criterion.txt").write_text(
        SELECTION_CRITERION, encoding="utf-8"
    )

    df = add_features(load_data(DATA_PATH))
    data_description(df).to_csv(OUT / "data_description.csv", index=False)

    y_db = df[TARGET].to_numpy(dtype=float)
    y_fit = to_model_target(y_db, TARGET_SCALE)

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=FINAL_TEST_SIZE,
        random_state=SEED,
        stratify=df["velocity_m_s"],
    )
    work = df.iloc[train_idx].reset_index(drop=True)
    final_test = df.iloc[test_idx].reset_index(drop=True)
    y_work_db = y_db[train_idx]
    y_work_fit = y_fit[train_idx]
    y_test_db = y_db[test_idx]

    pd.DataFrame(
        {"subset": ["обучающая часть", "финальный тест"], "n": [len(work), len(final_test)]}
    ).to_csv(OUT / "split_summary.csv", index=False)
    print(f"Обучающая часть: {len(work)}, финальный тест: {len(final_test)}")

    comparison_rows = []
    transfer_rows = []
    cv_tables = {}
    fitted = {}

    for name in MODEL_ORDER:
        search, table = fit_search(name, work, y_work_fit)
        best = search.best_estimator_

        train_pred_db = from_model_target(best.predict(work), TARGET_SCALE)
        train_metrics = metrics(y_work_db, train_pred_db)

        oof_fit = out_of_fold_predictions(best, work, y_work_fit, seed=SEED)
        oof_db = from_model_target(oof_fit, TARGET_SCALE)
        cv_metrics = metrics(y_work_db, oof_db)

        comparison_rows.append(
            {
                "model": name,
                "best_params": str(search.best_params_),
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_mape": train_metrics["mape"],
                "train_r2": train_metrics["r2"],
                "cv_mae": cv_metrics["mae"],
                "cv_rmse": cv_metrics["rmse"],
                "cv_mape": cv_metrics["mape"],
                "cv_r2": cv_metrics["r2"],
                "cv_grid_rmse": float(to_db(-search.best_score_)[0]),
            }
        )
        cv_tables[name] = table
        fitted[name] = best

        for held_u in HELD_OUT_VELOCITIES:
            mask = work["velocity_m_s"].to_numpy() == held_u
            X_tr, X_val = work.iloc[~mask].copy(), work.iloc[mask].copy()
            y_tr_fit, y_val_db = y_work_fit[~mask], y_work_db[mask]

            search_h, _ = fit_search(name, X_tr, y_tr_fit)
            pred_db = from_model_target(search_h.best_estimator_.predict(X_val), TARGET_SCALE)
            result = metrics(y_val_db, pred_db)

            frame = X_val.copy()
            frame["measured_spl"] = y_val_db
            frame["predicted_spl"] = pred_db
            frame["residual"] = y_val_db - pred_db
            frame.to_csv(OUT / f"transfer_predictions_U{held_u:g}_{name}.csv", index=False)

            transfer_rows.append(
                {
                    "held_out_U_m_s": held_u,
                    "model": name,
                    "n_test": len(y_val_db),
                    "cv_rmse_train": float(to_db(-search_h.best_score_)[0]),
                    "mae": result["mae"],
                    "rmse": result["rmse"],
                    "mape": result["mape"],
                    "r2": result["r2"],
                }
            )
        print(
            f"{name:20s} CV={cv_metrics['rmse']:6.3f} дБ, "
            f"train={train_metrics['rmse']:6.3f} дБ"
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    transfer = pd.DataFrame(transfer_rows)
    transfer.to_csv(OUT / "transfer_validation.csv", index=False)

    selection = transfer_selection_table(transfer)
    selection = selection.merge(
        comparison[["model", "cv_rmse", "best_params"]], on="model", how="left"
    )
    selection.to_csv(OUT / "model_selection.csv", index=False)
    selected = str(selection.loc[0, "model"])
    cv_best = str(comparison.sort_values("cv_rmse").iloc[0]["model"])
    print(f"\nПо критерию переноса выбрана модель: {selected}")

    # Финальная модель дообучается на всех 80 %, параметры уже зафиксированы.
    final_model = clone(fitted[selected]).fit(work, y_work_fit)
    final_pred_db = from_model_target(final_model.predict(final_test), TARGET_SCALE)
    final_result = metrics(y_test_db, final_pred_db)

    final_row = comparison[comparison["model"] == selected].iloc[0]
    final_metrics = pd.DataFrame(
        [
            {"subset": "train", **{k: final_row[f"train_{k}"] for k in ["mae", "rmse", "mape", "r2"]}},
            {"subset": "CV", **{k: final_row[f"cv_{k}"] for k in ["mae", "rmse", "mape", "r2"]}},
            {"subset": "финальный тест", **final_result},
        ]
    )
    final_metrics["subset"] = final_metrics["subset"].str.strip()
    final_metrics.to_csv(OUT / "final_metrics.csv", index=False)
    print(
        "Финальный тест: "
        f"MAE={final_result['mae']:.3f}, RMSE={final_result['rmse']:.3f}, "
        f"MAPE={final_result['mape']:.2f} %, R2={final_result['r2']:.3f}"
    )

    pred_frame = final_test.copy()
    pred_frame["measured_spl"] = y_test_db
    pred_frame["predicted_spl"] = final_pred_db
    pred_frame["residual"] = y_test_db - final_pred_db
    pred_frame.to_csv(OUT / "predictions_test.csv", index=False)

    # Сравнение масштабов цели только внутри обучающей части.
    scale_rows = []
    for scale in ["db", "log_pressure"]:
        y_work_scale = to_model_target(y_work_db, scale)
        pipeline_s, grid_s = model_grid(selected)
        search_s, _ = tune_and_score(pipeline_s, grid_s, work, y_work_scale, seed=SEED)
        oof_s = out_of_fold_predictions(search_s.best_estimator_, work, y_work_scale, seed=SEED)
        pred_s_db = from_model_target(oof_s, scale)
        result = metrics(y_work_db, pred_s_db)
        scale_rows.append(
            {
                "target_scale": scale,
                "best_params": str(search_s.best_params_),
                **result,
            }
        )
    pd.DataFrame(scale_rows).to_csv(OUT / "target_scale_cv.csv", index=False)

    # Сложность модели:(train, CV) только на обучающей части.
    degree_rows = []
    for name, degree in [
        ("ols_physical", 1),
        ("poly2_physical", 2),
        ("poly3_physical", 3),
    ]:
        row = comparison[comparison["model"] == name].iloc[0]
        degree_rows.append(
            {
                "degree": degree,
                "model": name,
                "train_rmse": row["train_rmse"],
                "cv_rmse": row["cv_rmse"],
                "gap": row["cv_rmse"] - row["train_rmse"],
            }
        )
    degree = pd.DataFrame(degree_rows)
    degree.to_csv(OUT / "cv_degree.csv", index=False)

    # Кривые регуляризации.
    curves = {}
    for name in ["ridge_poly2", "lasso_poly2", "elasticnet_poly2"]:
        table = cv_tables[name].copy()
        table["cv_rmse_db"] = to_db(table["cv_rmse"], TARGET_SCALE)
        table.to_csv(OUT / f"cv_{name}.csv", index=False)
        plot_table = table
        if name == "elasticnet_poly2" and "model__l1_ratio" in plot_table.columns:
            plot_table = plot_table[np.isclose(plot_table["model__l1_ratio"], 0.5)]
        curves[name] = {
            "x": plot_table["model__alpha"].to_numpy(),
            "y": plot_table["cv_rmse_db"].to_numpy(),
        }

    # Устойчивость коэффициентов и корреляции признаков.
    boot = bootstrap_physical_coefficients(work, y_work_db, "physical", n_boot=400, seed=SEED)
    boot.to_csv(OUT / "bootstrap_coefficients.csv", index=False)
    boot_strouhal = bootstrap_physical_coefficients(
        work, y_work_db, "strouhal", n_boot=400, seed=SEED
    )
    boot_strouhal.to_csv(OUT / "bootstrap_coefficients_strouhal.csv", index=False)
    work[FEATURE_SETS["physical"] + ["log_fc_u"]].corr().to_csv(
        OUT / "feature_correlations.csv"
    )

    # Остатки на финальном тесте и на отложенном режиме.
    residual_columns = ["velocity_m_s", "angle_deg", "log_fc_u", "predicted_spl"]
    residual_summaries = []
    for column in residual_columns:
        grouped = residual_by_group(pred_frame, pred_frame["residual"], column, bins=5)
        grouped.to_csv(OUT / f"residual_by_{column}.csv", index=False)
        eligible = grouped[grouped["count"] >= 10]
        worst = eligible.iloc[eligible["mean"].abs().argmax()]
        residual_summaries.append(
            {
                "feature": column,
                "count": int(worst["count"]),
                "low": worst[column + "_low"],
                "high": worst[column + "_high"],
                "mean_residual": worst["mean"],
            }
        )
    pd.DataFrame(residual_summaries).to_csv(OUT / "residual_summary.csv", index=False)

    transfer_frame = pd.read_csv(
        OUT / f"transfer_predictions_U71.3_{selected}.csv"
    )
    transfer_bins = []
    for column in ["angle_deg", "chord_m", "log_fc_u"]:
        grouped = residual_by_group(transfer_frame, transfer_frame["residual"], column, bins=5)
        grouped.to_csv(OUT / f"transfer_residual_by_{column}.csv", index=False)
        eligible = grouped[grouped["count"] >= 10]
        worst = eligible.iloc[eligible["mean"].abs().argmax()]
        transfer_bins.append(
            {
                "feature": column,
                "count": int(worst["count"]),
                "low": worst[column + "_low"],
                "high": worst[column + "_high"],
                "mean_residual": worst["mean"],
            }
        )
    pd.DataFrame(transfer_bins).to_csv(OUT / "transfer_residual_summary.csv", index=False)

    worst_point = transfer_frame.loc[transfer_frame["residual"].idxmin()].copy()
    worst_point.to_frame().T.to_csv(OUT / "worst_transfer_point.csv", index=False)

    # Дополнительная диагностика: вся конфигурация отложена целиком.
    groups_work = configuration_groups(work)
    group_rows = []
    for name in dict.fromkeys([selected, cv_best]):
        result = grouped_cv_metrics(
            fitted[name], work, y_work_fit, groups_work, target_scale=TARGET_SCALE
        )
        group_rows.append({"model": name, "n_groups": len(np.unique(groups_work)), **result})
    pd.DataFrame(group_rows).to_csv(OUT / "grouped_cv_metrics.csv", index=False)

    # Рисунки.
    measured_vs_predicted(
        y_test_db, final_pred_db, final_result["r2"], OUT / "measured_vs_predicted.png"
    )
    residual_diagnostics(pred_frame, pred_frame["residual"], OUT / "residual_diagnostics.png")
    cv_summary_plot(comparison, OUT / "cv_model_comparison.png")
    degree_plot(degree, OUT / "degree_vs_error.png")
    regularization_plot(curves, OUT / "cv_regularization.png")

    context = {
        "seed": SEED,
        "final_test_size": FINAL_TEST_SIZE,
        "n_work": len(work),
        "n_test": len(final_test),
        "selected_model": selected,
        "selected_params": str(selection.loc[0, "best_params"]),
        "cv_best_model": cv_best,
        "target_scale": TARGET_SCALE,
        "selection_criterion": SELECTION_CRITERION,
    }
    (OUT / "analysis_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    pdf = report.build_report()
    print(f"Отчёт: {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
