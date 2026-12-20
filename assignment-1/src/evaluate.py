"""Метрики, кросс-валидация, бутстреп и диагностика остатков."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, cross_val_predict

from .airfoil import FEATURE_SETS, from_model_target, make_pipeline


def metrics(y_true, y_pred) -> dict:
    """Вернуть MAE, RMSE, MAPE и R2 для одного набора предсказаний."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def kfold(seed: int = 42, n_splits: int = 5) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def tune_and_score(pipeline, grid, X, y, seed: int = 42):
    """Подобрать параметры на X/y и вернуть поиск с таблицей CV."""
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="neg_root_mean_squared_error",
        cv=kfold(seed),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    results = search.cv_results_
    rows = []
    for index, params in enumerate(results["params"]):
        row = dict(params)
        row["cv_rmse"] = float(-results["mean_test_score"][index])
        row["cv_rmse_std"] = float(results["std_test_score"][index])
        rows.append(row)
    return search, pd.DataFrame(rows)


def out_of_fold_predictions(best_estimator, X, y, seed: int = 42) -> np.ndarray:
    """Вневыборочные предсказания для честной CV-оценки выбранной модели."""
    return cross_val_predict(
        clone(best_estimator), X, y, cv=kfold(seed), n_jobs=-1
    )


def configuration_groups(X: pd.DataFrame) -> np.ndarray:
    """Одна группа на физическую конфигурацию."""
    keys = ["angle_deg", "chord_m", "velocity_m_s", "delta_star_m"]
    return X[keys].astype(str).agg("|".join, axis=1).to_numpy()


def grouped_cv_metrics(
    estimator,
    X,
    y_fit,
    groups,
    target_scale: str = "log_pressure",
    n_splits: int = 5,
) -> dict:
    """CV с отложением всей конфигурации; метрики возвращаются в дБ."""
    pred_fit = cross_val_predict(
        clone(estimator),
        X,
        y_fit,
        cv=GroupKFold(n_splits=n_splits),
        groups=groups,
        n_jobs=-1,
    )
    return metrics(
        from_model_target(y_fit, target_scale),
        from_model_target(pred_fit, target_scale),
    )


def transfer_selection_table(validation: pd.DataFrame) -> pd.DataFrame:
    """Ранжировать модели по худшему RMSE на отложенных режимах."""
    held = sorted(validation["held_out_U_m_s"].unique())
    rmse_wide = validation.pivot(
        index="model", columns="held_out_U_m_s", values="rmse"
    )
    r2_wide = validation.pivot(index="model", columns="held_out_U_m_s", values="r2")

    rows = []
    for model in rmse_wide.index:
        rmse_values = rmse_wide.loc[model, held].to_numpy(dtype=float)
        r2_values = r2_wide.loc[model, held].to_numpy(dtype=float)
        row = {"model": model}
        for speed, value in zip(held, rmse_values):
            row[f"rmse_U{speed:g}"] = float(value)
        row["worst_rmse"] = float(np.max(rmse_values))
        row["mean_rmse"] = float(np.mean(rmse_values))
        row["worst_r2"] = float(np.min(r2_values))
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["worst_rmse", "mean_rmse"])
        .reset_index(drop=True)
    )


def bootstrap_physical_coefficients(
    X,
    y,
    feature_set: str = "physical",
    n_boot: int = 400,
    seed: int = 42,
):
    """Бутстреп коэффициентов линейной модели в физическом базисе.

    Коэффициенты возвращаются и в стандартизованном виде, и в исходных
    единицах признаков. Второй набор удобно читать как изменение SPL в дБ
    при изменении признака на одну единицу.
    """
    rng = np.random.default_rng(seed)
    columns = FEATURE_SETS[feature_set]
    pipeline = make_pipeline(feature_set, 1, LinearRegression())
    n = len(y)
    standardized = []
    physical = []
    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        pipeline.fit(X.iloc[index], np.asarray(y)[index])
        model = pipeline.named_steps["model"]
        scaler = pipeline.named_steps["scale"]
        coef_std = model.coef_
        coef_raw = coef_std / scaler.scale_
        standardized.append(coef_std)
        physical.append(coef_raw)

    standardized = np.asarray(standardized)
    physical = np.asarray(physical)

    rows = []
    for j, name in enumerate(columns):
        std_values = standardized[:, j]
        raw_values = physical[:, j]
        rows.append(
            {
                "feature": name,
                "median": float(np.median(std_values)),
                "q05": float(np.quantile(std_values, 0.05)),
                "q95": float(np.quantile(std_values, 0.95)),
                "positive_fraction": float(np.mean(std_values > 0)),
                "sd": float(np.std(std_values, ddof=1)),
                "raw_median": float(np.median(raw_values)),
                "raw_q05": float(np.quantile(raw_values, 0.05)),
                "raw_q95": float(np.quantile(raw_values, 0.95)),
            }
        )
    return pd.DataFrame(rows)


def residual_by_group(frame: pd.DataFrame, residuals, column: str, bins: int = 5):
    """Средний остаток в квантильных интервалах физического признака."""
    temp = pd.DataFrame(
        {column: frame[column].to_numpy(), "residual": np.asarray(residuals)}
    )
    temp["bin"] = pd.qcut(temp[column], q=bins, duplicates="drop")
    grouped = temp.groupby("bin", observed=True)["residual"]
    out = grouped.agg(count="count", mean="mean", median="median").reset_index()
    out[column + "_low"] = [interval.left for interval in out["bin"]]
    out[column + "_high"] = [interval.right for interval in out["bin"]]
    return out
