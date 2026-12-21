"""Обучение поправки к аналитическому решению и сравнение с простой моделью."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SPLIT_SEED = 42
CV_SEED = 42

ANALYTIC_ONLY = "Аналитика без поправки"
LINEAR_CORRECTION = "Линейная регрессия поправки"
SVR_CORRECTION = "SVR (RBF) поправки"
MODEL_ORDER = [ANALYTIC_ONLY, LINEAR_CORRECTION, SVR_CORRECTION]


def make_svr(C: float = 100.0, epsilon: float = 0.05):
    """SVR с гауссовым ядром для предсказания безразмерной поправки."""
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=C, epsilon=epsilon, gamma="scale"),
    )


def tune_residual_svr(X, residual):
    """Подбор C и epsilon на обучающей части по остатку k-блочной проверкой."""
    cv = KFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    grid = GridSearchCV(
        make_pipeline(StandardScaler(), SVR(kernel="rbf", gamma="scale")),
        {
            "svr__C": [10.0, 100.0, 1000.0],
            "svr__epsilon": [0.01, 0.05, 0.10],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    grid.fit(X, residual)
    return grid


def metrics(y_true, y_pred):
    """RMSE, MAE, MAPE и R^2 для одного сравнения."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_residual_models(X, y, base, test_size: float = 0.20, seed: int = SPLIT_SEED):
    """Обучить поправку SVR и линейную поправку, оценить итоговое K_t.

    Сначала предсказывается остаток r = K_t^FEM - K_t^analytics, затем
    аналитическое решение дополняется: K_t = K_t^analytics + r_hat.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    base = np.asarray(base, dtype=float)
    residual = y - base

    split = train_test_split(
        X, y, base, residual, test_size=test_size, random_state=seed
    )
    X_train, X_test = split[0], split[1]
    y_train, y_test = split[2], split[3]
    base_train, base_test = split[4], split[5]
    residual_train, residual_test = split[6], split[7]

    grid = tune_residual_svr(X_train, residual_train)
    svr = clone(grid.best_estimator_).fit(X_train, residual_train)
    linear = make_pipeline(StandardScaler(), LinearRegression()).fit(
        X_train, residual_train
    )

    svr_correction = svr.predict(X_test)
    linear_correction = linear.predict(X_test)
    final_analytic = base_test
    final_linear = base_test + linear_correction
    final_svr = base_test + svr_correction

    model_metrics = {
        ANALYTIC_ONLY: metrics(y_test, final_analytic),
        LINEAR_CORRECTION: metrics(y_test, final_linear),
        SVR_CORRECTION: metrics(y_test, final_svr),
    }
    correction_metrics = {
        LINEAR_CORRECTION: metrics(residual_test, linear_correction),
        SVR_CORRECTION: metrics(residual_test, svr_correction),
    }

    analytic_error = np.abs(final_analytic - y_test)
    svr_error = np.abs(final_svr - y_test)
    linear_error = np.abs(final_linear - y_test)

    test_frame = np.column_stack([
        X_test, y_test, base_test, residual_test,
        final_analytic, final_linear, final_svr,
    ])

    return {
        "best_params": {
            key.replace("svr__", ""): value
            for key, value in grid.best_params_.items()
        },
        "cv_rmse": float(-grid.best_score_),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "model_metrics": model_metrics,
        "correction_metrics": correction_metrics,
        "test_frame": test_frame,
        "y_test": y_test,
        "base_test": base_test,
        "residual_test": residual_test,
        "final_analytic": final_analytic,
        "final_linear": final_linear,
        "final_svr": final_svr,
        "svr_correction": svr_correction,
        "linear_correction": linear_correction,
        "improvement": {
            "analytic_error_gt5pct": float(np.mean(analytic_error / y_test > 0.05)),
            "svr_error_gt5pct": float(np.mean(svr_error / y_test > 0.05)),
            "svr_better_fraction": float(np.mean(svr_error < analytic_error)),
            "linear_better_fraction": float(np.mean(linear_error < analytic_error)),
            "analytic_mae": float(np.mean(analytic_error)),
            "svr_mae": float(np.mean(svr_error)),
            "linear_mae": float(np.mean(linear_error)),
        },
        "models": {
            "svr": svr,
            "linear": linear,
        },
    }
