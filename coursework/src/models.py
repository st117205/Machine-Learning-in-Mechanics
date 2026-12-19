"""Обучение SVR, сравнение с простыми моделями и проверка на литературных данных."""

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

SPLIT_SEED = 42
CV_SEED = 42


def make_svr(C=100.0, epsilon=0.005):
    """Одна и та же конфигурация SVR для основного и литературного наборов."""
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=C, epsilon=epsilon, gamma="scale"),
    )


def tune_svr(X, y):
    """Подбор C и epsilon только на обучающей части основного набора."""
    cv = KFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    grid = GridSearchCV(
        make_pipeline(StandardScaler(), SVR(kernel="rbf", gamma="scale")),
        {"svr__C": [1.0, 10.0, 100.0, 1000.0], "svr__epsilon": [0.005, 0.01, 0.05]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    grid.fit(X, y)
    return grid


def baseline_models():
    return {
        "Линейная регрессия": make_pipeline(StandardScaler(), LinearRegression()),
        "Полином 2-й степени": make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            Ridge(alpha=0.01),
        ),
        "Случайный лес": RandomForestRegressor(
            n_estimators=200, random_state=SPLIT_SEED, n_jobs=-1
        ),
    }


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_main_model(X, y):
    """Обучить SVR и базовые модели, оценить их на отложенной доле."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SPLIT_SEED
    )

    grid = tune_svr(X_train, y_train)
    best = clone(grid.best_estimator_).fit(X_train, y_train)
    svr_pred = best.predict(X_test)

    results = {"SVR (RBF)": metrics(y_test, svr_pred)}
    for name, model in baseline_models().items():
        fitted = clone(model).fit(X_train, y_train)
        results[name] = metrics(y_test, fitted.predict(X_test))

    return {
        "best_params": {k.replace("svr__", ""): v for k, v in grid.best_params_.items()},
        "cv_rmse": float(-grid.best_score_),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "y_test": y_test,
        "y_pred": svr_pred,
        "metrics": results,
        "model": best,
    }


def benchmark_literature(X, y, params):
    """Проверка SVR на 48 точках FEM из статьи методом «один против всех»."""
    model = make_svr(
        C=float(params["C"]),
        epsilon=float(params["epsilon"]),
    )
    prediction = cross_val_predict(clone(model), X, y, cv=LeaveOneOut())
    return {"prediction": prediction, **metrics(y, prediction)}
