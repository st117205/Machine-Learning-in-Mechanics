"""Model pipelines, compact search spaces and the cross-validation split."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
PRIMARY_METRIC = "average_precision"
PRIMARY_METRIC_NAME = "PR-AUC"

MODEL_ORDER = ["dummy", "logistic", "knn", "svm", "tree", "forest", "hgb"]

DISPLAY_NAMES = {
    "dummy": "Dummy",
    "logistic": "Логистическая регрессия",
    "knn": "kNN",
    "svm": "SVM (RBF)",
    "tree": "Решающее дерево",
    "forest": "Случайный лес",
    "hgb": "Градиентный бустинг",
}

# Grids are deliberately compact: enough to see the main trade-off without
# turning the study into a computing benchmark.
GRIDS = {
    "logistic": {"model__C": [0.01, 0.1, 1.0]},
    "knn": {
        "model__n_neighbors": [5, 15],
        "model__weights": ["uniform", "distance"],
    },
    "svm": {"model__C": [0.3, 1.0]},
    "tree": {
        "model__max_depth": [3, 4, 5, 6, 8, None],
        "model__min_samples_leaf": [1, 5, 20],
    },
    "forest": {
        "model__max_depth": [8, 12, None],
        "model__min_samples_leaf": [1, 10],
    },
}

HGB_SPACE = {
    "model__learning_rate": [0.05, 0.1, 0.2],
    "model__max_iter": [100, 200, 300],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 50],
    "model__l2_regularization": [0.0, 1.0],
}


def _imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=True)


def _make_pipeline(estimator, scale: bool) -> Pipeline:
    steps = [("imputer", _imputer())]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def make_model(name: str, **params):
    """Build one pipeline with median imputation inside it."""
    if name == "dummy":
        return _make_pipeline(DummyClassifier(strategy="prior"), scale=False)
    if name == "logistic":
        defaults = dict(max_iter=2000, class_weight="balanced", solver="lbfgs", n_jobs=-1)
        defaults.update(params)
        return _make_pipeline(LogisticRegression(**defaults), scale=True)
    if name == "knn":
        defaults = dict(n_neighbors=15, weights="distance", n_jobs=-1)
        defaults.update(params)
        return _make_pipeline(KNeighborsClassifier(**defaults), scale=True)
    if name == "svm":
        defaults = dict(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            cache_size=1000,
            max_iter=5000,
            random_state=RANDOM_STATE,
        )
        defaults.update(params)
        return _make_pipeline(SVC(**defaults), scale=True)
    if name == "tree":
        defaults = dict(random_state=RANDOM_STATE, class_weight="balanced")
        defaults.update(params)
        return _make_pipeline(DecisionTreeClassifier(**defaults), scale=False)
    if name == "forest":
        defaults = dict(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        defaults.update(params)
        return _make_pipeline(RandomForestClassifier(**defaults), scale=False)
    if name == "hgb":
        defaults = dict(
            learning_rate=0.1,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.0,
            early_stopping=False,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        defaults.update(params)
        return _make_pipeline(HistGradientBoostingClassifier(**defaults), scale=False)
    raise ValueError(f"unknown model: {name}")


def make_search(name: str):
    """Return a grid or random search for one model."""
    if name == "hgb":
        return RandomizedSearchCV(
            make_model(name),
            HGB_SPACE,
            n_iter=8,
            scoring=PRIMARY_METRIC,
            cv=CV,
            n_jobs=1,
            random_state=RANDOM_STATE,
            refit=True,
            verbose=0,
        )
    if name not in GRIDS:
        raise ValueError(f"no search space for {name}")
    search_jobs = {"logistic": -1, "knn": -1, "svm": 2, "tree": -1, "forest": 1}[name]
    return GridSearchCV(
        make_model(name),
        GRIDS[name],
        scoring=PRIMARY_METRIC,
        cv=CV,
        n_jobs=search_jobs,
        refit=True,
        verbose=0,
    )


def search_space_table() -> list[dict]:
    rows = []
    for name, grid in GRIDS.items():
        parts = [f"{key.replace('model__', '')}: {values}" for key, values in grid.items()]
        rows.append(
            {
                "model": DISPLAY_NAMES[name],
                "search": "GridSearchCV",
                "space": "; ".join(parts),
            }
        )
    parts = [f"{key.replace('model__', '')}: {values}" for key, values in HGB_SPACE.items()]
    rows.append(
        {
            "model": DISPLAY_NAMES["hgb"],
            "search": "RandomizedSearchCV, 8 вариантов",
            "space": "; ".join(parts),
        }
    )
    return rows
