from __future__ import annotations

from sklearn.decomposition import PCA, TruncatedSVD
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
PRIMARY_NAME = "PR-AUC"

MODEL_ORDER = ["dummy", "logistic", "knn", "svm", "tree", "forest", "hgb"]
DISPLAY = {
    "dummy": "Dummy",
    "logistic": "Логистическая регрессия",
    "knn": "kNN",
    "svm": "SVM (RBF)",
    "tree": "Решающее дерево",
    "forest": "Случайный лес",
    "hgb": "Градиентный бустинг",
}

GRIDS = {
    "logistic": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "knn": {"model__n_neighbors": [5, 11, 21], "model__weights": ["uniform", "distance"]},
    "svm": {"model__C": [0.5, 1.0, 2.0], "model__gamma": ["scale", 0.01]},
    "tree": {"model__max_depth": [2, 3, 5, 8, None], "model__min_samples_leaf": [1, 5, 10, 20]},
    "forest": {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 5, 10], "model__n_estimators": [200]},
}

HGB_SPACE = {
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_iter": [100, 200, 300],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [10, 20, 40],
    "model__l2_regularization": [0.0, 1.0],
}


def make_preprocessor(scale: bool) -> list:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def make_model(name: str, pca_components: int | None = None, scale: bool | None = None, **params):
    # scale=None means default for the model.
    default_scale = name in {"logistic", "knn", "svm"}
    use_scale = default_scale if scale is None else scale

    if name == "dummy":
        model = DummyClassifier(strategy="most_frequent")
    elif name == "logistic":
        cfg = dict(max_iter=4000, class_weight="balanced", solver="lbfgs", random_state=RANDOM_STATE)
        cfg.update(params)
        model = LogisticRegression(**cfg)
    elif name == "knn":
        cfg = dict(n_neighbors=15, weights="distance")
        cfg.update(params)
        model = KNeighborsClassifier(**cfg)
    elif name == "svm":
        cfg = dict(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=RANDOM_STATE)
        cfg.update(params)
        model = SVC(**cfg)
    elif name == "tree":
        cfg = dict(random_state=RANDOM_STATE, class_weight="balanced")
        cfg.update(params)
        model = DecisionTreeClassifier(**cfg)
    elif name == "forest":
        cfg = dict(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)
        cfg.update(params)
        model = RandomForestClassifier(**cfg)
    elif name == "hgb":
        cfg = dict(random_state=RANDOM_STATE, early_stopping=False, class_weight="balanced", max_iter=200)
        cfg.update(params)
        model = HistGradientBoostingClassifier(**cfg)
    else:
        raise ValueError(name)

    steps = make_preprocessor(use_scale)
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)


def make_search(name: str, pca_components: int | None = None):
    if name == "hgb":
        return RandomizedSearchCV(
            make_model(name, pca_components=pca_components),
            param_distributions=HGB_SPACE,
            n_iter=8,
            scoring=PRIMARY_METRIC,
            cv=CV,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
    return GridSearchCV(
        make_model(name, pca_components=pca_components),
        param_grid=GRIDS[name],
        scoring=PRIMARY_METRIC,
        cv=CV,
        n_jobs=1,
        refit=True,
    )
