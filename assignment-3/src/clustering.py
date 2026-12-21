"""Кластеризация латентных режимов SECOM.

Три обязательных алгоритма получают одну фиксированную подвыборку и одни и
те же 8 PCA-координат. Масштаб латентных координат задаётся StandardScaler,
обученным на этой подвыборке. Метки брака участвуют только в последующей
проверке состава групп и не используются для выбора числа кластеров.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import RANDOM_STATE

METHODS = ["KMeans", "Иерархия Варда", "DBSCAN"]
K_VALUES = [2, 3, 4, 5, 6]
N_CLUSTER_PCA = 8
N_BOOT = 10
SAMPLE_SIZE = 1000
CLUSTER_SAMPLE_SIZE = SAMPLE_SIZE
DENDROGRAM_SAMPLE = 60


def choose_subsample(X, size: int = SAMPLE_SIZE, seed: int = RANDOM_STATE) -> np.ndarray:
    """Одна фиксированная подвыборка для всех трёх алгоритмов."""
    n = len(X)
    k = min(int(size), n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


def prepare_latent_scores(X, n_components: int = 8, seed: int = RANDOM_STATE, size: int = SAMPLE_SIZE):
    """PCA по фиксированной подвыборке и явная стандартизация латентных координат."""
    idx = choose_subsample(X, size=size, seed=seed)
    X_sample = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, svd_solver="randomized", random_state=seed)),
    ])
    Z = pipe.fit_transform(X_sample)
    latent_scaler = StandardScaler().fit(Z)
    S = latent_scaler.transform(Z)
    return Z, S, idx, pipe, latent_scaler


def run_method(method: str, params: dict, S, seed: int = RANDOM_STATE):
    """Обучить алгоритм на одной и той же подвыборке и вернуть метки."""
    if method == "KMeans":
        model = KMeans(n_clusters=int(params["k"]), n_init=20, random_state=seed)
        labels = model.fit_predict(S)
        return labels, model
    if method == "Иерархия Варда":
        model = AgglomerativeClustering(n_clusters=int(params["k"]), linkage="ward")
        labels = model.fit_predict(S)
        return labels, model
    if method == "DBSCAN":
        model = DBSCAN(
            eps=float(params["eps"]),
            min_samples=int(params["min_samples"]),
            metric="euclidean",
        )
        labels = model.fit_predict(S)
        return labels, model
    raise ValueError(method)


def _valid_mask(labels) -> np.ndarray:
    return np.asarray(labels) >= 0


def _silhouette(S, labels) -> float:
    valid = _valid_mask(labels)
    used = np.unique(np.asarray(labels)[valid])
    if valid.sum() < 3 or len(used) < 2 or len(used) >= valid.sum():
        return float("nan")
    return float(silhouette_score(S[valid], np.asarray(labels)[valid]))


def _internal_scores(S, labels) -> dict:
    """Метрики считаются только на非空очных точках и только при 2+ группах."""
    valid = _valid_mask(labels)
    out = {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
    used = np.unique(np.asarray(labels)[valid])
    if valid.sum() < 3 or len(used) < 2 or len(used) >= valid.sum():
        return out
    slice_S = S[valid]
    slice_labels = np.asarray(labels)[valid]
    out["silhouette"] = float(silhouette_score(slice_S, slice_labels))
    try:
        out["davies_bouldin"] = float(davies_bouldin_score(slice_S, slice_labels))
    except ValueError:
        pass
    return out


def _stability(method: str, params: dict, S, labels, seed: int = RANDOM_STATE) -> float:
    rng = np.random.default_rng(seed)
    n = len(S)
    values = []
    for _ in range(N_BOOT):
        idx = np.sort(rng.choice(n, size=int(0.8 * n), replace=False))
        labels_small, _ = run_method(method, params, S[idx], seed=seed)
        values.append(adjusted_rand_score(np.asarray(labels)[idx], labels_small))
    return float(np.mean(values))


def _cluster_profile(method: str, y, labels, reconstruction_error) -> pd.DataFrame:
    labels = np.asarray(labels).astype(int)
    fail = np.asarray(y).astype(int)
    rows = []
    for cluster in sorted(int(v) for v in np.unique(labels)):
        mask = labels == cluster
        rows.append({
            "method": method,
            "cluster": "шум" if cluster < 0 else str(cluster),
            "n": int(mask.sum()),
            "fail": int(fail[mask].sum()),
            "fail_share": float(fail[mask].mean()),
            "mean_reconstruction_error": (
                float(np.mean(np.asarray(reconstruction_error)[mask]))
                if reconstruction_error is not None
                else float("nan")
            ),
        })
    return pd.DataFrame(rows)


def _k_distances(S, min_samples: int) -> np.ndarray:
    """Расстояние до min_samples-й точки, включая саму точку."""
    nn = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(S)
    distances, _ = nn.kneighbors(S)
    return distances[:, -1]


def run_clustering(
    X,
    y,
    reconstruction_error=None,
    n_components: int = 8,
    sample_size: int = SAMPLE_SIZE,
    out_dir: Path | None = None,
    seed: int = RANDOM_STATE,
):
    """Подобрать и сравнить KMeans, агломерацию Варда и DBSCAN."""
    out_dir = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parents[1] / "results"
    Z, S, idx, _, _ = prepare_latent_scores(
        X, n_components=n_components, seed=seed, size=sample_size
    )
    y_sample = np.asarray(y)[idx] if not hasattr(y, "iloc") else y.iloc[idx].to_numpy()
    err_sample = (
        np.asarray(reconstruction_error)[idx] if reconstruction_error is not None else np.full(len(idx), np.nan)
    )

    candidates = []
    best = {}
    for k in K_VALUES:
        params = {"k": k}
        for method in ["KMeans", "Иерархия Варда"]:
            labels, _ = run_method(method, params, S, seed=seed)
            silhouette = _silhouette(S, labels)
            stability = _stability(method, params, S, labels, seed=seed)
            candidates.append({
                "method": method,
                "parameter": "k",
                "value": float(k),
                "silhouette": silhouette,
                "stability_ari": stability,
                "noise_share": 0.0,
            })
            score = silhouette if np.isfinite(silhouette) else -np.inf
            if method not in best or score > best[method]["score"]:
                best[method] = {"params": params, "score": score}

    min_samples = max(5, 2 * n_components)
    kdist = _k_distances(S, min_samples)
    eps_grid = np.unique(np.round(np.quantile(kdist, [0.50, 0.60, 0.70, 0.80, 0.90]), 4))
    eps_rows = []
    for eps in eps_grid:
        params = {"eps": float(eps), "min_samples": min_samples}
        labels, _ = run_method("DBSCAN", params, S, seed=seed)
        n_clusters = len([v for v in np.unique(labels) if v >= 0])
        noise_share = float(np.mean(labels < 0))
        silhouette = _silhouette(S, labels)
        eps_rows.append({"eps": float(eps), "silhouette": silhouette, "noise_share": noise_share})
        candidates.append({
            "method": "DBSCAN",
            "parameter": "eps",
            "value": float(eps),
            "silhouette": silhouette,
            "stability_ari": float("nan"),
            "noise_share": noise_share,
        })
        if n_clusters < 1 or noise_share >= 0.9:
            continue
        score = silhouette if np.isfinite(silhouette) else -noise_share
        if "DBSCAN" not in best or score > best["DBSCAN"]["score"]:
            best["DBSCAN"] = {"params": params, "score": score}

    pd.DataFrame(candidates).to_csv(out_dir / "cluster_selection.csv", index=False)
    pd.DataFrame({
        "point": np.arange(len(kdist)),
        "distance": np.sort(kdist),
    }).to_csv(out_dir / "dbscan_k_distance.csv", index=False)
    pd.DataFrame(eps_rows).to_csv(out_dir / "dbscan_eps_grid.csv", index=False)

    ward_link = linkage(S[:DENDROGRAM_SAMPLE], method="ward")
    pd.DataFrame(ward_link, columns=["cluster_1", "cluster_2", "distance", "sample_count"]).to_csv(
        out_dir / "ward_linkage.csv", index=False
    )

    rows = []
    profiles = []
    predictions = pd.DataFrame({
        "fail": y_sample.astype(int),
        "pc1": Z[:, 0],
        "pc2": Z[:, 1],
        "reconstruction_error": err_sample,
    })
    for method in METHODS:
        params = best[method]["params"]
        labels, _ = run_method(method, params, S, seed=seed)
        labels = np.asarray(labels).astype(int)
        stability = _stability(method, params, S, labels, seed=seed)
        scores = _internal_scores(S, labels)
        profile = _cluster_profile(method, y_sample, labels, err_sample)
        informative = profile[(profile["cluster"] != "шум") & (profile["n"] >= 20)]
        noise = profile[profile["cluster"] == "шум"]
        max_row = informative.loc[informative["fail_share"].idxmax()] if len(informative) else None
        rows.append({
            "method": method,
            "params": str(params),
            "n_clusters": int(len(np.unique(labels[labels >= 0]))),
            "cluster_sizes": ", ".join(str(int(v)) for v in profile[profile["cluster"] != "шум"]["n"]),
            "noise_share": float(np.mean(labels < 0)),
            "n_noise": int(np.sum(labels < 0)),
            "silhouette": scores["silhouette"],
            "davies_bouldin": scores["davies_bouldin"],
            "calinski_harabasz": scores["calinski_harabasz"],
            "ari_fail": (
                float(adjusted_rand_score(y_sample, labels))
                if len(np.unique(labels[labels >= 0])) >= 2 and len(np.unique(y_sample)) >= 2
                else float("nan")
            ),
            "max_fail_share": float(max_row["fail_share"]) if max_row is not None else float("nan"),
            "max_fail_cluster": str(max_row["cluster"]) if max_row is not None else "",
            "max_fail_cluster_n": int(max_row["n"]) if max_row is not None else 0,
            "noise_fail_share": float(noise["fail_share"].iloc[0]) if len(noise) else float("nan"),
            "stability_ari": stability,
        })
        profiles.append(profile)
        predictions[method] = labels

    metrics_df = pd.DataFrame(rows)
    profile_df = pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame()
    metrics_df.to_csv(out_dir / "clustering_metrics.csv", index=False)
    profile_df.to_csv(out_dir / "clustering_profiles.csv", index=False)
    predictions.to_csv(out_dir / "clustering_predictions.csv", index=False)

    context = {
        "n_objects": int(len(idx)),
        "sampling": "fixed random subset of training rows, RANDOM_STATE=42, sorted indices",
        "n_latent_components": int(n_components),
        "latent_scaling": "StandardScaler fitted on the same subsample",
        "min_samples_dbscan": int(min_samples),
        "min_samples_rule": "2 × число латентных координат, но не менее 5",
        "eps_grid": [float(v) for v in eps_grid],
        "eps_rule": "квантили 0,50—0,90 расстояния до k-го соседа, выбор по силуэту на нешумовых точках",
        "selection": {
            method: {"params": best[method]["params"], "score": float(best[method]["score"])}
            for method in best
        },
        "bootstrap_repeats": N_BOOT,
        "seed": seed,
    }
    (out_dir / "clustering_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics_df, profile_df, predictions, pd.DataFrame(candidates)
