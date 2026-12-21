from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.base import clone
from sklearn.decomposition import FactorAnalysis, PCA, TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .clustering import CLUSTER_SAMPLE_SIZE, N_CLUSTER_PCA, run_clustering
from .data import RANDOM_STATE, load_raw, make_splits, split_summary
from .evaluate import (
    choose_threshold,
    fit_evaluation_scaler,
    roc_pr_curves,
    scores_from_estimator,
    standardized_reconstruction_mse,
    threshold_curve,
    threshold_metrics,
)
from .experiments import boosting_iteration_curve, forest_n_estimators_curve, permutation_importance_table, tree_complexity_curve
from .models import CV, DISPLAY, MODEL_ORDER, PRIMARY_METRIC, PRIMARY_NAME, make_model, make_search
from .plots import (
    plot_boosting_iterations,
    plot_class_balance,
    plot_cluster_fail_share,
    plot_cluster_plane,
    plot_cluster_reconstruction,
    plot_cluster_selection,
    plot_common_reconstruction,
    plot_confusion_matrix,
    plot_cv_comparison,
    plot_dbscan_k_distance,
    plot_explained_variance,
    plot_forest_estimators,
    plot_loadings,
    plot_missingness,
    plot_pca_scatter,
    plot_pca_spectrum,
    plot_permutation_importance,
    plot_pr_curves,
    plot_raw_signal,
    plot_reconstruction,
    plot_reconstruction_distribution,
    plot_roc_curves,
    plot_search_heatmap,
    plot_threshold_curve,
    plot_transfer_comparison,
    plot_tree_complexity,
    plot_ward_dendrogram,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_PCA = 30
PCA_MAX_ROWS = 10_000
FA_MAX_ROWS = 2_000
FA_N_FEATURES = 50
FA_FACTORS = [2, 3, 5]


def reset_results() -> None:
    """Удалить производные результаты перед новой сборкой."""
    RESULTS.mkdir(exist_ok=True)
    for path in RESULTS.iterdir():
        if path.is_file():
            path.unlink()


def subsample_indices(n: int, limit: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """Фиксированный способ отбора строк при превышении предела."""
    if n <= limit:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=int(limit), replace=False))


def drop_constant(train_df: pd.DataFrame, *others: pd.DataFrame):
    nunique = train_df.nunique(dropna=True)
    keep = nunique[nunique > 1].index
    return (train_df[keep],) + tuple(df[keep] for df in others), list(keep)


def select_low_missing(train_df: pd.DataFrame, k: int = FA_N_FEATURES):
    """Заранее заданное число исходных признаков с наименьшей долей пропусков."""
    miss = train_df.isna().mean().sort_values(kind="stable")
    return list(miss.index[: min(int(k), len(miss))])


def run_audit(x, y, ts, X_train, common_cols):
    """Содержательный аудит данных и два проверяемых вопроса о системе."""
    X_imp = SimpleImputer(strategy="median").fit_transform(X_train)
    q1, q3 = np.percentile(X_imp, [25, 75], axis=0)
    iqr = q3 - q1
    outlier = (X_imp < q1 - 1.5 * iqr) | (X_imp > q3 + 1.5 * iqr)
    miss = X_train.isna().mean()
    dup_ts = int(ts.duplicated(keep=False).sum())

    rows = [
        ("Источник", "SECOM, UCI Machine Learning Repository, 2008; данные технологического контроля"),
        ("Независимые объекты", f"{len(x)} изделий; каждая строка — отдельное изделие, повторных измерений одного изделия нет"),
        ("Метки времени", f"{ts.nunique()} различных меток; {dup_ts} строк имеют одинаковую метку с другой строкой и не разделяются между частями"),
        ("Физический смысл", "590 каналов датчиков технологического процесса; названия каналов в источнике не раскрыты"),
        ("Единицы измерения", "В источнике не описаны; сопоставление каналов проводится в стандартизованных единицах"),
        ("Целевая величина", "Результат контроля: годное изделие или брак; в признаки не входит"),
        ("Исключённые из признаков величины", "Метка брака, дата и время; идентификаторы объектов и известные режимы в наборе отсутствуют"),
        ("Постоянные столбцы", f"{int((x.nunique(dropna=True) <= 1).sum())} из {x.shape[1]} в исходных данных; удалены по обучающей части"),
        ("Пропуски", f"Средняя доля {miss.mean():.3f}, максимальная {miss.max():.3f}, каналов без пропусков {int((miss == 0).sum())}"),
        ("Возможные выбросы", f"Доля значений вне 1,5 межквартильного размаха {outlier.mean():.3f}; каналов с долей выше 5 % — {int((outlier.mean(axis=0) > 0.05).sum())}"),
        ("Отбор признаков для PCA и факторного анализа", f"{len(common_cols)} исходных каналов с наименьшей долей пропусков по обучающей части"),
        ("Вопрос 1", "Восстанавливаются ли отложенные бракованные изделия хуже годных по общим каналам измерений?"),
        ("Вопрос 2", "Существует ли устойчивая группа режимов, в которой доля брака выше средней по партии?"),
    ]
    df = pd.DataFrame(rows, columns=["показатель", "значение"])
    df.to_csv(RESULTS / "data_audit.csv", index=False)
    context = {
        "n_objects": int(len(x)),
        "n_raw_features": int(x.shape[1]),
        "n_constant": int((x.nunique(dropna=True) <= 1).sum()),
        "mean_missing": float(miss.mean()),
        "max_missing": float(miss.max()),
        "outlier_cell_share": float(outlier.mean()),
        "n_outlier_features": int((outlier.mean(axis=0) > 0.05).sum()),
        "n_duplicate_timestamp_rows": dup_ts,
        "n_common_features": len(common_cols),
    }
    (RESULTS / "audit_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df, context


def _reconstruction_errors_common_scale(pipe, latent, X, evaluation_scaler) -> np.ndarray:
    """Ошибка восстановления в одной шкале для всех методов сжатия."""
    X_imputed = pipe.named_steps["imputer"].transform(X)
    step = pipe.steps[-1][1]
    if hasattr(step, "inverse_transform"):
        reconstructed_compressed = step.inverse_transform(latent)
    else:
        # У FactorAnalysis нет inverse_transform: восстановление в стандартизованной шкале.
        reconstructed_compressed = np.asarray(latent) @ np.asarray(step.components_) + np.asarray(step.mean_)
    if "scaler" in pipe.named_steps:
        reconstructed = pipe.named_steps["scaler"].inverse_transform(reconstructed_compressed)
    else:
        reconstructed = reconstructed_compressed
    return standardized_reconstruction_mse(X_imputed, reconstructed, evaluation_scaler)


def run_pca_analysis(X_train, X_test, y_train, y_test, common_cols):
    """PCA: центрирование против стандартизации, спектр и ошибка на тесте."""
    ev_rows = []
    recon_rows = []
    evaluation_imputer = SimpleImputer(strategy="median").fit(X_train)
    evaluation_scaler = fit_evaluation_scaler(evaluation_imputer.transform(X_train))

    methods = {
        "PCA: центрирование": lambda n: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("pca", PCA(n_components=n, random_state=RANDOM_STATE)),
        ]),
        "PCA: стандартизация": lambda n: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n, random_state=RANDOM_STATE)),
        ]),
        "Усечённый SVD": lambda n: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svd", TruncatedSVD(n_components=n, random_state=RANDOM_STATE)),
        ]),
    }
    for name, make_pipe in methods.items():
        for n in [2, 5, 10, 15, 20, 30, 50, 80]:
            if n > X_train.shape[1]:
                continue
            pipe = make_pipe(n)
            Z_train = pipe.fit_transform(X_train)
            Z_test = pipe.transform(X_test)
            step = pipe.steps[-1][1]
            if hasattr(step, "explained_variance_ratio_"):
                explained = float(np.sum(step.explained_variance_ratio_))
            else:
                X_train_imputed = pipe.named_steps["imputer"].transform(X_train)
                total = float(np.var(X_train_imputed, axis=0).sum())
                explained = float(np.var(Z_train, axis=0).sum() / total) if total > 0 else np.nan

            err_train = _reconstruction_errors_common_scale(pipe, Z_train, X_train, evaluation_scaler)
            err_test = _reconstruction_errors_common_scale(pipe, Z_test, X_test, evaluation_scaler)
            ev_rows.append({"method": name, "n_components": n, "explained_variance": explained})
            recon_rows.append({
                "method": name,
                "n_components": n,
                "recon_train": float(np.mean(err_train)),
                "recon_test": float(np.mean(err_test)),
                "recon_pass": float(np.mean(err_test[y_test.values == 0])),
                "recon_fail": float(np.mean(err_test[y_test.values == 1])),
            })
    ev_df = pd.DataFrame(ev_rows)
    recon_df = pd.DataFrame(recon_rows)
    ev_df.to_csv(RESULTS / "explained_variance.csv", index=False)
    recon_df.to_csv(RESULTS / "reconstruction_error.csv", index=False)

    n_spec = min(50, X_train.shape[1])
    spec_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_spec, random_state=RANDOM_STATE)),
    ])
    spec_pipe.fit(X_train)
    pca = spec_pipe.named_steps["pca"]
    spectrum = pd.DataFrame({
        "component": np.arange(1, n_spec + 1),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_),
        "eigenvalue": pca.explained_variance_,
    })
    spectrum.to_csv(RESULTS / "pca_spectrum.csv", index=False)

    common_rows = []
    Xc_tr = X_train[common_cols]
    Xc_te = X_test[common_cols]
    common_imputer = SimpleImputer(strategy="median").fit(Xc_tr)
    common_scaler = fit_evaluation_scaler(common_imputer.transform(Xc_tr))
    for name, with_scaler in [("PCA: центрирование, общие признаки", False), ("PCA: стандартизация, общие признаки", True)]:
        for n in [2, 3, 5, 10, 20, 30]:
            steps = [("imputer", SimpleImputer(strategy="median"))]
            if with_scaler:
                steps.append(("scaler", StandardScaler()))
            steps.append(("pca", PCA(n_components=n, random_state=RANDOM_STATE)))
            pipe = Pipeline(steps)
            Z_tr = pipe.fit_transform(Xc_tr)
            Z_te = pipe.transform(Xc_te)
            err = _reconstruction_errors_common_scale(pipe, Z_te, Xc_te, common_scaler)
            common_rows.append({
                "method": name,
                "n_components": n,
                "n_features": len(common_cols),
                "recon_test": float(np.mean(err)),
                "recon_pass": float(np.mean(err[y_test.values == 0])),
                "recon_fail": float(np.mean(err[y_test.values == 1])),
                "score_test": np.nan,
            })

    fa_df, fa_load_df, fa_noise_df, pca_load_df = run_factor_analysis(
        Xc_tr, Xc_te, y_test, common_cols, common_scaler
    )
    for _, row in fa_df.iterrows():
        common_rows.append({
            "method": "Факторный анализ, общие признаки",
            "n_components": int(row["n_factors"]),
            "n_features": int(row["n_features"]),
            "recon_test": float(row["recon_test"]),
            "recon_pass": float(row["recon_pass"]),
            "recon_fail": float(row["recon_fail"]),
            "score_test": float(row["score_test"]),
        })
    common_df = pd.DataFrame(common_rows)
    common_df.to_csv(RESULTS / "pca_fa_reconstruction.csv", index=False)
    return {
        "ev": ev_df,
        "recon": recon_df,
        "spectrum": spectrum,
        "common": common_df,
        "fa": fa_df,
        "fa_loadings": fa_load_df,
        "fa_noise": fa_noise_df,
        "pca_loadings": pca_load_df,
    }


def run_factor_analysis(Xc_train, Xc_test, y_test, cols, evaluation_scaler, out_dir=None):
    """Факторный анализ на тех же исходных признаках, что и PCA."""
    out_dir = Path(out_dir) if out_dir is not None else RESULTS
    idx = subsample_indices(len(Xc_train), FA_MAX_ROWS, RANDOM_STATE)
    Xtr = Xc_train.iloc[idx]
    Xte = Xc_test
    rows = []
    load_frames = []
    noise_frames = []
    for n in FA_FACTORS:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("fa", FactorAnalysis(n_components=n, random_state=RANDOM_STATE, max_iter=1000)),
        ])
        pipe.fit(Xtr)
        Z_te = pipe.transform(Xte)
        err = _reconstruction_errors_common_scale(pipe, Z_te, Xte, evaluation_scaler)
        imputer = pipe.named_steps["imputer"]
        scaler = pipe.named_steps["scaler"]
        fa = pipe.named_steps["fa"]
        Xtr_scaled = scaler.transform(imputer.transform(Xtr))
        Xte_scaled = scaler.transform(imputer.transform(Xte))
        noise = np.asarray(fa.noise_variance_, dtype=float)
        loadings = np.asarray(fa.components_, dtype=float).T

        rows.append({
            "n_factors": n,
            "n_features": len(cols),
            "n_train_rows": len(Xtr),
            "score_train": float(fa.score(Xtr_scaled)),
            "score_test": float(fa.score(Xte_scaled)),
            "noise_variance_mean": float(np.mean(noise)),
            "noise_variance_min": float(np.min(noise)),
            "noise_variance_max": float(np.max(noise)),
            "recon_test": float(np.mean(err)),
            "recon_pass": float(np.mean(err[y_test.values == 0])),
            "recon_fail": float(np.mean(err[y_test.values == 1])),
        })
        tmp = pd.DataFrame(loadings, columns=[f"F{i + 1}" for i in range(n)])
        tmp.insert(0, "feature", cols)
        tmp.insert(0, "n_factors", n)
        load_frames.append(tmp.melt(id_vars=["n_factors", "feature"], var_name="factor", value_name="loading"))
        noise_frames.append(pd.DataFrame({
            "n_factors": n,
            "feature": cols,
            "noise_variance": noise,
        }))
    fa_df = pd.DataFrame(rows)
    fa_load_df = pd.concat(load_frames, ignore_index=True)
    fa_noise_df = pd.concat(noise_frames, ignore_index=True)
    fa_df.to_csv(out_dir / "factor_analysis.csv", index=False)
    fa_load_df.to_csv(out_dir / "factor_loadings.csv", index=False)
    fa_noise_df.to_csv(out_dir / "factor_noise_variance.csv", index=False)

    load_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
    ])
    load_pipe.fit(Xtr)
    pca_load = np.asarray(load_pipe.named_steps["pca"].components_, dtype=float).T
    pca_load_df = pd.DataFrame(pca_load, columns=["PC1", "PC2"])
    pca_load_df.insert(0, "feature", cols)
    pca_load_df.to_csv(out_dir / "pca_component_loadings.csv", index=False)
    return fa_df, fa_load_df, fa_noise_df, pca_load_df


def fit_final_pca(X_train, X_test, evaluation_scaler=None):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=N_PCA, random_state=RANDOM_STATE)),
    ])
    Z_train = pipe.fit_transform(X_train)
    Z_test = pipe.transform(X_test)
    if evaluation_scaler is None:
        evaluation_imputer = SimpleImputer(strategy="median").fit(X_train)
        evaluation_scaler = fit_evaluation_scaler(evaluation_imputer.transform(X_train))
    err_train = _reconstruction_errors_common_scale(pipe, Z_train, X_train, evaluation_scaler)
    err_test = _reconstruction_errors_common_scale(pipe, Z_test, X_test, evaluation_scaler)
    return pipe, Z_train, Z_test, err_train, err_test


def run_isolation_forest(X_train, X_test, y_test):
    p = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    Xtr = p.fit_transform(X_train)
    Xte = p.transform(X_test)
    iso = IsolationForest(n_estimators=300, contamination=0.066, random_state=RANDOM_STATE)
    iso.fit(Xtr)
    scores = -iso.decision_function(Xte)
    pred = (iso.predict(Xte) == -1).astype(int)
    out = {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "pr_auc": float(average_precision_score(y_test, scores)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }
    pd.DataFrame([out]).to_csv(RESULTS / "isolation_forest.csv", index=False)
    return out, scores


def evaluate_all_models(X_train, y_train, X_test, y_test, pca_components=N_PCA, suffix=""):
    rows = []
    oof_scores = {}
    test_scores = {}
    fitted = {}
    cv = CV

    for name in MODEL_ORDER:
        print(f"  model: {name}")
        if name == "dummy":
            model = make_model(name, pca_components=pca_components)
            oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            model.fit(X_train, y_train)
            test_s = scores_from_estimator(model, X_test)
            best_params = {"strategy": "most_frequent"}
            cv_mean = average_precision_score(y_train, oof)
            cv_std = 0.0
        else:
            search = make_search(name, pca_components=pca_components)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            cv_mean = float(search.best_score_)
            cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
            oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            test_s = scores_from_estimator(model, X_test)
            cv_res = pd.DataFrame(search.cv_results_).drop(
                columns=[c for c in (
                    "mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time"
                ) if c in search.cv_results_]
            )
            cv_res.to_csv(RESULTS / f"search_{name}{suffix}.csv", index=False)

        thr = choose_threshold(y_train, oof, strategy="f1")
        m_test = threshold_metrics(y_test, test_s, thr)
        rows.append({
            "model": name,
            "label": DISPLAY[name],
            "cv_pr_auc_mean": cv_mean,
            "cv_pr_auc_std": cv_std,
            "test_pr_auc": m_test["pr_auc"],
            "test_roc_auc": m_test["roc_auc"],
            "test_accuracy": m_test["accuracy"],
            "test_balanced_accuracy": m_test["balanced_accuracy"],
            "test_precision": m_test["precision"],
            "test_recall": m_test["recall"],
            "test_f1": m_test["f1"],
            "threshold": thr,
            "tn": m_test["tn"], "fp": m_test["fp"], "fn": m_test["fn"], "tp": m_test["tp"],
            "best_params": json.dumps(best_params, ensure_ascii=False),
        })
        oof_scores[name] = oof
        test_scores[name] = test_s
        fitted[name] = model

    df = pd.DataFrame(rows)
    numeric = df.select_dtypes(include=[np.number]).columns
    df[numeric] = df[numeric].round(10)
    return df, oof_scores, test_scores, fitted


def main():
    reset_results()
    x, y, ts = load_raw()

    counts = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
    plot_class_balance(counts, RESULTS / "class_balance.png")

    splits = make_splits(x, y, ts)
    X_train, X_test = splits["x_train"].copy(), splits["x_test"].copy()
    y_train, y_test = splits["y_train"].copy(), splits["y_test"].copy()

    (X_train, X_test), keep_cols = drop_constant(X_train, X_test)
    X_time_train = splits["x_time_train"][keep_cols].copy()
    X_time_test = splits["x_time_test"][keep_cols].copy()
    y_time_train = splits["y_time_train"].copy()
    y_time_test = splits["y_time_test"].copy()

    pca_idx = subsample_indices(len(X_train), PCA_MAX_ROWS, RANDOM_STATE)
    Xtr_pca = X_train.iloc[pca_idx].reset_index(drop=True)
    ytr_pca = y_train.iloc[pca_idx].reset_index(drop=True)
    common_cols = select_low_missing(Xtr_pca, FA_N_FEATURES)

    print("Audit...")
    audit_df, audit_ctx = run_audit(x, y, ts, Xtr_pca, common_cols)

    miss = X_train.isna().mean().sort_values(ascending=False)
    miss.to_csv(RESULTS / "missingness.csv")
    plot_missingness(miss, RESULTS / "missingness.png")

    summary_rows = []
    for name, yt, ye in [("random", y_train, y_test), ("time", y_time_train, y_time_test)]:
        summary_rows.extend(split_summary(yt, ye, name))
    pd.DataFrame(summary_rows).to_csv(RESULTS / "split_summary.csv", index=False)
    pd.DataFrame([{
        "n_total": len(y), "n_features_raw": x.shape[1], "n_features_after_const": X_train.shape[1],
        "n_fail": int(y.sum()), "fail_share": float(y.mean()),
        "train_rows": len(y_train), "test_rows": len(y_test),
        "time_train_rows": len(y_time_train), "time_test_rows": len(y_time_test),
        "time_test_fail_share": float(y_time_test.mean()),
    }]).to_csv(RESULTS / "dataset_summary.csv", index=False)

    print("PCA and factor analysis...")
    pca_fa = run_pca_analysis(Xtr_pca, X_test, ytr_pca, y_test, common_cols)
    plot_explained_variance(pca_fa["ev"], RESULTS / "explained_variance.png")
    plot_pca_spectrum(pca_fa["spectrum"], RESULTS / "pca_spectrum.png")
    plot_reconstruction(pca_fa["recon"], RESULTS / "reconstruction_error.png")
    plot_common_reconstruction(pca_fa["common"], RESULTS / "pca_fa_reconstruction.png")
    plot_loadings(
        pca_fa["pca_loadings"], pca_fa["fa_loadings"][pca_fa["fa_loadings"]["n_factors"] == 3],
        RESULTS / "factor_loadings.png",
    )

    pca_pipe, Ztr, Zte, err_tr, err_te = fit_final_pca(Xtr_pca, X_test)
    pca2 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
    ])
    pca2.fit(Xtr_pca)
    Z2te = pca2.transform(X_test)
    plot_pca_scatter(Z2te, y_test.values, RESULTS / "pca_scatter.png")
    plot_reconstruction_distribution(err_te, y_test.values, RESULTS / "reconstruction_distribution.png")

    p_recon = float(mannwhitneyu(
        err_te[y_test.values == 0], err_te[y_test.values == 1], alternative="two-sided"
    ).pvalue)

    print("Clustering...")
    cluster_metrics, cluster_profiles, cluster_predictions, cluster_candidates = run_clustering(
        Xtr_pca,
        ytr_pca,
        reconstruction_error=err_tr,
        n_components=N_CLUSTER_PCA,
        sample_size=CLUSTER_SAMPLE_SIZE,
        out_dir=RESULTS,
    )
    cluster_ctx = json.loads((RESULTS / "clustering_context.json").read_text(encoding="utf-8"))
    plot_cluster_selection(cluster_candidates, RESULTS / "cluster_selection.png")
    plot_ward_dendrogram(pd.read_csv(RESULTS / "ward_linkage.csv"), RESULTS / "ward_dendrogram.png")
    plot_dbscan_k_distance(
        pd.read_csv(RESULTS / "dbscan_k_distance.csv"), cluster_ctx["eps_grid"],
        RESULTS / "dbscan_k_distance.png",
    )
    plot_cluster_plane(cluster_predictions, RESULTS / "cluster_plane.png")
    plot_cluster_fail_share(cluster_profiles, RESULTS / "cluster_fail_share.png")
    plot_cluster_reconstruction(cluster_profiles, RESULTS / "cluster_reconstruction.png")

    usable = cluster_profiles[(cluster_profiles["cluster"] != "шум") & (cluster_profiles["n"] >= 20)]
    worst = usable.loc[usable["fail_share"].idxmax()]
    worst_fail = int(worst["fail"])
    worst_n = int(worst["n"])
    rest_fail = int(cluster_predictions["fail"].sum() - worst_fail)
    rest_n = int(len(cluster_predictions) - worst_n)
    p_cluster = float(fisher_exact([[worst_fail, worst_n - worst_fail], [rest_fail, rest_n - rest_fail]])[1])

    print("IsolationForest...")
    iso_out, iso_scores = run_isolation_forest(X_train, X_test, y_test)

    print("Tree complexity...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tree_df = tree_complexity_curve(X_train, y_train, cv)
    tree_df.to_csv(RESULTS / "tree_complexity.csv", index=False)
    plot_tree_complexity(tree_df, RESULTS / "tree_complexity.png")

    print("Forest estimators...")
    forest_df = forest_n_estimators_curve(X_train, y_train, cv)
    forest_df.to_csv(RESULTS / "forest_estimators.csv", index=False)
    plot_forest_estimators(forest_df, RESULTS / "forest_estimators.png")

    print("Boosting iterations...")
    boost_df = boosting_iteration_curve(X_train, y_train)
    boost_df.to_csv(RESULTS / "boosting_iterations.csv", index=False)
    plot_boosting_iterations(boost_df, RESULTS / "boosting_iterations.png")

    print("Model comparison (PCA factors)...")
    cmp_df, oof_scores, test_scores, fitted = evaluate_all_models(X_train, y_train, X_test, y_test, pca_components=N_PCA)
    cmp_df.to_csv(RESULTS / "model_comparison.csv", index=False)
    plot_cv_comparison(cmp_df[cmp_df["model"] != "dummy"], RESULTS / "cv_comparison.png")

    try:
        tree_search = pd.read_csv(RESULTS / "search_tree.csv")
        pivot = tree_search.pivot_table(index="param_model__max_depth", columns="param_model__min_samples_leaf", values="mean_test_score")
        pivot.to_csv(RESULTS / "search_tree_pivot.csv")
        plot_search_heatmap(pivot, "Дерево: PR-AUC (CV)", "min_samples_leaf", "max_depth", RESULTS / "search_tree_heatmap.png")
    except Exception:
        pass

    try:
        hgb = pd.read_csv(RESULTS / "search_hgb.csv")
        pivot = hgb.pivot_table(index="param_model__learning_rate", columns="param_model__max_iter", values="mean_test_score")
        plot_search_heatmap(pivot, "Бустинг: PR-AUC (CV)", "max_iter", "learning_rate", RESULTS / "search_hgb_heatmap.png")
    except Exception:
        pass

    best_name = cmp_df[cmp_df["model"] != "dummy"].sort_values("cv_pr_auc_mean", ascending=False).iloc[0]["model"]
    best = fitted[best_name]
    best_thr = float(cmp_df[cmp_df["model"] == best_name].iloc[0]["threshold"])

    curves = {}
    for name in ["logistic", "knn", "svm", "tree", "forest", "hgb"]:
        curves[DISPLAY[name]] = roc_pr_curves(y_test, test_scores[name])
    plot_roc_curves(curves, RESULTS / "roc_curves.png")
    plot_pr_curves(curves, float(y_test.mean()), RESULTS / "pr_curves.png")

    y_scores_best = test_scores[best_name]
    pred = (y_scores_best >= best_thr).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    pd.DataFrame(cm, index=["pass", "fail"], columns=["pred_pass", "pred_fail"]).to_csv(RESULTS / "confusion_matrix.csv")
    plot_confusion_matrix(cm, ["Годные", "Брак"], RESULTS / "confusion_matrix.png", normalize=True)

    thr_df = threshold_curve(y_test, y_scores_best)
    thr_df.to_csv(RESULTS / "threshold_curve.csv", index=False)
    plot_threshold_curve(thr_df, best_thr, RESULTS / "threshold_curve.png")

    print("Permutation importance...")
    perm = permutation_importance_table(best, X_test, y_test, n_repeats=5)
    perm.to_csv(RESULTS / "permutation_importance.csv", index=False)
    plot_permutation_importance(perm, RESULTS / "permutation_importance.png", top_n=20)

    print("Time split comparison...")
    time_rows = []
    for name in ["logistic", "forest", "hgb"]:
        m_random = cmp_df[cmp_df["model"] == name].iloc[0]
        search = make_search(name, pca_components=N_PCA)
        search.fit(X_time_train, y_time_train)
        model = search.best_estimator_
        oof = cross_val_predict(model, X_time_train, y_time_train, cv=CV, method="predict_proba", n_jobs=1)[:, 1]
        thr = choose_threshold(y_time_train, oof, "f1")
        test_s = scores_from_estimator(model, X_time_test)
        mt = threshold_metrics(y_time_test, test_s, thr)
        time_rows.append({
            "model": name,
            "label": DISPLAY[name],
            "random_split_pr_auc": float(m_random["test_pr_auc"]),
            "time_split_pr_auc": mt["pr_auc"],
            "random_split_f1": float(m_random["test_f1"]),
            "time_split_f1": mt["f1"],
            "random_split_recall": float(m_random["test_recall"]),
            "time_split_recall": mt["recall"],
        })
    time_df = pd.DataFrame(time_rows)
    time_df.to_csv(RESULTS / "time_split_comparison.csv", index=False)
    plot_transfer_comparison(time_df, RESULTS / "time_split_comparison.png")

    summary = {
        "best_model": best_name,
        "best_label": DISPLAY[best_name],
        "best_threshold": best_thr,
        "n_pca_components": N_PCA,
        "n_pca_rows": int(len(Xtr_pca)),
        "n_features_after_const": int(X_train.shape[1]),
        "n_constant_dropped": int(x.shape[1] - X_train.shape[1]),
        "fa_features": len(common_cols),
        "fa_rows": int(pca_fa["fa"].iloc[0]["n_train_rows"]),
        "fa_factors": FA_FACTORS,
        "isolation_forest": iso_out,
        "n_cluster_components": N_CLUSTER_PCA,
        "n_cluster_objects": int(len(cluster_predictions)),
        "cluster_methods": cluster_metrics["method"].tolist(),
        "best_cluster_by_silhouette": str(cluster_metrics.loc[cluster_metrics["silhouette"].idxmax(), "method"]),
        "p_value_reconstruction": p_recon,
        "p_value_cluster_fail_share": p_cluster,
        "n_audit_questions": 2,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    order = np.argsort(ts.values.astype("datetime64[ns]"))
    cand = x.isna().mean()
    cand = cand[(cand > 0.01) & (cand < 0.05)].index.tolist()
    feat = cand[0] if cand else x.columns[0]
    plot_raw_signal(
        x.loc[order, feat].reset_index(drop=True), y.loc[order].reset_index(drop=True), feat,
        RESULTS / "secom_raw_signal.png",
    )

    from .report import build as build_report
    build_report()

    print("Done. Best:", best_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
