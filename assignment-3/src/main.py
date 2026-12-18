from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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

from .data import RANDOM_STATE, load_raw, make_splits, split_summary
from .evaluate import choose_threshold, roc_pr_curves, scores_from_estimator, threshold_curve, threshold_metrics
from .experiments import boosting_iteration_curve, forest_n_estimators_curve, permutation_importance_table, tree_complexity_curve
from .models import CV, DISPLAY, MODEL_ORDER, PRIMARY_METRIC, PRIMARY_NAME, make_model, make_search
from .plots import (
    plot_boosting_iterations,
    plot_class_balance,
    plot_confusion_matrix,
    plot_cv_comparison,
    plot_explained_variance,
    plot_forest_estimators,
    plot_missingness,
    plot_pca_scatter,
    plot_permutation_importance,
    plot_pr_curves,
    plot_reconstruction,
    plot_reconstruction_distribution,
    plot_roc_curves,
    plot_search_heatmap,
    plot_threshold_curve,
    plot_transfer_comparison,
    plot_tree_complexity,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_PCA = 30  # latent factors used in classifier pipelines


def drop_constant(train_df: pd.DataFrame, *others: pd.DataFrame):
    nunique = train_df.nunique(dropna=True)
    keep = nunique[nunique > 1].index
    return (train_df[keep],) + tuple(df[keep] for df in others), list(keep)


def select_low_missing(train_df: pd.DataFrame, min_k=40, max_k=60):
    miss = train_df.isna().mean().sort_values()
    # take up to 60 with smallest missing; but keep at least 40
    k = min(max_k, len(miss))
    selected = miss.index[:k]
    # if there are ties around boundary it's fine; deterministic
    return list(selected)


def reconstruction_errors(X_orig, X_recon):
    return np.mean((X_orig - X_recon) ** 2, axis=1)


def run_pca_analysis(X_train, X_test, y_train, y_test):
    rows = []
    recon_rows = []
    # standardized PCA on all good features
    for method_name, make_pipe in {
        "PCA (со стандартизацией)": lambda n: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n, random_state=RANDOM_STATE)),
        ]),
        "PCA (без стандартизации)": lambda n: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("pca", PCA(n_components=n, random_state=RANDOM_STATE)),
        ]),
        "TruncatedSVD": lambda n: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svd", TruncatedSVD(n_components=n, random_state=RANDOM_STATE)),
        ]),
    }.items():
        for n in [2, 5, 10, 15, 20, 30, 50, 80]:
            p = make_pipe(n)
            Ztr = p.fit_transform(X_train)
            Zte = p.transform(X_test)
            step = p.steps[-1][1]
            if hasattr(step, "explained_variance_ratio_"):
                ev = float(np.sum(step.explained_variance_ratio_))
            else:
                Xtr_imp = p[:-1].transform(X_train)
                total = float(np.var(Xtr_imp, axis=0).sum())
                ev = float(np.var(Ztr, axis=0).sum() / total) if total > 0 else np.nan
            # reconstruct in preprocessed (imputed+scaled) space
            Xtr_imp = p.named_steps["imputer"].transform(X_train)
            Xte_imp = p.named_steps["imputer"].transform(X_test)
            if "scaler" in p.named_steps:
                Xtr_proc = p.named_steps["scaler"].transform(Xtr_imp)
                Xte_proc = p.named_steps["scaler"].transform(Xte_imp)
                Xtr_rec = p.named_steps["scaler"].inverse_transform(step.inverse_transform(Ztr))
                Xte_rec = p.named_steps["scaler"].inverse_transform(step.inverse_transform(Zte))
            else:
                Xtr_proc = Xtr_imp
                Xte_proc = Xte_imp
                Xtr_rec = step.inverse_transform(Ztr)
                Xte_rec = step.inverse_transform(Zte)
            err_tr = reconstruction_errors(Xtr_proc, Xtr_rec)
            err_te = reconstruction_errors(Xte_proc, Xte_rec)
            rows.append({"method": method_name, "n_components": n, "explained_variance": ev})
            recon_rows.append({
                "method": method_name,
                "n_components": n,
                "recon_train": float(np.mean(err_tr)),
                "recon_test": float(np.mean(err_te)),
                "recon_pass": float(np.mean(err_te[y_test.values == 0])),
                "recon_fail": float(np.mean(err_te[y_test.values == 1])),
            })
    ev_df = pd.DataFrame(rows)
    recon_df = pd.DataFrame(recon_rows)
    ev_df.to_csv(RESULTS / "explained_variance.csv", index=False)
    recon_df.to_csv(RESULTS / "reconstruction_error.csv", index=False)
    return ev_df, recon_df


def fit_final_pca(X_train, X_test, y_train):
    p = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=N_PCA, random_state=RANDOM_STATE)),
    ])
    Ztr = p.fit_transform(X_train)
    Zte = p.transform(X_test)
    Xte_imp = p.named_steps["imputer"].transform(X_test)
    Xte_proc = p.named_steps["scaler"].transform(Xte_imp)
    Xte_rec = p.named_steps["scaler"].inverse_transform(p.named_steps["pca"].inverse_transform(Zte))
    err_te = reconstruction_errors(Xte_proc, Xte_rec)
    return p, Ztr, Zte, err_te


def run_factor_analysis(X_train, X_test, y_train, y_test):
    # 40-60 columns with least missing, selected on training only
    cols = select_low_missing(X_train, 40, 60)
    Xtr = X_train[cols]
    Xte = X_test[cols]
    rows = []
    for n in [3, 5, 8, 10, 15]:
        p = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("fa", FactorAnalysis(n_components=n, random_state=RANDOM_STATE, max_iter=1000)),
        ])
        p.fit(Xtr)
        Zte = p.transform(Xte)
        # FA has no inverse_transform; compute reconstruction via components
        fa = p.named_steps["fa"]
        Xte_imp = p[:-1].transform(Xte)
        Xte_rec = Zte @ fa.components_ + fa.mean_
        err = reconstruction_errors(Xte_imp, Xte_rec)
        rows.append({
            "n_components": n,
            "n_features": len(cols),
            "recon_test": float(np.mean(err)),
            "recon_pass": float(np.mean(err[y_test.values == 0])),
            "recon_fail": float(np.mean(err[y_test.values == 1])),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "factor_analysis.csv", index=False)
    return df, cols


def run_isolation_forest(X_train, X_test, y_test):
    p = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    Xtr = p.fit_transform(X_train)
    Xte = p.transform(X_test)
    iso = IsolationForest(n_estimators=300, contamination=0.066, random_state=RANDOM_STATE)
    iso.fit(Xtr)
    # higher = more anomalous for convenience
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
            # CV OOF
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
            # OOF for threshold selection using best estimator
            oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            test_s = scores_from_estimator(model, X_test)
            # save search results
            pd.DataFrame(search.cv_results_).to_csv(RESULTS / f"search_{name}{suffix}.csv", index=False)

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
    return df, oof_scores, test_scores, fitted


def main():
    x, y, ts = load_raw()

    # class balance
    counts = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
    plot_class_balance(counts, RESULTS / "class_balance.png")

    splits = make_splits(x, y, ts)
    X_train, X_test = splits["x_train"].copy(), splits["x_test"].copy()
    y_train, y_test = splits["y_train"].copy(), splits["y_test"].copy()

    # drop constant columns based on TRAIN only
    (X_train, X_test), keep_cols = drop_constant(X_train, X_test)
    # also apply to time split
    X_time_train = splits["x_time_train"][keep_cols].copy()
    X_time_test = splits["x_time_test"][keep_cols].copy()
    y_time_train = splits["y_time_train"].copy()
    y_time_test = splits["y_time_test"].copy()

    # missingness plot (train only)
    miss = X_train.isna().mean().sort_values(ascending=False)
    miss.to_csv(RESULTS / "missingness.csv")
    plot_missingness(miss, RESULTS / "missingness.png")

    # summary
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

    print("PCA analysis...")
    ev_df, recon_df = run_pca_analysis(X_train, X_test, y_train, y_test)
    plot_explained_variance(ev_df, RESULTS / "explained_variance.png")
    plot_reconstruction(recon_df, RESULTS / "reconstruction_error.png")

    # Final PCA for plots
    pca_pipe, Ztr, Zte, err_te = fit_final_pca(X_train, X_test, y_train)
    # 2D scatter
    pca2 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
    ])
    Z2 = pca2.fit_transform(X_train)
    Z2te = pca2.transform(X_test)
    plot_pca_scatter(Z2te, y_test.values, RESULTS / "pca_scatter.png")
    plot_reconstruction_distribution(err_te, y_test.values, RESULTS / "reconstruction_distribution.png")

    print("Factor analysis...")
    fa_df, fa_cols = run_factor_analysis(X_train, X_test, y_train, y_test)

    print("IsolationForest...")
    iso_out, iso_scores = run_isolation_forest(X_train, X_test, y_test)

    # tree/ensemble experiments on training only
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

    # model comparison on PCA latent factors
    print("Model comparison (PCA factors)...")
    cmp_df, oof_scores, test_scores, fitted = evaluate_all_models(X_train, y_train, X_test, y_test, pca_components=N_PCA)
    cmp_df.to_csv(RESULTS / "model_comparison.csv", index=False)
    plot_cv_comparison(cmp_df[cmp_df["model"] != "dummy"], RESULTS / "cv_comparison.png")

    # search heatmap for tree
    try:
        tree_search = pd.read_csv(RESULTS / "search_tree.csv")
        pivot = tree_search.pivot_table(index="param_model__max_depth", columns="param_model__min_samples_leaf", values="mean_test_score")
        pivot.to_csv(RESULTS / "search_tree_pivot.csv")
        plot_search_heatmap(pivot, "Дерево: PR-AUC (CV)", "min_samples_leaf", "max_depth", RESULTS / "search_tree_heatmap.png")
    except Exception:
        pass

    # HGB search plot
    try:
        hgb = pd.read_csv(RESULTS / "search_hgb.csv")
        pivot = hgb.pivot_table(index="param_model__learning_rate", columns="param_model__max_iter", values="mean_test_score")
        plot_search_heatmap(pivot, "Бустинг: PR-AUC (CV)", "max_iter", "learning_rate", RESULTS / "search_hgb_heatmap.png")
    except Exception:
        pass

    # final model = best by CV PR-AUC excluding dummy
    best_name = cmp_df[cmp_df["model"] != "dummy"].sort_values("cv_pr_auc_mean", ascending=False).iloc[0]["model"]
    best = fitted[best_name]
    best_thr = float(cmp_df[cmp_df["model"] == best_name].iloc[0]["threshold"])

    # ROC/PR curves for main models
    curves = {}
    for name in ["logistic", "knn", "svm", "tree", "forest", "hgb"]:
        curves[DISPLAY[name]] = roc_pr_curves(y_test, test_scores[name])
    plot_roc_curves(curves, RESULTS / "roc_curves.png")
    plot_pr_curves(curves, float(y_test.mean()), RESULTS / "pr_curves.png")

    # final confusion + threshold
    y_scores_best = test_scores[best_name]
    pred = (y_scores_best >= best_thr).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    pd.DataFrame(cm, index=["pass", "fail"], columns=["pred_pass", "pred_fail"]).to_csv(RESULTS / "confusion_matrix.csv")
    plot_confusion_matrix(cm, ["Годные", "Брак"], RESULTS / "confusion_matrix.png", normalize=True)

    thr_df = threshold_curve(y_test, y_scores_best)
    thr_df.to_csv(RESULTS / "threshold_curve.csv", index=False)
    plot_threshold_curve(thr_df, best_thr, RESULTS / "threshold_curve.png")

    # permutation importance on final model (on PCA-space input -> use pipeline; importances are for PCA components not raw)
    # For interpretability, compute on a pipeline without PCA? but final uses PCA.
    # We'll compute permutation importance on the fitted pipeline using original feature names.
    print("Permutation importance...")
    perm = permutation_importance_table(best, X_test, y_test, n_repeats=5)
    perm.to_csv(RESULTS / "permutation_importance.csv", index=False)
    plot_permutation_importance(perm, RESULTS / "permutation_importance.png", top_n=20)

    # time split comparison for top models
    print("Time split comparison...")
    time_rows = []
    for name in ["logistic", "forest", "hgb"]:
        # random split metrics already in cmp
        m_random = cmp_df[cmp_df["model"] == name].iloc[0]
        # fit on time train, evaluate on time test
        model = make_model(name, pca_components=N_PCA)
        if name != "dummy":
            search = make_search(name, pca_components=N_PCA)
            search.fit(X_time_train, y_time_train)
            model = search.best_estimator_
            oof = cross_val_predict(model, X_time_train, y_time_train, cv=CV, method="predict_proba", n_jobs=1)[:, 1]
            thr = choose_threshold(y_time_train, oof, "f1")
        else:
            oof = cross_val_predict(model, X_time_train, y_time_train, cv=CV, method="predict_proba", n_jobs=1)[:, 1]
            model.fit(X_time_train, y_time_train)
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

    # save summary
    summary = {
        "best_model": best_name,
        "best_label": DISPLAY[best_name],
        "best_threshold": best_thr,
        "n_pca_components": N_PCA,
        "n_features_after_const": int(X_train.shape[1]),
        "n_constant_dropped": int(x.shape[1] - X_train.shape[1]),
        "fa_features": len(fa_cols),
        "isolation_forest": iso_out,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Raw feature plot (SECOM variant-specific): example signal over time-ordered samples
    order = np.argsort(ts.values.astype("datetime64[ns]"))
    # pick a feature with moderate missingness and visible spread
    miss = x.isna().mean()
    cand = miss[(miss > 0.01) & (miss < 0.05)].index.tolist()
    feat = cand[0] if cand else x.columns[0]
    from .plots import plot_raw_signal
    plot_raw_signal(x.loc[order, feat].reset_index(drop=True), y.loc[order].reset_index(drop=True), feat,
                    RESULTS / "secom_raw_signal.png")

    # Build report
    from .report import build as build_report
    build_report()

    print("Done. Best:", best_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
