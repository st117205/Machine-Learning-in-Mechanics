from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_class_balance(counts, path: Path):
    labels = ["Годные (-1)", "Брак (1)"]
    values = [counts.get(0, 0), counts.get(1, 0)]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bars = ax.bar(labels, values, color=["#4C78A8", "#E45756"])
    total = sum(values)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(values) * 0.01,
                f"{v} ({v / total:.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Число изделий")
    ax.set_title("Распределение классов SECOM")
    ax.set_ylim(0, max(values) * 1.18)
    save(fig, path)


def plot_missingness(missing_rates, path: Path):
    top = missing_rates.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index.astype(str), top.values * 100, color="#72B7B2")
    ax.set_xlabel("Доля пропусков, %")
    ax.set_title("25 признаков с наибольшей долей пропусков")
    save(fig, path)


def plot_explained_variance(df, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, g in df.groupby("method"):
        ax.plot(g["n_components"], g["explained_variance"], marker="o", ms=3, label=name)
    ax.set_xlabel("Число компонент")
    ax.set_ylabel("Накопленная доля объяснённой дисперсии")
    ax.set_title("Объяснённая дисперсия и размерность")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_pca_spectrum(df, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(df["component"], df["explained_variance_ratio"], color="#4C78A8", label="Доля компоненты")
    ax.set_xlabel("Номер компоненты")
    ax.set_ylabel("Доля объяснённой дисперсии")
    ax2 = ax.twinx()
    ax2.plot(df["component"], df["cumulative_ratio"], color="#E45756", marker="o", ms=3,
             label="Накопленная доля")
    ax2.set_ylabel("Накопленная доля")
    ax2.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax2.legend(loc="center right", fontsize=8)
    ax.set_title("Спектр PCA по стандартизованным признакам")
    save(fig, path)


def plot_reconstruction(df, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, g in df.groupby("method"):
        ax.plot(g["n_components"], g["recon_pass"], marker="o", ms=3, label=f"{name}, годные")
        ax.plot(g["n_components"], g["recon_fail"], marker="s", ms=3, linestyle="--",
                label=f"{name}, брак")
    ax.set_xlabel("Число компонент")
    ax.set_ylabel("Ошибка восстановления, стандартизованные единицы")
    ax.set_title("Ошибка PCA.inverse_transform на отложенных наблюдениях")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_common_reconstruction(df, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, g in df.groupby("method"):
        ax.plot(g["n_components"], g["recon_test"], marker="o", ms=3, label=name)
    ax.set_xlabel("Число компонент или факторов")
    ax.set_ylabel("Ошибка восстановления, стандартизованные единицы")
    ax.set_title("Одинаковый набор исходных признаков для PCA и факторного анализа")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_loadings(pca_df, fa_df, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5))
    pca_mat = pca_df[["PC1", "PC2"]].to_numpy()
    im0 = axes[0].imshow(pca_mat, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_yticks(np.arange(len(pca_df))[::5])
    axes[0].set_yticklabels(pca_df["feature"].astype(str)[::5], fontsize=6)
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["PC1", "PC2"])
    axes[0].set_xlabel("Главная компонента")
    axes[0].set_ylabel("Исходный признак")
    axes[0].set_title("Нагрузки PCA")
    fig.colorbar(im0, ax=axes[0], shrink=0.7)

    pivot = fa_df.pivot(index="feature", columns="factor", values="loading")
    im1 = axes[1].imshow(pivot.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_yticks(np.arange(len(pivot))[::5])
    axes[1].set_yticklabels(pivot.index.astype(str)[::5], fontsize=6)
    axes[1].set_xticks(range(pivot.shape[1]))
    axes[1].set_xticklabels(pivot.columns)
    axes[1].set_xlabel("Фактор")
    axes[1].set_ylabel("Исходный признак")
    axes[1].set_title("Нагрузки факторного анализа")
    fig.colorbar(im1, ax=axes[1], shrink=0.7)
    fig.suptitle("Нагрузки в стандартизованных единицах")
    save(fig, path)


def plot_pca_scatter(X2, y, path: Path):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    mask0 = y == 0
    mask1 = y == 1
    ax.scatter(X2[mask0, 0], X2[mask0, 1], s=10, alpha=0.35, label="Годные", color="#4C78A8")
    ax.scatter(X2[mask1, 0], X2[mask1, 1], s=18, alpha=0.7, label="Брак", color="#E45756")
    ax.set_xlabel("PC1, стандартизованные единицы")
    ax.set_ylabel("PC2, стандартизованные единицы")
    ax.set_title("Проекция на две главные компоненты")
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, path)


def plot_reconstruction_distribution(errors, y, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    e0 = errors[y == 0]
    e1 = errors[y == 1]
    bins = np.linspace(0, np.quantile(errors, 0.99), 40)
    ax.hist(e0, bins=bins, alpha=0.6, density=True, label="Годные", color="#4C78A8")
    ax.hist(e1, bins=bins, alpha=0.7, density=True, label="Брак", color="#E45756")
    ax.set_xlabel("Ошибка восстановления, стандартизованные единицы")
    ax.set_ylabel("Плотность")
    ax.set_title("Распределение ошибки восстановления по результату контроля")
    ax.legend()
    save(fig, path)


def plot_cv_comparison(df, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    d = df.sort_values("cv_pr_auc_mean", ascending=True)
    ax.barh(d["label"], d["cv_pr_auc_mean"], xerr=d["cv_pr_auc_std"], color="#59A14F")
    ax.set_xlabel("PR-AUC (CV, среднее ± std)")
    ax.set_title("Сравнение моделей по кросс-валидации")
    ax.grid(axis="x", alpha=0.3)
    save(fig, path)


def plot_tree_complexity(df, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, param, title in [(axes[0], "max_depth", "max_depth"), (axes[1], "min_samples_leaf", "min_samples_leaf")]:
        g = df[df["param"] == param].sort_values("value_num")
        ax.plot(g["value"], g["train_pr_auc"], marker="o", label="train")
        ax.plot(g["value"], g["val_pr_auc"], marker="o", label="CV")
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.set_ylabel("PR-AUC")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Сложность одного дерева")
    save(fig, path)


def plot_forest_estimators(df, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    d = df[df.get("is_tree") != True].sort_values("n_estimators") if "is_tree" in df.columns else df.sort_values("n_estimators")
    ax.errorbar(d["n_estimators"], d["mean_pr_auc"], yerr=d["std_pr_auc"], marker="o", capsize=3, label="Случайный лес")
    if "is_tree" in df.columns:
        t = df[df["is_tree"] == True]
        if len(t):
            ax.axhline(float(t["mean_pr_auc"].iloc[0]), color="#E45756", linestyle="--", label="Одно дерево")
            ax.axhspan(float(t["mean_pr_auc"].iloc[0] - t["std_pr_auc"].iloc[0]),
                       float(t["mean_pr_auc"].iloc[0] + t["std_pr_auc"].iloc[0]),
                       color="#E45756", alpha=0.1)
    ax.set_xlabel("Число деревьев")
    ax.set_ylabel("PR-AUC (CV)")
    ax.set_title("Случайный лес: число деревьев")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_boosting_iterations(df, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for lr, g in df.groupby("learning_rate"):
        g = g.sort_values("n_iter")
        ax.plot(g["n_iter"], g["val_pr_auc"], marker="o", label=f"val, lr={lr}")
        ax.plot(g["n_iter"], g["train_pr_auc"], marker="x", linestyle="--", alpha=0.5, label=f"train, lr={lr}")
    ax.set_xlabel("Число итераций")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Градиентный бустинг: итерации и learning_rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_search_heatmap(pivot, title, xlabel, ylabel, path: Path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns], rotation=30)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, path)


def plot_roc_curves(curves, path: Path):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC={c['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривые")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_pr_curves(curves, baseline, path: Path):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for name, c in curves.items():
        ax.plot(c["recall"], c["precision"], label=f"{name} (AP={c['pr_auc']:.3f})")
    ax.axhline(baseline, color="k", linestyle="--", alpha=0.4, label=f"Базовый уровень ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall кривые")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_confusion_matrix(cm, labels, path: Path, normalize=True):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    data = cm.astype(float)
    if normalize:
        row_sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums != 0)
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Факт")
    ax.set_title("Матрица ошибок (нормированная)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = data[i, j]
            txt = f"{cm[i, j]}\n({val:.2f})" if normalize else str(cm[i, j])
            ax.text(j, i, txt, ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, path)


def plot_threshold_curve(df, chosen_threshold, path: Path):
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.plot(df["threshold"], df["precision"], label="Precision")
    ax.plot(df["threshold"], df["recall"], label="Recall")
    ax.plot(df["threshold"], df["f1"], label="F1")
    ax.axvline(chosen_threshold, color="k", linestyle="--", alpha=0.5, label=f"Порог = {chosen_threshold:.3f}")
    ax.set_xlabel("Порог")
    ax.set_ylabel("Значение")
    ax.set_title("Precision / Recall / F1 от порога")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_permutation_importance(df, path: Path, top_n=20):
    d = df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(d["feature"], d["importance_mean"], xerr=d["importance_std"], color="#F58518")
    ax.set_xlabel("Снижение PR-AUC при перестановке")
    ax.set_title(f"Permutation importance (top {top_n})")
    ax.grid(axis="x", alpha=0.3)
    save(fig, path)


def plot_transfer_comparison(df, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w / 2, df["random_split_pr_auc"], width=w, label="Случайное разбиение")
    ax.bar(x + w / 2, df["time_split_pr_auc"], width=w, label="Разбиение по времени")
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=20, ha="right")
    ax.set_ylabel("PR-AUC на тесте")
    ax.set_title("Случайное и временное разбиение")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, path)


def plot_raw_signal(values, y, feature_name, path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(values))
    ax.plot(x, values.values, color="#4C78A8", linewidth=0.8, alpha=0.8, label="Сигнал")
    fail_idx = np.where(y.values == 1)[0]
    if len(fail_idx):
        ax.scatter(fail_idx, values.values[fail_idx], color="#E45756", s=18, zorder=3, label="Брак")
    ax.set_xlabel("Наблюдения в хронологическом порядке")
    ax.set_ylabel("Значение сигнала, условные единицы")
    ax.set_title(f"Сырой сигнал {feature_name} по времени")
    ax.legend()
    ax.grid(alpha=0.25)
    save(fig, path)


def plot_cluster_selection(candidates, path: Path):
    methods = ["KMeans", "Иерархия Варда", "DBSCAN"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, method in zip(axes, methods):
        data = candidates[candidates["method"] == method].sort_values("value")
        if data.empty:
            ax.set_visible(False)
            continue
        ax.plot(data["value"], data["silhouette"], marker="o", color="#4C78A8", label="Силуэт")
        ax.set_xlabel("Число кластеров" if method != "DBSCAN" else "Радиус ε")
        ax.set_ylabel("Силуэт на нешумовых точках")
        ax.set_title(method)
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        if method == "DBSCAN":
            ax2.plot(data["value"], data["noise_share"], marker="s", linestyle="--",
                     color="#E45756", label="Доля шума")
            ax2.set_ylabel("Доля шума", color="#E45756")
        else:
            ax2.plot(data["value"], data["stability_ari"], marker="s", linestyle="--",
                     color="#E45756", label="Устойчивость ARI")
            ax2.set_ylabel("Устойчивость ARI", color="#E45756")
        ax2.legend(loc="lower right", fontsize=7)
    fig.suptitle("Подбор числа групп и параметра плотности по обучающей подвыборке")
    save(fig, path)


def plot_ward_dendrogram(linkage_df, path: Path):
    from scipy.cluster.hierarchy import dendrogram
    fig, ax = plt.subplots(figsize=(8, 4.5))
    dendrogram(
        linkage_df[["cluster_1", "cluster_2", "distance", "sample_count"]].to_numpy(dtype=float),
        ax=ax, no_labels=True, color_threshold=np.quantile(linkage_df["distance"], 0.8),
    )
    ax.set_xlabel("Наблюдения подвыборки")
    ax.set_ylabel("Расстояние слияния, стандартизованные единицы")
    ax.set_title("Дерево слияний агломеративной кластеризации (linkage ward)")
    save(fig, path)


def plot_dbscan_k_distance(df, eps_grid, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(df["point"], df["distance"], color="#4C78A8", linewidth=1)
    for i, eps in enumerate(eps_grid):
        ax.axhline(float(eps), linestyle="--", linewidth=0.9, label=f"ε = {eps:.3f}")
    ax.set_xlabel("Точки по возрастанию расстояния")
    ax.set_ylabel("Расстояние до k-го соседа, стандартизованные единицы")
    ax.set_title("Обоснование параметра ε для DBSCAN")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, path)


def plot_cluster_plane(predictions, path: Path):
    methods = [c for c in predictions.columns if c not in {"fail", "pc1", "pc2", "reconstruction_error"}]
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.6), sharex=True, sharey=True)
    colors = ["#4C78A8", "#59A14F", "#F58518", "#B279A2", "#17BECF"]
    for ax, method in zip(axes, methods):
        labels = predictions[method].astype(str).to_numpy()
        values = sorted(set(labels), key=lambda v: (v in {"-1", "шум"}, v))
        for i, value in enumerate(values):
            mask = labels == value
            is_noise = value in {"-1", "шум"}
            ax.scatter(
                predictions.loc[mask, "pc1"], predictions.loc[mask, "pc2"],
                s=8 if not is_noise else 5, alpha=0.55,
                color="#999999" if is_noise else colors[i % len(colors)],
                marker="^" if is_noise else "o",
                label="Шум DBSCAN" if is_noise else f"Кластер {value}",
            )
        fail = predictions["fail"].to_numpy() == 1
        ax.scatter(
            predictions.loc[fail, "pc1"], predictions.loc[fail, "pc2"],
            s=28, facecolors="none", edgecolors="#E45756", linewidths=0.8, label="Брак",
        )
        ax.set_xlabel("PC1, стандартизованные единицы")
        ax.set_ylabel("PC2, стандартизованные единицы")
        ax.set_title(method)
        ax.legend(fontsize=6, loc="best")
        ax.grid(alpha=0.2)
    fig.suptitle("Одна подвыборка, одни и те же 8 компонент PCA; плоскость первых двух")
    save(fig, path)


def plot_cluster_fail_share(profiles, path: Path):
    data = profiles[profiles["cluster"] != "шум"].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(data))
    ax.bar(x, data["fail_share"] * 100, color="#72B7B2")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{m[:8]}\n{k}" for m, k in zip(data["method"], data["cluster"])],
        rotation=45, ha="right", fontsize=7,
    )
    ax.set_ylabel("Доля брака, %")
    ax.set_title("Доля брака внутри найденных групп")
    ax.axhline(data["fail_share"].mean() * 100, color="#E45756", linestyle="--", linewidth=1,
               label="Средняя по группам")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    save(fig, path)


def plot_cluster_reconstruction(profiles, path: Path):
    data = profiles.dropna(subset=["mean_reconstruction_error"]).copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(data))
    ax.bar(x, data["mean_reconstruction_error"], color="#9480B5")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{m[:8]}\n{k}" for m, k in zip(data["method"], data["cluster"])],
        rotation=45, ha="right", fontsize=7,
    )
    ax.set_ylabel("Ошибка восстановления, стандартизованные единицы")
    ax.set_title("Ошибка восстановления внутри групп")
    ax.grid(axis="y", alpha=0.3)
    save(fig, path)
