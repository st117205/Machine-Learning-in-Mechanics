import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.clustering import METHODS, _internal_scores, prepare_latent_scores, run_method
from src.data import load_raw, make_splits
from src.evaluate import (
    choose_threshold,
    fit_evaluation_scaler,
    standardized_reconstruction_mse,
    threshold_metrics,
)
from src.main import (
    FA_FACTORS,
    FA_N_FEATURES,
    drop_constant,
    run_factor_analysis,
    select_low_missing,
    subsample_indices,
)
from src.models import make_model


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.ts = load_raw()

    def test_shapes(self):
        self.assertEqual(self.X.shape, (1567, 590))
        self.assertEqual(len(self.y), 1567)
        self.assertEqual(len(self.ts), 1567)

    def test_target_values(self):
        self.assertEqual(set(self.y.unique()), {0, 1})
        self.assertEqual(int(self.y.sum()), 104)

    def test_time_parsed(self):
        self.assertGreaterEqual(int(self.ts.notna().sum()), 1500)
        self.assertEqual(str(self.ts.min())[:10], "2008-07-19")

    def test_random_split_is_stratified(self):
        s = make_splits(self.X, self.y, self.ts)
        self.assertAlmostEqual(float(s["y_train"].mean()), float(self.y.mean()), delta=0.01)
        self.assertAlmostEqual(float(s["y_test"].mean()), float(self.y.mean()), delta=0.01)
        self.assertEqual(len(s["x_train"]) + len(s["x_test"]), 1567)

    def test_time_split_does_not_mix_equal_timestamps(self):
        s = make_splits(self.X, self.y, self.ts)
        self.assertLessEqual(s["ts_time_train"].max(), s["ts_time_test"].min())
        train_times = set(s["ts_time_train"].tolist())
        test_times = set(s["ts_time_test"].tolist())
        self.assertFalse(train_times & test_times)
        self.assertEqual(len(s["x_time_train"]) + len(s["x_time_test"]), 1567)


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, ts = load_raw()
        s = make_splits(X, y, ts)
        cls.X_train = s["x_train"]
        cls.X_test = s["x_test"]

    def test_constant_columns_removed_on_train_only(self):
        (Xtr, Xte), keep = drop_constant(self.X_train, self.X_test)
        nunique = self.X_train[keep].nunique(dropna=True)
        self.assertTrue((nunique > 1).all())
        self.assertLess(Xtr.shape[1], self.X_train.shape[1])
        self.assertEqual(Xtr.shape[1], Xte.shape[1])

    def test_low_missing_selection_size(self):
        (Xtr, _), _ = drop_constant(self.X_train, self.X_test)
        cols = select_low_missing(Xtr)
        self.assertEqual(len(cols), FA_N_FEATURES)
        miss = Xtr.isna().mean().sort_values(kind="stable")
        self.assertEqual(set(cols), set(miss.index[:FA_N_FEATURES]))

    def test_subsample_is_fixed_and_limited(self):
        first = subsample_indices(5000, 2000, 42)
        second = subsample_indices(5000, 2000, 42)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 2000)
        np.testing.assert_array_equal(subsample_indices(100, 2000, 42), np.arange(100))


class ReconstructionScaleTests(unittest.TestCase):
    def test_identical_reconstruction_has_zero_error(self):
        X = np.array([[1.0, 1000.0], [2.0, 2000.0], [3.0, 3000.0]])
        scaler = fit_evaluation_scaler(X)
        error = standardized_reconstruction_mse(X, X, scaler)
        np.testing.assert_allclose(error, 0.0, atol=1e-12)

    def test_error_does_not_depend_on_column_scale(self):
        base = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [4.0, 8.0, 12.0]])
        errors = []
        for multipliers in [np.array([1.0, 1.0, 1.0]), np.array([1.0, 100.0, 1000.0])]:
            X = base * multipliers
            scaler = fit_evaluation_scaler(X)
            reconstructed = X + np.tile(scaler.scale_, (len(X), 1))
            errors.append(float(np.mean(standardized_reconstruction_mse(X, reconstructed, scaler))))
        self.assertAlmostEqual(errors[0], 1.0, places=10)
        self.assertAlmostEqual(errors[1], 1.0, places=10)


class FactorAnalysisTests(unittest.TestCase):
    def test_factor_analysis_returns_loadings_noise_and_score(self):
        rng = np.random.default_rng(7)
        n, p = 80, 12
        latent = rng.normal(size=(n, 3))
        X = pd.DataFrame(latent @ rng.normal(size=(3, p)) + 0.2 * rng.normal(size=(n, p)))
        X.iloc[::9, 0] = np.nan
        cols = list(X.columns)
        y = pd.Series((rng.random(n) > 0.9).astype(int))
        imputer = SimpleImputer(strategy="median").fit(X)
        scaler = fit_evaluation_scaler(imputer.transform(X))

        with tempfile.TemporaryDirectory() as tmp:
            fa, loadings, noise, pca_load = run_factor_analysis(
                X, X, y, cols, scaler, out_dir=Path(tmp)
            )
            self.assertEqual(fa["n_factors"].tolist(), FA_FACTORS)
            self.assertEqual(set(fa.columns) & {"score_train", "score_test", "noise_variance_mean"},
                             {"score_train", "score_test", "noise_variance_mean"})
            self.assertTrue(np.isfinite(fa["score_test"]).all())
            self.assertTrue(np.isfinite(fa["noise_variance_mean"]).all())
            self.assertEqual(len(loadings), p * sum(FA_FACTORS))
            self.assertEqual(len(noise), p * len(FA_FACTORS))
            self.assertEqual(pca_load.shape, (p, 3))
            self.assertTrue((Path(tmp) / "factor_loadings.csv").exists())


class ClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, ts = load_raw()
        s = make_splits(X, y, ts)
        (Xtr, _), _ = drop_constant(s["x_train"], s["x_test"])
        cls.X_train = Xtr.iloc[:350]
        _, cls.S, cls.idx, _, _ = prepare_latent_scores(
            cls.X_train, n_components=3, seed=42, size=350
        )

    def test_only_three_required_methods(self):
        self.assertEqual(METHODS, ["KMeans", "Иерархия Варда", "DBSCAN"])

    def test_latent_shapes_and_fixed_subsample(self):
        self.assertEqual(self.S.shape, (350, 3))
        np.testing.assert_array_equal(self.idx, np.arange(350))
        self.assertTrue(np.isfinite(self.S).all())
        np.testing.assert_allclose(self.S.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(self.S.std(axis=0), 1.0, atol=1e-10)

    def test_all_methods_label_the_same_subsample(self):
        cases = [
            ("KMeans", {"k": 3}),
            ("Иерархия Варда", {"k": 3}),
            ("DBSCAN", {"eps": 3.0, "min_samples": 6}),
        ]
        for method, params in cases:
            with self.subTest(method=method):
                labels, _ = run_method(method, params, self.S, seed=42)
                self.assertEqual(len(labels), 350)
                self.assertTrue(np.isfinite(labels).all())

    def test_metrics_undefined_for_one_cluster_or_all_noise(self):
        S = np.vstack([np.zeros((40, 2)), np.ones((40, 2)) * 5])
        one = _internal_scores(S, np.zeros(80, dtype=int))
        self.assertTrue(np.isnan(one["silhouette"]))
        self.assertTrue(np.isnan(one["davies_bouldin"]))
        noise = _internal_scores(S, np.full(80, -1, dtype=int))
        self.assertTrue(np.isnan(noise["silhouette"]))
        two = _internal_scores(S, np.repeat([0, 1], 40))
        self.assertTrue(np.isfinite(two["silhouette"]))
        self.assertTrue(np.isfinite(two["davies_bouldin"]))


class ModelTests(unittest.TestCase):
    def test_pipeline_fits_with_missing_values(self):
        X, y, ts = load_raw()
        s = make_splits(X, y, ts)
        (Xtr, Xte), _ = drop_constant(s["x_train"], s["x_test"])
        model = make_model("logistic", pca_components=10)
        model.fit(Xtr.iloc[:200], s["y_train"].iloc[:200])
        scores = model.predict_proba(Xte.iloc[:20])[:, 1]
        self.assertEqual(len(scores), 20)
        self.assertTrue(np.isfinite(scores).all())

    def test_threshold_selection_returns_valid_threshold(self):
        y = np.array([0, 0, 0, 1, 0, 1])
        scores = np.array([0.1, 0.2, 0.1, 0.9, 0.3, 0.8])
        t = choose_threshold(y, scores, strategy="f1")
        m = threshold_metrics(y, scores, t)
        self.assertGreaterEqual(m["f1"], 0.0)
        self.assertTrue(0.0 <= t <= 1.0)


if __name__ == "__main__":
    unittest.main()
