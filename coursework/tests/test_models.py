import unittest

import numpy as np

from src.models import (
    ANALYTIC_ONLY,
    LINEAR_CORRECTION,
    SVR_CORRECTION,
    fit_residual_models,
    metrics,
)


class TestModels(unittest.TestCase):
    def test_metrics_perfect_prediction(self):
        values = metrics([1.0, 2.0], [1.0, 2.0])
        self.assertAlmostEqual(values["rmse"], 0.0)
        self.assertAlmostEqual(values["mae"], 0.0)
        self.assertAlmostEqual(values["mape"], 0.0)
        self.assertAlmostEqual(values["r2"], 1.0)

    def test_residual_svr_beats_analytic_and_linear_on_nonlinear_correction(self):
        rng = np.random.default_rng(11)
        n = 140
        X = np.column_stack([
            rng.uniform(0.1, 0.5, n),
            rng.uniform(1.0, 5.0, n),
            rng.uniform(-0.6, 1.2, n),
            rng.uniform(0.05, 0.4, n),
        ])
        base = 3.0 + 1.2 * X[:, 0]
        nonlinear = 0.9 * (X[:, 1] - 3.0) ** 2 / 5.0 + 0.15 * X[:, 2] ** 2
        y = base + nonlinear + rng.normal(0.0, 0.01, n)

        result = fit_residual_models(X, y, base, test_size=0.25, seed=3)
        analytic_mae = result["model_metrics"][ANALYTIC_ONLY]["mae"]
        linear_mae = result["model_metrics"][LINEAR_CORRECTION]["mae"]
        svr_mae = result["model_metrics"][SVR_CORRECTION]["mae"]

        self.assertLess(svr_mae, analytic_mae)
        self.assertLess(svr_mae, linear_mae)
        self.assertEqual(result["test_frame"].shape[0], result["n_test"])
        self.assertEqual(result["test_frame"].shape[1], 10)
        self.assertGreaterEqual(result["improvement"]["svr_better_fraction"], 0.6)


if __name__ == "__main__":
    unittest.main()
