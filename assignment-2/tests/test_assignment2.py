"""Checks for the Assignment 2 pipeline.

Run from assignment-2:  py -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_data, split_summary  # noqa: E402
from src.evaluate import (  # noqa: E402
    COST_FN,
    COST_FP,
    best_cost_threshold,
    metrics_at_threshold,
    predict_scores,
    threshold_curve,
)
from src.models import (  # noqa: E402
    MODEL_ORDER,
    PRIMARY_METRIC,
    make_model,
)


class DataChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = load_data()

    def test_original_split_is_kept(self):
        self.assertEqual(self.x_train.shape, (60_000, 170))
        self.assertEqual(self.x_test.shape, (16_000, 170))
        self.assertEqual(int(self.y_train.sum()), 1_000)
        self.assertEqual(int(self.y_test.sum()), 375)

    def test_missing_values_are_not_dropped(self):
        self.assertGreater(int(self.x_train.isna().sum().sum()), 0)
        self.assertGreater(int(self.x_test.isna().sum().sum()), 0)
        self.assertEqual(len(self.y_train), 60_000)

    def test_summary_reports_both_splits(self):
        summary = split_summary(self.x_train, self.x_test, self.y_train, self.y_test)
        self.assertEqual(list(summary["split"]), ["train", "test"])
        self.assertAlmostEqual(float(summary.loc[0, "positive_share"]), 1 / 60, places=5)


class PipelineChecks(unittest.TestCase):
    def test_imputer_is_inside_every_pipeline(self):
        for name in MODEL_ORDER:
            pipeline = make_model(name)
            self.assertEqual(pipeline.steps[0][0], "imputer", name)
            self.assertIn("model", pipeline.named_steps, name)
        self.assertNotIn("scaler", make_model("tree").named_steps)
        self.assertNotIn("scaler", make_model("forest").named_steps)
        for name in ["logistic", "knn", "svm"]:
            self.assertIn("scaler", make_model(name).named_steps, name)

    def test_primary_metric_is_not_accuracy(self):
        self.assertEqual(PRIMARY_METRIC, "average_precision")

    def test_pipeline_scores_a_small_slice(self):
        x_train, _, y_train, _ = load_data()
        model = make_model("logistic", max_iter=500)
        x_small = x_train.head(2_000)
        y_small = y_train.head(2_000)
        model.fit(x_small, y_small)
        scores = predict_scores(model, x_small)
        self.assertEqual(scores.shape, (2_000,))
        self.assertTrue(np.all(scores >= 0) and np.all(scores <= 1))


class ThresholdChecks(unittest.TestCase):
    def test_cost_uses_given_weights(self):
        self.assertEqual((COST_FP, COST_FN), (10, 500))

    def test_cheapest_threshold_avoids_missed_failures(self):
        y_true = np.array([0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
        threshold, row, curve = best_cost_threshold(y_true, scores)
        self.assertLessEqual(float(row["cost"]), float(curve["cost"].min()) + 1e-9)
        metrics = metrics_at_threshold(y_true, scores, threshold)
        self.assertEqual(metrics["cost"], 10 * metrics["fp"] + 500 * metrics["fn"])
        self.assertEqual(metrics["tp"] + metrics["fn"], 2)

    def test_curve_covers_all_negative_rule(self):
        y_true = np.array([0, 0, 1])
        scores = np.array([0.1, 0.4, 0.8])
        curve = threshold_curve(y_true, scores)
        self.assertEqual(curve["fn"].max(), 1)
        self.assertTrue((curve["cost"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
