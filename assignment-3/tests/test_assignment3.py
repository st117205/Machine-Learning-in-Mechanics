import unittest

import numpy as np
import pandas as pd

from src.data import load_raw, make_splits
from src.evaluate import choose_threshold, threshold_metrics
from src.main import drop_constant, select_low_missing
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
        self.assertEqual(str(self.ts.min())[:10], '2008-07-19')

    def test_random_split_is_stratified(self):
        s = make_splits(self.X, self.y, self.ts)
        self.assertAlmostEqual(float(s['y_train'].mean()), float(self.y.mean()), delta=0.01)
        self.assertAlmostEqual(float(s['y_test'].mean()), float(self.y.mean()), delta=0.01)
        self.assertEqual(len(s['x_train']) + len(s['x_test']), 1567)

    def test_time_split_is_chronological(self):
        s = make_splits(self.X, self.y, self.ts)
        self.assertLessEqual(s['ts_time_train'].max(), s['ts_time_test'].min())
        self.assertTrue(s['ts_time_train'].notna().all())


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, ts = load_raw()
        s = make_splits(X, y, ts)
        cls.X_train = s['x_train']
        cls.X_test = s['x_test']
        cls.y_train = s['y_train']

    def test_constant_columns_removed_on_train_only(self):
        (Xtr, Xte), keep = drop_constant(self.X_train, self.X_test)
        nunique = self.X_train[keep].nunique(dropna=True)
        self.assertTrue((nunique > 1).all())
        self.assertLess(Xtr.shape[1], self.X_train.shape[1])

    def test_low_missing_selection_size(self):
        (Xtr, _), _ = drop_constant(self.X_train, self.X_test)
        cols = select_low_missing(Xtr, 40, 60)
        self.assertGreaterEqual(len(cols), 40)
        self.assertLessEqual(len(cols), 60)
        # selected columns should be among lowest missing in train
        miss = Xtr.isna().mean()
        max_selected = miss[cols].max()
        # no unselected column should have strictly lower missingness than worst selected beyond boundary
        self.assertTrue(max_selected <= miss.sort_values().iloc[len(cols)-1] + 1e-12)


class ModelTests(unittest.TestCase):
    def test_pipeline_fits_with_missing_values(self):
        X, y, ts = load_raw()
        s = make_splits(X, y, ts)
        (Xtr, Xte), _ = drop_constant(s['x_train'], s['x_test'])
        model = make_model('logistic', pca_components=10)
        model.fit(Xtr.iloc[:200], s['y_train'].iloc[:200])
        scores = model.predict_proba(Xte.iloc[:20])[:, 1]
        self.assertEqual(len(scores), 20)
        self.assertTrue(np.isfinite(scores).all())

    def test_threshold_selection_returns_valid_threshold(self):
        y = np.array([0, 0, 0, 1, 0, 1])
        scores = np.array([0.1, 0.2, 0.1, 0.9, 0.3, 0.8])
        t = choose_threshold(y, scores, strategy='f1')
        m = threshold_metrics(y, scores, t)
        self.assertGreaterEqual(m['f1'], 0.0)
        self.assertTrue(0.0 <= t <= 1.0)


if __name__ == '__main__':
    unittest.main()
