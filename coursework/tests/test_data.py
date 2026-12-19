import unittest

import numpy as np

from src.data import generate_analytic, kirsch_kt, lehnitskii_kt, load_literature_fem


class TestData(unittest.TestCase):
    def test_isotropic_limit(self):
        kt = lehnitskii_kt(1.0, 2.0 * (1.0 + 0.3), 0.3)
        self.assertAlmostEqual(float(kt), 3.0, places=12)
        np.testing.assert_allclose(kirsch_kt(np.array([0.1, 0.3])), [3.0, 3.0])

    def test_generated_dataset(self):
        frame = generate_analytic(n_orthotropic=50)
        self.assertEqual(len(frame), 54)
        self.assertEqual((frame["regime"] == "ортотропия").sum(), 50)
        self.assertEqual((frame["regime"] == "изотропия").sum(), 4)
        self.assertTrue(np.all(frame["Kt"] > 0))
        self.assertTrue(np.all(frame["nu_xy"] ** 2 < frame["Ex_Ey"]))

    def test_literature_benchmark_shape(self):
        frame = load_literature_fem()
        self.assertEqual(len(frame), 48)
        self.assertAlmostEqual(float(frame["Kt_fem"].min()), 2.49, places=2)
        self.assertAlmostEqual(float(frame["Kt_fem"].max()), 2.68, places=2)


if __name__ == "__main__":
    unittest.main()
