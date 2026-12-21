import unittest

import numpy as np

from src import fem
from src.data import (
    FEATURES,
    generate_fem_dataset,
    kirsch_kt,
    lehnitskii_kt,
    material_grid,
)


class TestData(unittest.TestCase):
    def test_isotropic_limit(self):
        kt = lehnitskii_kt(1.0, 2.0 * (1.0 + 0.3), 0.3)
        self.assertAlmostEqual(float(kt), 3.0, places=12)
        np.testing.assert_allclose(kirsch_kt(np.array([0.1, 0.3])), [3.0, 3.0])

    def test_material_grid(self):
        frame = material_grid(n_lhs=8, seed=7)
        self.assertEqual(len(frame), 12)
        self.assertEqual((frame["regime"] == "ортотропия").sum(), 8)
        self.assertEqual((frame["regime"] == "изотропия").sum(), 4)
        self.assertTrue(np.all(frame["nu_xy"] ** 2 < frame["Ex_Ey"]))

    def test_small_fem_dataset(self):
        frame = generate_fem_dataset(
            n_lhs=2,
            seed=7,
            ratios=np.array([0.25, 0.45]),
            nr=12,
            na_per_quadrant=12,
        )
        self.assertEqual(len(frame), 12)
        self.assertTrue(all(feature in frame.columns for feature in FEATURES))
        self.assertTrue(np.all(frame["kt_fem"] > 0.0))
        self.assertTrue(np.all(frame["sigma_max_mpa"] > frame["sigma_gross_mpa"]))
        np.testing.assert_allclose(
            frame["residual"].to_numpy(),
            frame["kt_fem"].to_numpy() - frame["kt_infinite"].to_numpy(),
            atol=1e-12,
        )
        self.assertEqual(frame["n_nodes"].nunique(), 1)

    def test_finite_width_correction_is_not_identically_zero(self):
        result = fem.solve_plate(
            ratio=0.45, ex_ey=1.0, ex_gxy=2.6, nu_xy=0.3,
            nr=32, na_per_quadrant=40,
        )
        self.assertGreater(result["kt_fem"], 3.0)
        self.assertGreater(result["n_elements"], 0)


if __name__ == "__main__":
    unittest.main()
