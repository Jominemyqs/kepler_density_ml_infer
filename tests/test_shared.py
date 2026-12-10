import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shared_segments import load, physical_curve, sample_physical, eccentricity, inject


class SharedSegmentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row, cls.data = load("KOI-97.01")

    def test_selected_ephemeris(self):
        r, d = self.row, self.data
        self.assertEqual(
            (r["KIC"], r["USE_CADENCE"], len(set(d["EPOCH"]))), (5780885, "SC", 98)
        )
        np.testing.assert_allclose(
            d["TIME"] - d["DT"],
            r["NEA_T0_BKJD"] + r["NEA_PERIOD"] * d["EPOCH"],
            atol=1e-9,
            rtol=0,
        )

    def test_geometry(self):
        r = self.row
        time = np.linspace(-0.17, 0.17, 401)
        with self.assertRaises(ValueError):
            physical_curve(r, time, [2.5, 1.5, 0.08], [0, 0], [0.3, 0.2], 5)
        with self.assertRaises(ValueError):
            physical_curve(r, time, [2.5, 0.4, 0.08], [1, 0], [0.3, 0.2], 5)
        quadratic = physical_curve(r, time, [2.5, 0.4, 0.08], [0, 0], [0.3, 0.2], 5)
        nonlinear = physical_curve(r, time, [2.5, 0.4, 0.08], [0, 0], [0.7, 0, -0.2], 5)
        np.testing.assert_allclose(nonlinear, quadratic, atol=2e-6, rtol=0)
        self.assertGreater(quadratic[0], quadratic[200])
        rng = np.random.default_rng(44)
        for name in ["KOI-97.01", "KOI-809.01", "KOI-124.01"]:
            row, _ = load(name)
            self.assertTrue(
                np.all(np.linalg.norm(eccentricity(row, rng, 1000), axis=1) < 1)
            )
            theta, hk, ld = sample_physical(row, rng)
            self.assertTrue(
                np.isfinite(physical_curve(row, time, theta, hk, ld, 5)).all()
            )

    def test_injection_masks(self):
        epoch = self.data["EPOCH"][0]
        data = {k: v[self.data["EPOCH"] == epoch] for k, v in self.data.items()}
        data["FLAG"][1] |= 4
        result = inject(
            self.row,
            data,
            [2.5, 0.45, 0.08],
            [0.0, 0.0],
            [0.35, 0.29],
            np.random.default_rng(133),
        )[0]
        self.assertTrue(result["KEPT"])
        self.assertEqual(result["FLAG"][1] & 4, 4)
        np.testing.assert_allclose(
            result["FLUX_DET_ERR"], result["FLUX_ERR"] / result["TREND"]
        )
        np.testing.assert_allclose(
            result["BASELINE"], data["TREND"] / np.interp(0, data["DT"], data["TREND"])
        )
