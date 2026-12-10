import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_density_metrics import conditioned, tail
from koi97_density_scan import OLD, WIDE, Projection
from koi97_expanded import orbit
from koi97_workstream_delayed import FastTarget


class DensityScanTests(unittest.TestCase):
    def test_umbrella_reweighting_known_gaussian(self):
        from koi97_density_bridge import TILTS, PIVOT, estimate
        from scipy.stats import norm

        mean, sd = 2.24, 0.04
        rng = np.random.default_rng(4571)
        draws = [rng.normal(mean + t * sd**2, sd, (4, 3000)) for t in TILTS]
        low, upper_bound, logz, overlap = estimate(draws)
        self.assertLess(abs(low / norm.cdf((OLD[0] - mean) / sd) - 1), 0.12)
        np.testing.assert_allclose(
            logz, TILTS * (mean - PIVOT) + 0.5 * (TILTS * sd) ** 2, atol=0.06
        )
        self.assertGreater(min(overlap), 0.15)
        self.assertGreater(upper_bound, norm.sf((OLD[1] - mean) / sd))

    @classmethod
    def setUpClass(cls):
        cls.s = Projection("R1")

    def test_nested_support_and_guide(self):
        s = self.s
        rng = np.random.default_rng(724)
        v = s.prior(rng)
        y = s.real
        transit = s.raw.transit
        score = s.loglike(v, y)
        try:
            transit.density_bounds = WIDE
            self.assertEqual(score, s.loglike(v, y))
            for lr in (2.02, 3.48):
                x = v.copy()
                x[0] += lr - orbit(s.row, x)[0]
                self.assertTrue(np.isfinite(s.loglike(x, y)))
                guide = FastTarget(s, y, x)
                self.assertEqual(guide.transit.density_bounds, WIDE)
                self.assertTrue(np.isfinite(guide.loglike(x)))
                transit.density_bounds = OLD
                with self.assertRaises(ValueError):
                    s.loglike(x, y)
                transit.density_bounds = WIDE
        finally:
            transit.density_bounds = OLD

    def test_trace_and_tail_counts(self):
        rng = np.random.default_rng(710)
        x = rng.normal(size=(4, 1600, 1))
        m = x[:, :, 0] < 0
        cropped = conditioned(x, m)
        self.assertTrue((cropped < 0).all())
        self.assertEqual(cropped.shape[1], m.sum(axis=1).min())
        p, lo, hi, _, hits = tail(m, 6000)
        self.assertEqual(hits, m.sum())
        self.assertLess(lo, p)
        self.assertGreater(hi, p)
        _, _, lim, _, _ = tail(np.zeros_like(m), 1200)
        self.assertAlmostEqual((1 - lim) ** 1200, 0.05)
