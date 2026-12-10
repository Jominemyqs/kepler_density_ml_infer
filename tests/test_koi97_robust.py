import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_prior_audit import design
from koi97_robust import extract
from koi97_window import safe_design, injection
from koi97_robust_dispersion import sd_kernel
from koi97_models import Transit


class RobustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.guard = safe_design()

    def test_guard_exposure_and_continuum(self):
        s = self.s
        self.assertLess(self.guard, s.row["T_OOT"])
        t = np.r_[
            np.linspace(-0.445, -self.guard, 35), np.linspace(self.guard, 0.445, 35)
        ]
        m = Transit(s.row, t)
        m.density_bounds = s.raw.transit.density_bounds
        for i in range(30):
            v = s.prior(np.random.default_rng(i))
            np.testing.assert_allclose(
                m.evaluate(s.raw.names, v), 1, atol=1e-13, rtol=0
            )
        for block in s.raw.blocks:
            self.assertGreater((abs(s.raw.t[block]) > self.guard).sum(), 20)
        self.assertTrue(
            (s.t >= s.raw.knots[0]).all() and (s.t <= s.raw.knots[-1]).all()
        )

    def test_raw_pair_and_revised_summary(self):
        s = self.s
        rng = np.random.default_rng(472)
        v = s.prior(rng)
        raw = injection(s, v, self.guard, rng)
        np.testing.assert_array_equal(raw[~s.mask], s.raw.y[~s.mask])
        obs = design(
            "P1",
            half_window=self.guard,
            continuum_edge=self.guard,
            observation_flux=raw,
        )
        np.testing.assert_allclose(
            s.compress(raw[s.mask] / s.baseline), obs.real, atol=1e-14
        )
        self.assertTrue(np.isfinite(obs.loglike(v, obs.real)))

    def test_conditional_variance_kernel(self):
        s = self.s
        rng = np.random.default_rng(1982)
        v = s.prior(rng)
        y = s.simulate_pair(v, rng)[1]
        grid = np.array([-7.7, -5.2, -3.3, -2.1])
        ll = sd_kernel(s, y, v, grid)
        direct = []
        for u in grid:
            x = v.copy()
            x[-1] = u
            direct.append(s.loglike(x, y))
        np.testing.assert_allclose(ll - ll[0], direct - direct[0], atol=2e-6)

    def test_feature_observation_only_and_dominance(self):
        s = design("P2")
        y = s.real.copy()
        a, b, e, scores = extract(s, y)
        aa, bb, ee, more = extract(s, y.copy())
        np.testing.assert_array_equal(scores, more)
        np.testing.assert_array_equal(ee, e)
        np.testing.assert_array_equal(a[0], s.embed(y)[0])
        np.testing.assert_array_equal(b[0], bb[0])
        self.assertAlmostEqual(
            np.sum(((s.fast_curve(b[0]) - y[: s.nb]) / s.err) ** 2),
            scores[:, 2].min(),
            places=6,
        )
        self.assertEqual(e.shape, (8,))
