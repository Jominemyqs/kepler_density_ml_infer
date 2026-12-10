import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_event_noise import gaussian_window
from koi97_events import Events
from koi97_models import (
    Fold,
    Individual,
    admissible,
    inverse_sing,
    physical,
    profile,
    sing,
)


class ModelDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = Events()

    def test_baseline_matches_archived_fold(self):
        from koi97_events import FOLD
        from shared_segments import Simulator

        v = [2.4, 0.515, 0.0814]
        np.testing.assert_allclose(
            Fold(self.obs, "A0").predict(v),
            Simulator(FOLD).curve(v),
            atol=2e-10,
            rtol=0,
        )

    def test_alpha_inverse_and_uniform_volume(self):
        a = np.array([0.35, 0.5, 0.62])
        self.assertTrue(admissible(sing(*a)))
        np.testing.assert_allclose(inverse_sing(sing(*a)), a, atol=1e-12)
        jac = []
        for at in (a, np.array([0.23, 0.8, 0.54])):
            h = np.eye(3) * 1e-5
            jac.append(
                np.linalg.det([(sing(*(at + d)) - sing(*(at - d))) / 2e-5 for d in h])
            )
        self.assertAlmostEqual(jac[0] / jac[1], 1, places=6)

    def test_eclipse_measure_and_density(self):
        m = Fold(self.obs, "combined")
        v = m.start.copy()
        v[-2:] = [1, -1]
        rho, h, k, _ = physical(self.obs.row, m.names, v)
        self.assertAlmostEqual(
            h, self.obs.row["ECOSW"] + abs(self.obs.row["ECOSW_EUP"])
        )
        self.assertAlmostEqual(
            k, self.obs.row["ESINW"] - abs(self.obs.row["ESINW_ELO"])
        )
        self.assertAlmostEqual(
            10**rho * ((1 + k) / np.sqrt(1 - h * h - k * k)) ** 3, 10 ** v[0]
        )

    def test_multiplicative_profile(self):
        rng = np.random.default_rng(78)
        t = np.linspace(-1, 1, 301)
        err = rng.uniform(0.0001, 0.0003, len(t))
        m = 1 - 0.013 * np.exp(-(t**4) / 0.014)
        X = np.polynomial.polynomial.polyvander(t, 2) * m[:, None]
        truth = np.array([1.001, 0.003, 0.0004])
        raw = X @ truth
        res, c = profile(t, raw, err, m, 2, 1)
        np.testing.assert_allclose(c, truth, atol=5e-13)
        self.assertLess(np.max(abs(res)), 1e-8)
        y = raw + rng.normal(size=len(t)) * err
        res, c = profile(t, y, err, m, 2, 1)
        self.assertLess(
            np.max(
                abs((X / err[:, None]).T @ res)
                / np.linalg.norm(X / err[:, None], axis=0)
            ),
            1e-8,
        )
        _, c_oot = profile(
            t[abs(t) > 0.4], y[abs(t) > 0.4], err[abs(t) > 0.4], m[abs(t) > 0.4], 2, 1
        )
        self.assertGreater(np.sum(((y - X @ c_oot) / err) ** 2), res @ res)

    def test_marginal_likelihood_against_dense_covariance(self):
        rng = np.random.default_rng(333)
        X = rng.normal(size=(33, 3)) * 11
        depth = rng.normal(size=33) * 3
        z = rng.normal(size=33)
        sd = 0.012
        C = np.eye(len(z)) + 0.05**2 * X @ X.T + sd**2 * np.outer(depth, depth)
        factor = cho_factor(C)
        brute = z @ cho_solve(factor, z) + 2 * np.log(np.diag(factor[0])).sum()
        self.assertAlmostEqual(gaussian_window(z, X, depth, sd)[0], brute, places=10)

    def test_timing_is_epoch_dependent(self):
        from koi97_models import Transit

        m = Individual(self.obs, "A2")
        v = m.start.copy()
        v[-2:] = [4, 0.12]
        direct = Transit(self.obs.row, m.t - m.epoch * v[-1] / 86400).evaluate(
            m.names, v
        )
        self.assertLess(np.max(abs(m.predict(v) - direct)), 2e-7)


if __name__ == "__main__":
    unittest.main()
