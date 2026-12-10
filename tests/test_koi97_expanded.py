import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_expanded import FIXED_SD, Experiment, orbit, physical_samples
from koi97_expanded_flow import bounded_shape, precondition, to_shape
from koi97_models import Transit, physical


class ExpandedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Experiment()

    def test_generating_prior(self):
        s = self.s
        rng = np.random.default_rng(104)
        v = np.array([s.prior(rng) for _ in range(4096)])
        out = physical_samples(s.row, v)
        self.assertTrue(
            ((np.log10(out[:, 0]) > 2.1) & (np.log10(out[:, 0]) < 3.4)).all()
        )
        self.assertAlmostEqual(np.log10(out[:, 0]).mean(), 2.75, delta=0.025)
        for j in (5, 6):
            self.assertAlmostEqual(v[:, j].std(), 1, delta=0.05)
        for i in range(10):
            rho, h, k, _ = physical(s.row, s.raw.names, v[i])
            np.testing.assert_allclose([10**rho, h, k], out[i, [0, 5, 6]])

    def test_exposure_and_projection(self):
        s = self.s
        v = s.prior(np.random.default_rng(92))
        idx = np.arange(0, len(s.t), 41)
        direct = Transit(s.row, s.t[idx])
        np.testing.assert_allclose(
            s.mean_curve(v)[idx], direct.evaluate(s.raw.names, v), atol=3e-7, rtol=0
        )
        self.assertGreater(direct.model.supersample_factor, 1)
        self.assertAlmostEqual(direct.model.exp_time, 58.8488 / 86400 * 0.8)
        self.assertEqual(s.real.shape, (s.nb + sum(s.good),))
        np.testing.assert_allclose(s.compress(np.ones_like(s.t)), 1.0, atol=1e-12)

    def test_gaussian_event_moments(self):
        s = self.s
        rng = np.random.default_rng(411)
        v = s.prior(rng)
        v[-1] = np.log(0.035)
        mean, cov, cross, var = s.moments(v)
        # Full joint summary after dropping the exactly redundant central mean.
        C = np.block([[cov[s.wing][:, s.wing], cross], [cross.T, np.diag(var)]])
        ix = np.r_[np.flatnonzero(s.wing), np.arange(s.nb, len(mean))]
        model = s.mean_curve(v)
        sfast = s.mean_curve
        try:
            s.mean_curve = lambda _: model
            y = np.array([s.simulate_pair(v, rng)[1, ix] for _ in range(480)])
        finally:
            s.mean_curve = sfast
        # Depth variance and common-mode covariance seen by the two representations.
        for idx in [len(ix) - 1, 16, 40, 63]:
            self.assertLess(
                abs(y[:, idx].mean() - mean[ix[idx]]), 4 * np.sqrt(C[idx, idx] / len(y))
            )
            self.assertAlmostEqual(y[:, idx].var() / C[idx, idx], 1, delta=0.25)
        d = y[0] - mean[ix]
        chol = cho_factor(C, lower=True)
        expected = -0.5 * (d @ cho_solve(chol, d) + 2 * np.log(np.diag(chol[0])).sum())
        simulated = mean.copy()
        simulated[ix] = y[0]
        self.assertAlmostEqual(s.loglike(v, simulated, True), expected, places=6)

    def test_conditioning_matches_full_window_ratio(self):
        from koi97_event_noise import gaussian_window

        s = self.s
        m = s.raw
        i = m.blocks[0]
        X = m.bases[0]
        outer = abs(m.t[i]) > 0.20
        c, cov = s.cal[0]
        root = np.linalg.cholesky(cov)
        rng = np.random.default_rng(442)
        differences = []
        for _ in range(2):
            v = s.prior(rng)
            v[-1] = np.log(FIXED_SD)
            transit = m.predict(v)[i]
            y = m.y[i] / m.s[i]
            shape = transit[:, None] * X
            depth = (transit - 1) / m.s[i]
            joint = gaussian_window(y - transit / m.s[i], shape, depth, FIXED_SD)[0]
            # Remove parameter-independent continuum terms by comparing two shapes.
            A = np.column_stack([shape[~outer] @ root, depth[~outer] * FIXED_SD])
            z = (y - shape @ c)[~outer]
            gram = np.eye(A.shape[1]) + A.T @ A
            coeff = np.linalg.solve(gram, A.T @ z)
            res = z - A @ coeff
            conditional = res @ res + coeff @ coeff + np.linalg.slogdet(gram)[1]
            differences.append(joint - conditional)
        self.assertAlmostEqual(*differences, places=6)

    def test_fixed_stage_shares_same_noise(self):
        s = self.s
        v = s.prior(np.random.default_rng(440))
        v[-1] = np.log(FIXED_SD)
        a, b = s.simulate_pair(v, np.random.default_rng(441))
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)

    def test_bounds_roundtrip(self):
        s = self.s
        rng = np.random.default_rng(414)
        v = np.array([s.prior(rng) for _ in range(8)])
        x = v[:, [0, 1, 2, 3, 4, 7]].copy()
        x[:, 5] += orbit(s.row, v)[3]
        center = x.copy()
        center[:, 1] *= 0.98
        G = precondition(
            center,
            np.broadcast_to(
                np.diag([0.02, 0.02, 0.001, 0.02, 0.04, 2.0]), (len(x), 6, 6)
            ),
        )
        z, _ = bounded_shape(s.row, center, G, v[:, 5:7], to_shape(x))
        recovered, _ = bounded_shape(s.row, center, G, v[:, 5:7], z, inverse=True)
        np.testing.assert_allclose(recovered, to_shape(x), rtol=1e-10, atol=2e-12)
