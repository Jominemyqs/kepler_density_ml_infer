import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_ridge import experiment, event_cdf
from koi97_robust import extract
from koi97_expanded import SD_GRID, physical_samples
from koi97_bench_neural import encode, decode, precondition, sd_cdf


class RidgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = experiment()
        rng = np.random.default_rng(873012)
        v = cls.s.prior(rng)
        v[1] = 0.96
        v[2] = 0.106
        cls.v = v
        cls.y = cls.s.simulate_pair(v, rng)[1]
        cls.emb = extract(cls.s, cls.y)[1]

    def test_reordered_physical_jacobian(self):
        c, L, ctx, old = self.emb
        new = event_cdf(self.s, self.y, c)

        def z(x):
            return encode(
                self.s, c, precondition(c, L), sd_cdf(new, True), x, True, ridge=True
            )

        v = self.v.copy()
        for q in [0.03, 0.55, 0.972]:
            v[4] = q
            raw, j = z(v[None])
            np.testing.assert_allclose(
                decode(self.s, (c, L, ctx, new), raw, True, ridge=True)[0], v, atol=8e-8
            )
            h = np.array([1e-7, 1e-7, 1e-8, 1e-7, 1e-7, 1e-6, 1e-6, 1e-4, 1e-7])
            a, b = v + np.diag(h), v - np.diag(h)
            jac = (z(a)[0] - z(b)[0]).T / (2 * h)
            phys = (
                physical_samples(self.s.row, a) - physical_samples(self.s.row, b)
            ).T / (2 * h)
            self.assertAlmostEqual(
                j[0], np.linalg.slogdet(jac)[1] - np.linalg.slogdet(phys)[1], places=4
            )

    def test_cdf_and_direct_limb_coordinate(self):
        c, L, _, _ = self.emb
        cd = event_cdf(self.s, self.y, c)
        self.assertTrue(np.all(np.diff(cd) >= 0))
        np.testing.assert_array_equal(cd[[0, -1]], [0, 1])
        p = np.tile(self.v, (3, 1))
        p[:, 1] = [0.24, 0.74, 0.96]
        z, _ = encode(
            self.s, c, precondition(c, L), sd_cdf(cd, True), p, True, ridge=True
        )
        np.testing.assert_allclose(
            3 * np.sinh(z[:, 4] / 3), np.log(self.v[4] / (1 - self.v[4]))
        )

    def test_event_dispersion_proxy_against_direct_offset_integration(self):
        s = self.s
        center = self.emb[0]
        model = s.fast_curve(center)[s.bin]
        # Use the observation operator on each nuisance loading independently.
        def projection(loading):
            summary = s.compress(1 + loading) - 1
            return s.independent_coordinates(summary)[1]

        residual = s.independent_coordinates(self.y - s.compress(model))[1]
        noise = s.cs ** 2 + sum(projection(model * col) ** 2 for col in s.basis.T)
        depth = projection((model - 1) / s.baseline)
        log_integrals = []
        for u in SD_GRID:
            var = noise + depth ** 2 * np.exp(2 * u)
            precision = 1 / var
            center_offset = np.average(residual, weights=precision)
            width = 1 / np.sqrt(precision.sum())
            offsets = center_offset + width * np.linspace(-10, 10, 101)
            log_density = -0.5 * (np.log(var) + (residual - offsets[:, None]) ** 2 / var).sum(1)
            mass = np.trapezoid(np.exp(log_density - log_density.max()), x=offsets)
            log_integrals.append(np.log(mass) + log_density.max())
        weights = np.exp(log_integrals - np.max(log_integrals))
        cumulative = np.r_[0., np.cumsum((weights[1:] + weights[:-1]) / 2)]
        np.testing.assert_allclose(event_cdf(s, self.y, center), cumulative / cumulative[-1],
                                   atol=5e-10)


if __name__ == "__main__":
    unittest.main()
