import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_bench_neural import decode, encode, make_model, precondition, sd_cdf
from koi97_bench_full import FullWindow
from koi97_expanded import physical_samples
from koi97_projection import Projection
import torch


class BenchmarkTests(unittest.TestCase):
    def test_support_map_and_jacobian(self):
        s = Projection("R1")
        rng = np.random.default_rng(723)
        v = s.prior(rng)
        y = s.simulate_pair(v, rng)[1]
        emb = s.embed(y)

        def z(x):
            return encode(s, emb[0], precondition(*emb[:2]), sd_cdf(emb[-1], True), x)

        values, j = z(v[None, :])
        np.testing.assert_allclose(decode(s, emb, values)[0], v, atol=1e-9)
        step = np.array([1e-7, 1e-7, 1e-8, 1e-7, 1e-7, 1e-5, 1e-5, 1e-4, 1e-7])
        plus, minus = v + np.diag(step), v - np.diag(step)
        Jz = (z(plus)[0] - z(minus)[0]).T / (2 * step)
        Jp = (physical_samples(s.row, plus) - physical_samples(s.row, minus)).T / (
            2 * step
        )
        self.assertAlmostEqual(
            np.linalg.slogdet(Jz)[1] - np.linalg.slogdet(Jp)[1], j[0], places=5
        )
        wide = decode(s, emb, rng.normal(size=(512, 9)) * 2)
        physical = physical_samples(s.row, wide)
        self.assertTrue(
            (physical[:, 0] >= 10**2.1 - 1e-8).all()
            and (physical[:, 0] <= 10**3.4 + 1e-8).all()
        )
        self.assertTrue(
            (wide >= s.raw.lo - 1e-9).all() and (wide <= s.raw.hi + 1e-9).all()
        )

    def test_full_window_likelihood_ratio(self):
        s = FullWindow("real")
        v = np.array([2.365, 0.56, 0.08, 0.4, 0.35, 0.1, 0.2, 2.0, -4.8])
        delta = np.array([0.001, 0.001, 0.0001, 0.02, -0.01, 0.1, 0.02, 0.5, 0.05])
        ll = s.loglike(v) - s.loglike(v + delta)
        old = -0.5 * (s.raw.evaluate(v) - s.raw.evaluate(v + delta))
        self.assertAlmostEqual(ll, old, places=6)

    def test_both_conditional_distributions(self):
        for name in ("MDN", "NSF"):
            model = make_model(name, 0)
            d = model(torch.zeros(3, 224))
            torch.manual_seed(72)
            x = d.sample((4,))
            torch.manual_seed(72)
            self.assertTrue(torch.equal(x, d.sample((4,))))
            self.assertEqual(x.shape, (4, 3, 9))
            self.assertTrue(torch.isfinite(d.log_prob(x)).all())

    def test_boundary_proposal_change_of_variables(self):
        from koi97_bench_refine import intensity_coords, intensity_decode
        from koi97_bench_transport import Triangular

        s = Projection("R1")
        rng = np.random.default_rng(753)
        v = np.array([s.prior(rng) for _ in range(256)])
        raw, j = intensity_coords(s, None, v)
        np.testing.assert_allclose(intensity_decode(s, None, raw), v, atol=1e-9)
        t = Triangular(raw)
        z, ladj = t.transform(raw)
        np.testing.assert_allclose(t.transform(z, inverse=True), raw, atol=2e-9)
        step = np.maximum(v.std(0) * 1e-6, 1e-9)

        def mapped(x):
            return t.transform(intensity_coords(s, None, x)[0])[0]

        D = (mapped(v[5] + np.diag(step)) - mapped(v[5] - np.diag(step))).T / (2 * step)
        self.assertAlmostEqual(np.linalg.slogdet(D)[1], j[5] + ladj[5], places=4)

    def test_unbinned_replay_uses_same_synthetic_cadences(self):
        s = FullWindow("legacy")
        rng = np.random.default_rng([443, 0])
        v = s.prior(rng)
        base, delta = s.simulate_flux(v, rng)
        flux = base + np.exp(v[-1]) * delta
        np.testing.assert_allclose(
            s.ref_obs[s.mask] / s.baseline, flux, rtol=0, atol=4e-15
        )
        np.testing.assert_allclose(s.real, s.compress(flux), rtol=0, atol=4e-15)
