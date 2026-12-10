import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_bench_neural import decode, encode, precondition, sd_cdf
from koi97_expanded import orbit, physical_samples
from koi97_orbit_bounds import orbital_decode, orbital_encode
from koi97_projection import Projection


class OrbitBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Projection("R1")

    def test_both_edges_and_physical_jacobian(self):
        s = self.s
        rng = np.random.default_rng(7711)
        for lr in (2.103, 2.75, 3.397):
            v = s.prior(rng)
            v[0] += lr - orbit(s.row, v)[0]
            emb = s.embed(s.simulate_pair(v, rng)[1])

            def forward(vs):
                return encode(
                    s, emb[0], precondition(*emb[:2]), sd_cdf(emb[3], True), vs, True
                )

            z, j = forward(v[None, :])
            np.testing.assert_allclose(decode(s, emb, z, True)[0], v, atol=3e-9)
            h = np.array([1e-7, 1e-7, 1e-8, 1e-7, 1e-7, 1e-5, 1e-5, 1e-4, 1e-7])
            p, m = v + np.diag(h), v - np.diag(h)
            jp = (physical_samples(s.row, p) - physical_samples(s.row, m)).T / (2 * h)
            jz = (forward(p)[0] - forward(m)[0]).T / (2 * h)
            self.assertAlmostEqual(
                np.linalg.slogdet(jz)[1] - np.linalg.slogdet(jp)[1], j[0], places=4
            )

    def test_tail_orbits(self):
        s = self.s
        v = np.zeros((30, 9))
        v[:, 5] = np.linspace(-3, 3, 30)
        v[:, 0] = np.linspace(1.7, 3.9, 30)
        z = np.linspace(-5, 5, 30)
        v[:, 6] = orbital_decode(s, v[:, 0], v[:, 5], z)
        zz, j = orbital_encode(s, v[:, 0], v[:, 5], v[:, 6])
        np.testing.assert_allclose(zz, z, atol=1e-7)
        self.assertTrue(np.isfinite(j).all())
        rho = orbit(s.row, v)[0]
        self.assertTrue(((rho > 2.1) & (rho < 3.4)).all())

    def test_delayed_proposal_anchor_and_depth_variance(self):
        from koi97_workstream_delayed import FastTarget

        s = self.s
        rng = np.random.default_rng(5293)
        v = s.prior(rng)
        y = s.simulate_pair(v, rng)[1]
        guide = FastTarget(s, y, v)
        gaps = []
        for lsd in (-7, -5, -3):
            p = v.copy()
            p[-1] = lsd
            gaps.append(s.loglike(p, y) - guide.loglike(p))
        np.testing.assert_allclose(gaps, gaps[0], atol=3e-7, rtol=0)
