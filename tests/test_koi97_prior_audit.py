import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from koi97_bench_neural import encode, decode, precondition, sd_cdf
from koi97_expanded import orbit, physical_samples
from koi97_prior_audit import Projection, design, valid


class PriorAuditTests(unittest.TestCase):
    def test_profile_proposal_change_of_measure(self):
        from koi97_prior_grazing import GrazingCoordinates

        rng = np.random.default_rng(51127)
        s = design("P2")
        chart = object.__new__(GrazingCoordinates)
        chart.bs = np.array([0.02, 0.6, 0.98])
        chart.qs = np.array([0.001, 0.5, 0.999])
        chart.g = rng.normal(size=(3, 3, 4))
        v = s.prior(rng)
        raw, jac = chart.encode(s, None, v[None])
        np.testing.assert_allclose(chart.decode(s, None, raw)[0], v, atol=1e-9)
        steps = np.full(9, 1e-6)
        steps[7] = 1e-4
        a = chart.encode(s, None, v + np.diag(steps))[0]
        b = chart.encode(s, None, v - np.diag(steps))[0]
        self.assertAlmostEqual(
            np.linalg.slogdet((a - b).T / (2 * steps))[1], jac[0], places=5
        )

    def test_zero_width_conditional_orbit(self):
        from koi97_orbit_bounds import apparent_limits, orbital_decode

        s = design("P2")
        zh = np.array([-2.0, -0.4, 1.2])
        _, upper = apparent_limits(s, zh)
        result = orbital_decode(s, upper, zh, np.array([-1.0, 0.0, 2.0]))
        np.testing.assert_allclose(result, 12.0, atol=1e-12)

    def test_historical_control_and_eclipse_measure(self):
        p0 = design("P0")
        legacy = Projection("R1")
        weak = design("P3weak")
        for i in range(6):
            truth = p0.prior(np.random.default_rng(i))
            np.testing.assert_array_equal(truth, legacy.prior(np.random.default_rng(i)))
            other = weak.prior(np.random.default_rng(i))
            np.testing.assert_allclose(other[5:7], 1.5 * truth[5:7])
            self.assertEqual(p0.loglike(truth, p0.real), weak.loglike(truth, weak.real))
            self.assertAlmostEqual(orbit(p0.row, truth)[0], orbit(weak.row, other)[0])

    def test_transforms_outside_pilot(self):
        for setting in ("P1", "P2", "P3weak"):
            s = design(setting)
            rng = np.random.default_rng(925)
            v = s.prior(rng)
            if setting == "P2":
                v[1:3] = [0.956, 0.153]
            if setting == "P1":
                v[0] += 3.81 - orbit(s.row, v)[0]
            y = s.simulate_pair(v, rng)[1]
            c, L, ctx, cdf = emb = s.embed(y)

            def transform(vs, corrected):
                return encode(
                    s, c, precondition(c, L), sd_cdf(cdf, True), vs, corrected
                )

            for corrected in (False, True):
                z, j = transform(v[None], corrected)
                np.testing.assert_allclose(
                    decode(s, emb, z, corrected)[0], v, atol=2e-8
                )
                self.assertTrue(valid(s, v[None])[0])
                h = np.array([1e-7, 1e-7, 1e-8, 1e-7, 1e-7, 1e-6, 1e-6, 1e-4, 1e-7])
                a, b = v + np.diag(h), v - np.diag(h)
                p = (physical_samples(s.row, a) - physical_samples(s.row, b)).T / (
                    2 * h
                )
                latent = (transform(a, corrected)[0] - transform(b, corrected)[0]).T / (
                    2 * h
                )
                self.assertAlmostEqual(
                    np.linalg.slogdet(latent)[1] - np.linalg.slogdet(p)[1],
                    j[0],
                    places=4,
                )
