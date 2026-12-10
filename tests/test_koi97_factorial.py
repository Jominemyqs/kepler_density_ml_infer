import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from koi97_bench_neural import encode, precondition, sd_cdf
from koi97_expanded import physical_samples
from koi97_factorial import block, experiment, record
from koi97_factorial_importance import ess, phys_logdet, ratios, supported, weights
from koi97_factorial_metrics import quantiles
from koi97_robust_evaluate import predictive


class FactorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = experiment()
        cls.v = cls.s.prior(np.random.default_rng(38124))

    def test_target_volume_in_both_measures(self):
        v = self.v.copy()
        for direction in (-1, 1):
            v[5:7] = direction * np.array([0.73, 0.42])
            h = np.array([1e-6] * 7 + [1e-4, 1e-6])
            jac = (
                physical_samples(self.s.row, v + np.diag(h))
                - physical_samples(self.s.row, v - np.diag(h))
            ).T / (2 * h)
            self.assertAlmostEqual(
                np.linalg.slogdet(jac)[1], phys_logdet(self.s, v[None])[0], places=7
            )

    def test_support_and_constant_logits(self):
        invalid = self.v.copy()
        invalid[8] = -8.01
        self.assertEqual(
            supported(self.s, np.array([self.v, invalid])).tolist(), [True, False]
        )
        w = weights(np.array([954.0, 954.0, -np.inf]))
        np.testing.assert_allclose(w, [0.5, 0.5, 0])
        self.assertAlmostEqual(ess(w), 2.0)
        np.testing.assert_array_equal(
            quantiles(np.array([2.0, 4.0, 6.0]), w, [0.2, 0.8]).ravel(), [2.0, 4.0]
        )

    def test_ratio_against_native_numerical_jacobian(self):
        s, v = self.s, self.v
        obs = record(s, v, s.simulate_pair(v, np.random.default_rng(9412))[1])
        latent = torch.distributions.Independent(
            torch.distributions.Normal(torch.zeros(9), torch.ones(9)), 1
        )
        h = np.array([1e-7, 1e-7, 1e-8, 1e-7, 1e-7, 1e-6, 1e-6, 1e-4, 1e-7])
        for mode in ("base", "joint"):

            def forward(p, mode=mode):
                c = obs["c"]
                cd = obs["event" if mode == "joint" else "cdf"]
                return encode(
                    s,
                    c,
                    precondition(c, obs["L"]),
                    sd_cdf(cd, True),
                    p,
                    True,
                    ridge=mode == "joint",
                )[0]

            numeric = (forward(v + np.diag(h)) - forward(v - np.diag(h))).T / (2 * h)
            actual, _native, _ = ratios(s, lambda _: latent, obs, v[None], mode)
            expected = (
                s.loglike(v, obs["y"])
                - 0.5 * np.sum(v[5:7] ** 2)
                - latent.log_prob(
                    torch.tensor(forward(v[None]), dtype=torch.float32)
                ).item()
                - np.linalg.slogdet(numeric)[1]
            )
            self.assertAlmostEqual(actual[0], expected, places=4)

    def test_common_snr_without_changing_target(self):
        cases = block(self.s, 38)
        np.testing.assert_allclose(
            [x["snr"] for x in cases], cases[0]["snr"], rtol=1e-8
        )
        v = np.stack([x["v"] for x in cases])
        self.assertTrue(supported(self.s, v).all())
        np.testing.assert_array_equal(
            (v[:, 1] + v[:, 2] > 1), [False, False, True, True]
        )
        logrho = np.log10(physical_samples(self.s.row, v)[:, 0])
        self.assertTrue(np.all((logrho[[0, 2]] > 2.45) & (logrho[[0, 2]] < 3.05)))
        self.assertTrue(np.all(logrho[[1, 3]] < 2.135))
        np.testing.assert_allclose(v[:, 3:], np.broadcast_to(v[0, 3:], v[:, 3:].shape))

    def test_predictive_rejections_are_explicit(self):
        rejected = Mock()
        rejected.gaussian.side_effect = ValueError("physical log density outside prior")
        avg, n = predictive(rejected, None, self.v[None], report_rejected=True)
        self.assertTrue(np.isnan(avg).all())
        self.assertEqual(n, 24)
        with self.assertRaisesRegex(ValueError, "physical log density"):
            predictive(rejected, None, self.v[None])
        rejected.gaussian.side_effect = ValueError("unexpected likelihood error")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            predictive(rejected, None, self.v[None], report_rejected=True)
