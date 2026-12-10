import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import koi97_branch_proposal as branch


class BranchProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = branch.experiment()
        cls.y = branch.getobs("GI01")["y"]
        cls.contexts, cls.records, cls.plans = branch.charts(cls.s, cls.y)

    def test_side_fits_and_defensive_allocation(self):
        records = {r["anchor"]: r for r in self.records}
        for name, g in [("side_G", True), ("side_N", False)]:
            row = records[name]
            self.assertEqual(row["grazing"], g)
            self.assertTrue(0 < row["q2"] < 1)
        self.assertLess(records["restart"]["chi2"], records["legacy"]["chi2"] - 300)
        self.assertAlmostEqual(sum(self.plans["mixture"].values()), 1)
        self.assertGreaterEqual(self.plans["mixture"][0], 0.125)

    def test_physical_preconditioner(self):
        # Rebuild the Fisher matrix using independent differences in physical coordinates.
        for c in self.contexts[-2:]:
            x = c["c"]
            h = np.array([1e-6, 1e-7, 1e-8, 1e-6, 1e-6, 1e-3])
            J = np.column_stack(
                [
                    (self.s.fast_curve(x + dx) - self.s.fast_curve(x - dx))
                    / (2 * step * self.s.err)
                    for dx, step in zip(np.diag(h), h)
                ]
            )
            scales = np.array([0.4, 0.25, 0.02, 0.3, 0.3, 200])
            A = (J * scales).T @ (J * scales) + np.eye(6)
            actual = c["L"] / scales[:, None]
            # Finite-difference noise in nearly flat directions can be amplified.
            self.assertTrue(
                np.allclose(np.linalg.inv(actual @ actual.T), A, rtol=0.012, atol=1.5)
            )

    def test_full_mixture_denominator_and_halves(self):
        rng = np.random.default_rng(91)

        def draw(s, net, ctx, n, seed):
            return rng.normal(ctx["x"], 1, (n, 1))

        def logq(s, net, ctx, v, mode):
            return -((v[:, 0] - ctx["x"]) ** 2) / 2

        with (
            patch.object(branch, "HALF", 16),
            patch.object(branch, "draws", draw),
            patch.object(branch, "proposal_logp", logq),
            patch.object(branch, "exact_native", lambda s, c, v: -(v[:, 0] ** 2) / 2),
            patch.object(branch, "phys_logdet", lambda s, v: np.zeros(len(v))),
        ):
            d = branch.draw_mixture(
                None, None, [{"x": 0}, {"x": 2}], {0: 0.25, 1: 0.75}, 42
            )
        v = d["v"][:, 0]
        expected = logsumexp(
            [np.log(0.25) - v * v / 2, np.log(0.75) - (v - 2) ** 2 / 2], axis=0
        )
        np.testing.assert_allclose(d["logweight"], -v * v / 2 - expected)
        for idx in np.split(d["anchor"], 2):
            self.assertEqual(list(np.bincount(idx)), [4, 12])


if __name__ == "__main__":
    unittest.main()
