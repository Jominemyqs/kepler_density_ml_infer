"""Check the induced density against an independent cadence-level Gaussian push-forward."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import unittest
from scipy.stats import multivariate_normal
from koi97_projection import Projection
from koi97_expanded import Experiment


def check_joint_summary(representation):
    s = Projection(representation)
    rng = np.random.default_rng(214)
    v = s.prior(rng)
    m = s.mean_curve(v)
    mean, cov, cross, var = s.gaussian(v)
    # Direct Gaussian for a small subset of overlapping fold and event rows.
    bins = np.array([s.central - 4, s.central + 2, s.central + 10])
    events = np.array([2, 16, 31, 63])
    W = np.vstack(
        [s.w * (s.bin == j) / s.den[j] for j in bins]
        + [s.w * s.template[s.bin] * (s.ev == e) / s.D[e] for e in events]
    )
    ref = (W * s.s**2) @ W.T
    loadings = np.column_stack(
        [s.basis * m[:, None], (m - 1) / s.baseline * np.exp(v[-1])]
    )
    for e in range(len(s.D)):
        mask = s.ev == e
        B = W[:, mask] @ loadings[mask]
        ref += B @ B.T
    full = np.block([[cov, cross], [cross.T, np.diag(var)]])
    j = np.r_[np.searchsorted(np.flatnonzero(s.wing), bins), s.nb - 1 + events]
    np.testing.assert_allclose(full[np.ix_(j, j)], ref, rtol=2e-12, atol=1e-21)
    base, d = s.simulate_flux(v, rng)
    flux = base + np.exp(v[-1]) * d
    y = s.compress(flux)
    f, c = s.independent_coordinates(y - mean)
    np.testing.assert_allclose(np.r_[f, c][j], W @ (flux - m), atol=2e-14)
    assert (
        abs(
            s.loglike(v, y)
            - (
                multivariate_normal.logpdf(np.r_[f, c], cov=full)
                + len(full) * np.log(2 * np.pi) / 2
            )
        )
        < 1e-6
    )
    if representation == "R0":
        assert abs(s.loglike(v, y) - Experiment().loglike(v, y, True)) < 1e-6


class ProjectionTests(unittest.TestCase):
    def test_forward_operators(self):
        for rep in ("R0", "R1"):
            with self.subTest(rep=rep):
                check_joint_summary(rep)
