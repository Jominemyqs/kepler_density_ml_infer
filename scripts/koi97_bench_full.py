"""Full-window conditional Gaussian for paired synthetic observations, including shoulders."""

import numpy as np
from koi97_projection import Projection


class FullWindow(Projection):
    def __init__(self, case, shoulders=True):
        super().__init__("R1")
        self.rep = "full"
        if case == "real":
            observed = self.raw.y.copy()
        else:
            seed, i = (443, 0) if case == "legacy" else (1602, int(case))
            rng = np.random.default_rng([seed, i])
            v = self.prior(rng)
            state = rng.bit_generator.state
            base, d = self.simulate_flux(v, rng)
            raw_flux = (base + np.exp(v[-1]) * d) * self.baseline
            rng.bit_generator.state = state
            a = rng.normal(size=(len(self.cal), 3))
            shoulder_rng = np.random.default_rng([seed, i, 2471])
            observed = self.raw.y.copy()
            observed[self.mask] = raw_flux
            for j, (ids, X, (c, cov)) in enumerate(
                zip(self.raw.blocks, self.raw.bases, self.cal)
            ):
                sel = (~self.mask[ids]) & (abs(self.raw.t[ids]) <= 0.20)
                beta = c + np.linalg.cholesky(cov) @ a[j, : len(c)]
                observed[ids[sel]] = self.raw.s[ids[sel]] * (
                    X[sel] @ beta + shoulder_rng.normal(size=sel.sum())
                )
        # With unity continuum outside +/-0.17 d, all other cadences are ancillary.
        # Condition continuum coefficients on both outer and shoulder data exactly once.
        self.ref_obs = observed
        self.event_starts = np.r_[0, np.flatnonzero(np.diff(self.ev)) + 1]
        coeff = []
        design = []
        for ids, X in zip(self.raw.blocks, self.raw.bases):
            keep = self.mask[ids]
            ancillary = (~keep) if shoulders else (abs(self.raw.t[ids]) > 0.20)
            A = X[ancillary]
            gram = A.T @ A + np.eye(A.shape[1]) / 0.05**2
            loc = np.eye(len(gram))[0]
            mu = loc + np.linalg.solve(
                gram,
                A.T @ (observed[ids[ancillary]] / self.raw.s[ids[ancillary]] - A @ loc),
            )
            coeff.extend(X[keep] @ mu)
            Z = X[keep] @ np.linalg.cholesky(np.linalg.inv(gram))
            design.append(np.pad(Z, ((0, 0), (0, 3 - len(mu)))))
        self.poly = np.vstack(design)
        self.polyprod = np.stack(
            [self.poly[:, i] * self.poly[:, j] for i, j in zip(*np.tril_indices(3))]
        )
        self.mu = np.array(coeff)
        self.zobs = observed[self.mask] / self.raw.s[self.mask]
        self.invs = 1 / self.raw.s[self.mask]
        self.real = self.compress(observed[self.mask] / self.baseline)

    def loglike(self, v, y=None, event=True):
        m = self.mean_curve(v)
        z = self.zobs - m * self.mu
        d = (m - 1) * self.invs * np.exp(v[-1])
        starts = self.event_starts

        def sums(rows):
            return np.add.reduceat(rows, starts, axis=-1).T

        gram = np.broadcast_to(np.eye(4), (len(starts), 4, 4)).copy()
        i, j = np.tril_indices(3)
        gram[:, i, j] += sums(self.polyprod * m**2)
        gram[:, j, i] = gram[:, i, j]
        gram[:, :3, 3] = sums(self.poly.T * (m * d))
        gram[:, 3, :3] = gram[:, :3, 3]
        gram[:, 3, 3] += sums(d * d)
        right = np.c_[sums(self.poly.T * (m * z)), sums(d * z)]
        sol = np.linalg.solve(gram, right[..., None])[:, :, 0]
        return -0.5 * (z @ z - (right * sol).sum() + np.linalg.slogdet(gram)[1].sum())
