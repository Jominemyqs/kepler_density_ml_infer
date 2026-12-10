"""Flatten the grazing b/limb ridge for MCMC proposals using a deterministic folded fit."""

import argparse
import numpy as np
from scipy.optimize import least_squares
from koi97_prior_audit import design, OUT
from koi97_expanded import orbit
from koi97_workstream_delayed import run


class GrazingCoordinates:
    def __init__(self, s, y):
        rng = np.random.default_rng(22806)
        b0, b1 = s.raw.lo[1], s.raw.hi[1]
        self.bs = np.unique(
            np.r_[
                np.linspace(b0, 0.78, 7),
                np.linspace(0.78, 0.90, 10),
                np.linspace(0.90, b1, 42),
            ]
        )
        self.qs = np.linspace(0.0001, 0.9999, 11)
        if b1 <= 0.9:
            self.bs = np.linspace(b0, b1, 49)
        c, L, _, cdf = s.embed(y)
        lsd = np.interp(0.5, cdf, np.linspace(-8, -2, len(cdf)))
        self.g = np.zeros((len(self.bs), len(self.qs), 4))
        weights = []
        for j, q in enumerate(self.qs):
            init = c[[0, 2, 3, 5]].copy()
            init[1] = np.log(init[1])
            init[2] = np.sqrt(init[2])
            init = np.clip(
                init,
                [1.400001, np.log(s.raw.lo[2]) + 1e-6, 0.00011, -599.99],
                [4.099999, np.log(s.raw.hi[2]) - 1e-6, 0.99989, 599.99],
            )
            for i in range(len(self.bs) - 1, -1, -1):
                b = self.bs[i]

                def residual(a):
                    app, logr, root, t = a
                    return (
                        s.fast_curve([app, b, np.exp(logr), root**2, q, t]) - y[: s.nb]
                    ) / s.err

                fit = least_squares(
                    residual,
                    init,
                    bounds=(
                        [1.4, np.log(s.raw.lo[2]), 0.0001, -600],
                        [4.1, np.log(s.raw.hi[2]), 0.9999, 600],
                    ),
                    x_scale=[0.2, 0.2, 0.2, 50],
                    max_nfev=65,
                    ftol=1e-7,
                )
                self.g[i, j] = init = fit.x
                weights.append((i, j, fit.cost))
        weights = np.array(weights)
        w = np.exp(-(weights[:, 2] - weights[:, 2].min()) / 2)
        ids = rng.choice(len(w), size=2048, p=w / w.sum())
        i, j = weights[ids, :2].astype(int).T
        bs = np.clip(
            self.bs[i] + rng.normal(0, 0.001, len(i)), b0 + 0.00001, b1 - 0.00001
        )
        qs = np.clip(self.qs[j] + rng.normal(0, 0.02, len(i)), 0.00001, 0.99999)
        raw = np.column_stack(
            [
                bs,
                qs,
                rng.normal(0, 0.0006, len(i)),
                rng.normal(0, 0.0005, len(i)),
                rng.normal(0, 0.0015, len(i)),
                rng.normal(0, 1.0, len(i)),
                rng.normal(size=(len(i), 2)),
                rng.normal(lsd, 0.08, len(i)),
            ]
        )
        self.starts = self.decode(s, None, raw)

    def center(self, b, q):
        i = np.searchsorted(self.bs, b).clip(1, len(self.bs) - 1) - 1
        j = np.searchsorted(self.qs, q).clip(1, len(self.qs) - 1) - 1
        p = ((b - self.bs[i]) / (self.bs[i + 1] - self.bs[i]))[:, None]
        t = ((q - self.qs[j]) / (self.qs[j + 1] - self.qs[j]))[:, None]
        return (1 - p) * ((1 - t) * self.g[i, j] + t * self.g[i, j + 1]) + p * (
            (1 - t) * self.g[i + 1, j] + t * self.g[i + 1, j + 1]
        )

    def encode(self, s, _, v):
        b, r, q1, q2 = v[:, 1:5].T
        with np.errstate(invalid="ignore", divide="ignore"):
            shape = np.c_[v[:, 0], np.log(r), np.sqrt(q1), v[:, 7] + orbit(s.row, v)[3]]
            return np.c_[
                b, q2, shape - self.center(b, q2), v[:, 5:7], v[:, 8]
            ], -np.log(2 * r * np.sqrt(q1))

    def decode(self, s, _, raw):
        b, q = raw[:, :2].T
        sh = raw[:, 2:6] + self.center(b, q)
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.c_[
                sh[:, 0],
                b,
                np.exp(sh[:, 1]),
                sh[:, 2] ** 2,
                q,
                raw[:, 6:8],
                sh[:, 3],
                raw[:, 8],
            ]
            v[:, 7] -= orbit(s.row, v)[3]
        v[sh[:, 2] <= 0] = np.nan
        return v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--setting", choices=["P1", "P2"], default="P2")
    a = p.parse_args()
    s = design(a.setting)
    name = "grazing" if a.setting == "P2" else "lower"
    dest = OUT / a.setting
    y = np.load(dest / (name + ".npz"))["y"]
    coordinates = GrazingCoordinates(s, y)
    run(
        s,
        name,
        a.steps,
        directory=dest,
        case_index=13860,
        chain_label="profile",
        coordinates=coordinates,
    )
