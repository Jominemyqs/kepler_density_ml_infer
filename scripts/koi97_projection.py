"""Paired linear observation operators for the KOI-97 conditional event model."""

import argparse
import json
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from koi97_expanded import Experiment, OUT as ARCHIVE, save_json

OUT = ARCHIVE.parent / "koi97_archbench"
OUT.mkdir(exist_ok=True)
TEMPLATE = [2.55, 0.5, 0.085, 0.36, 0.32, 0.0]


class Projection(Experiment):
    def __init__(self, rep, **observation):
        if rep not in ("R0", "R1"):
            raise ValueError("expected R0 or R1")
        super().__init__(**observation)
        self.rep = rep
        knots = self.raw.knots
        self.left = (
            np.searchsorted(knots, self.t, side="right").clip(1, len(knots) - 1) - 1
        )
        self.alpha = (self.t - knots[self.left]) / (
            knots[self.left + 1] - knots[self.left]
        )
        t = 1 - self.fast_curve(TEMPLATE)
        self.template = t / max(t)
        if rep == "R0":
            self.template[:] = 0
            self.template[self.central] = 1
        self.D = self.sumw @ (self.template**2)
        assert np.all(self.D > 0) and self.template[self.central] > 0
        self.H = self.sumw * self.template / self.D[:, None]
        self.cs = self.D**-0.5
        self.real = self.compress(self.raw.y[self.mask] / self.baseline)

    def mean_curve(self, v):
        values = self.raw.transit.evaluate(self.raw.names, v)
        return values[self.left] + self.alpha * np.diff(values)[self.left]

    def compress(self, y):
        if not hasattr(self, "D") or self.rep == "R0":
            return super().compress(y)
        sums = self.cell(y - 1)
        f = sums.sum(0) / self.den
        projection = sums @ self.template / self.D
        return 1 + np.r_[f, f[self.central] + projection - self.H @ f]

    def gaussian(self, v):
        m = self.mean_curve(v)
        den = np.where(self.sumw > 0, self.sumw, 1)
        u = np.stack(
            [self.cell(m * x) / den for x in self.basis.T]
            + [self.cell((m - 1) / self.baseline) * np.exp(v[-1]) / den],
            axis=-1,
        )
        c = np.einsum("eb,ebd->ed", self.H, u)
        weighted = u * self.frac[..., None]
        f = weighted.transpose(1, 0, 2).reshape(self.nb, -1)[self.wing]
        var = 1 / self.D + (c * c).sum(1)
        cross = (np.einsum("ebd,ed->be", weighted, c) + (self.H / self.den).T)[
            self.wing
        ]
        cov = f @ f.T + np.diag(self.err[self.wing] ** 2)
        return self.compress(m), cov, cross, var

    def independent_coordinates(self, residual):
        f = residual[: self.nb]
        c = residual[self.nb :] - f[self.central] + self.H @ f
        return f[self.wing], c

    def loglike(self, v, y, event=True):
        if not event:
            f = y[: self.nb] - self.compress(self.mean_curve(v))[: self.nb]
            _, cov, _, _ = Experiment.moments(self, v)
            chol = cho_factor(cov, lower=True)
            return -0.5 * (f @ cho_solve(chol, f) + 2 * np.log(np.diag(chol[0])).sum())
        mean, cov, cross, var = self.gaussian(v)
        f, c = self.independent_coordinates(y - mean)
        f = f - cross @ (c / var)
        chol = cho_factor(cov - (cross / var) @ cross.T, lower=True)
        return -0.5 * (
            np.sum(c * c / var + np.log(var))
            + f @ cho_solve(chol, f)
            + 2 * np.log(np.diag(chol[0])).sum()
        )


def generate(label, n=None, seed=None):
    start = perf_counter()
    s, p = Projection("R0"), Projection("R1")
    archive = ARCHIVE / (label + ".npz")
    old = np.load(archive) if archive.exists() else None
    if old:
        cfg = json.loads(archive.with_suffix(".json").read_text())
        n, seed = n or cfg["n"], cfg["seed"]
        ov, oy, oc, oL, ox = [old[k] for k in ("v", "y", "center", "L", "ctx")]
    if label.startswith("empirical"):
        from koi97_expanded_stress import donor_windows

        quarter = 6 if label == "empirical_q6" else 7
        bank = donor_windows(s, quarter)
        counts = np.bincount(s.ev)
    data = []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        v = s.prior(rng)
        noise = None
        if label.startswith("empirical"):
            donor = np.random.default_rng([seed, i, 421])
            noise = np.concatenate(
                [
                    bank[donor.integers(len(bank), size=(k + 31) // 32)].ravel()[:k]
                    for k in counts
                ]
            )
        base, d = s.simulate_flux(v, rng, noise)
        flux = base + np.exp(v[-1]) * d
        ys = np.array([design.compress(flux) for design in (s, p)])
        if old:
            np.testing.assert_array_equal(v, ov[i])
            np.testing.assert_allclose(ys[0], oy[i, 1], atol=1e-14, rtol=0)
            center, L, ctx = oc[i, 1], oL[i, 1], ox[i, 1]
        else:
            center, L, ctx, _ = s.embed(ys[0])
        cdf = [
            design.scatter_cdf(y[: s.nb], y[s.nb :]) for design, y in zip((s, p), ys)
        ]
        data.append((v, ys, center, L, ctx, cdf))
    np.savez_compressed(
        OUT / (label + ".npz"),
        **dict(zip(("v", "y", "center", "L", "ctx", "cdf"), map(np.array, zip(*data)))),
    )
    save_json(
        OUT / (label + ".json"),
        dict(
            n=n,
            seed=seed,
            seconds=perf_counter() - start,
            template=TEMPLATE,
            replayed=bool(old),
            donor_quarter=quarter if label.startswith("empirical") else None,
            donor_windows=len(bank) if label.startswith("empirical") else 0,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("label")
    a.add_argument("--n", type=int)
    a.add_argument("--seed", type=int)
    args = a.parse_args()
    generate(args.label, args.n, args.seed)
