"""Smooth triangular polynomial proposal for curved boundary cases, corrected by exact MH."""

import argparse
import itertools
import json
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from koi97_ablate import diagnostics
from koi97_bench_reference import observations
from koi97_bench_refine import intensity_coords, intensity_decode, mixture
from koi97_expanded import physical_samples, save_json, orbit
from koi97_projection import Projection, OUT


class Triangular:
    """Conditional centering/scaling of an invertible coordinate system; only a proposal."""

    order = [5, 6, 8, 4, 3, 0, 1, 2, 7]

    def basis(self, a):
        n, d = a.shape
        if d == 0:
            return np.ones((n, 1))
        x = np.clip(a, -5, 5)
        terms = [np.ones(n)]
        for degree in (1, 2, 3):
            for ids in itertools.combinations_with_replacement(range(d), degree):
                prod = x[:, ids[0]].copy()
                for i in ids[1:]:
                    prod *= x[:, i]
                terms.append(prod)
        return np.stack(terms, axis=1)

    def __init__(self, raw):
        x = raw[:, self.order]
        self.center = x.mean(0)
        self.scale = x.std(0)
        x = (x - self.center) / self.scale
        self.reg = []
        for j in range(x.shape[1]):
            B = self.basis(x[:, :j])
            A = B.T @ B + 0.03 * np.eye(B.shape[1])
            coef = np.linalg.solve(A, B.T @ x[:, j])
            resid = x[:, j] - B @ coef
            # A smooth local scale improves proposals near prior truncation.
            logscale = 0.5 * np.log(resid**2 + np.mean(resid**2) * 0.05)
            width = np.linalg.solve(A + np.eye(len(A)) * 3, B.T @ logscale)
            self.reg.append((coef, width))

    def transform(self, values, inverse=False):
        n = len(values)
        x = (
            np.empty_like(values)
            if inverse
            else (values[:, self.order] - self.center) / self.scale
        )
        z = np.empty_like(values)
        jac = np.full(n, -np.log(self.scale).sum())
        for j, (coef, width) in enumerate(self.reg):
            B = self.basis(x[:, :j])
            mu = B @ coef
            logscale = np.clip(B @ width, -10, 3)
            jac -= logscale
            if inverse:
                x[:, j] = mu + np.exp(logscale) * values[:, j]
            else:
                z[:, j] = (x[:, j] - mu) * np.exp(-logscale)
        if inverse:
            return (x * self.scale + self.center)[:, np.argsort(self.order)]
        return z, jac


def run(rep, case, n):
    s = Projection(rep)
    y = observations(s, case)
    tag = f"chain_{rep}_{case}"
    seed = 761231 + sum(map(ord, tag)) + n
    sources = [OUT / (tag + "_mixed4500.npz")]
    if n > 5000:
        sources.append(OUT / (tag + "_transport5000.npz"))
    prior = np.concatenate([np.load(f)["chain"].reshape(-1, 9)[::2] for f in sources])
    return run_target(s, y, prior, n, seed, tag, OUT, [f.name for f in sources])


def run_target(s, y, prior, n, seed, tag, directory, pilot_names, coordinates=None):
    rng = np.random.default_rng(seed)
    t = perf_counter()
    encode, decode = (
        (intensity_coords, intensity_decode)
        if coordinates is None
        else (coordinates.encode, coordinates.decode)
    )
    raw, _ = encode(s, None, prior)
    trans = Triangular(raw)
    pilot, _ = trans.transform(raw)
    for stage, count in enumerate((2000, 4 * (n + 1))):
        props, weights = mixture(pilot, seed + stage)
        choice = rng.choice(len(props), size=count, p=weights)
        z = np.empty((count, 9))
        for i, prop in enumerate(props):
            ix = choice == i
            if ix.any():
                z[ix] = prop.rvs(ix.sum(), rng)
        q = logsumexp([np.log(w) + p.logpdf(z) for w, p in zip(weights, props)], axis=0)
        raw = trans.transform(z, inverse=True)
        v = decode(s, None, raw)
        lr = orbit(s.row, v)[0]
        lo, hi = s.raw.transit.density_bounds
        ok = (v > s.raw.lo).all(1) & (v < s.raw.hi).all(1) & (lr > lo) & (lr < hi)
        ix = np.flatnonzero(ok)
        _, j1 = encode(s, None, v[ix])
        _, j2 = trans.transform(raw[ix])
        r = np.full(count, -np.inf)
        for i, jac in zip(ix, j1 + j2):
            try:
                r[i] = (
                    s.loglike(v[i], y)
                    - 0.5 * np.sum((v[i, 5:7] / s.eclipse_scale) ** 2)
                    - jac
                    - q[i]
                )
            except ValueError:
                pass
        if stage == 0:
            p = np.exp(r - logsumexp(r))
            pilot = np.r_[pilot[::2], z[rng.choice(len(z), size=3500, p=p)]]
    chains = []
    accept = []
    for vv, rat in zip(v.reshape(4, -1, 9), r.reshape(4, -1)):
        cur = np.flatnonzero(np.isfinite(rat))[0]
        ids = []
        for j, u in enumerate(np.log(rng.random(n)), 1):
            if u < rat[j] - rat[cur]:
                cur = j
            ids.append(cur)
        chains.append(vv[ids[n // 6 :]])
        accept.append(len(set(ids)) / n)
    chain = np.array(chains)
    p = physical_samples(s.row, chain.reshape(-1, 9)).reshape(chain.shape)
    rh, ess = diagnostics(p)
    tag += f"_transport{n}"
    np.savez_compressed(directory / (tag + ".npz"), chain=chain)
    save_json(
        directory / (tag + ".json"),
        dict(
            seed=seed,
            n=n,
            rhat=rh,
            ess=ess,
            accept=accept,
            pilots=pilot_names,
            passed=bool(max(rh) <= 1.01 and min(ess) >= 400),
            seconds=perf_counter() - t,
        ),
    )
    print(tag, round(max(rh), 4), int(min(ess)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("rep")
    a.add_argument("cases", nargs="+")
    a.add_argument("--steps", type=int, default=5000)
    args = a.parse_args()
    cases = json.loads((OUT / "cases.json").read_text())
    for case in args.cases:
        run(args.rep, cases.get(case, case), args.steps)
