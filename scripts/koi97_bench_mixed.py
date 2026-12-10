"""Fixed-kernel production chains combining independent and local moves in bounded coordinates."""

import argparse
import json
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from koi97_ablate import diagnostics
from koi97_bench_neural import decode
from koi97_bench_reference import observations
from koi97_bench_refine import coords, mixture
from koi97_expanded import physical_samples, save_json
from koi97_projection import Projection, OUT


def run(rep, case, n):
    start = perf_counter()
    tag = f"chain_{rep}_{case}"
    s = Projection(rep)
    y = observations(s, case)
    emb = s.embed(y)
    seed = 683800 + sum(map(ord, tag)) + n
    rng = np.random.default_rng(seed)
    # Freeze the proposal using samples from the discarded independence pilots.
    files = [OUT / (tag + f"_z{t}.npz") for t in (1700, 3600)]
    later = sorted(
        OUT.glob(tag + "_mixed*.npz"), key=lambda f: int(f.stem.rsplit("mixed", 1)[1])
    )
    files += [p for p in later if int(p.stem.rsplit("mixed", 1)[1]) < n]
    pilot = np.concatenate([np.load(p)["chain"].reshape(-1, 9)[::3] for p in files])
    z, _ = coords(s, emb, pilot)
    props, weights = mixture(z, seed)

    def logq(x):
        return logsumexp(
            [np.log(w) + p.logpdf(x) for w, p in zip(weights, props)], axis=0
        )

    def target(points):
        v = decode(s, emb, points)
        with np.errstate(invalid="ignore", divide="ignore"):
            _, j = coords(s, emb, v)
        lp = np.full(len(v), -np.inf)
        for i, p in enumerate(v):
            if np.isfinite(j[i]) and ((p > s.raw.lo) & (p < s.raw.hi)).all():
                try:
                    lp[i] = s.loglike(p, y) - 0.5 * np.sum(p[5:7] ** 2) - j[i]
                except ValueError:
                    pass
        return v, lp

    idx = rng.choice(len(z), 4, replace=False)
    current = z[idx].copy()
    v, lp = target(current)
    # Pre-generate state-independent randomness. Each production chain has its own stream.
    independence = rng.random((n, 4)) < 0.35
    jumps = z[rng.integers(len(z), size=(n, 4))] - z[rng.integers(len(z), size=(n, 4))]
    jumps *= rng.choice([0.20, 0.50, 0.85], size=(n, 4, 1), p=[0.20, 0.55, 0.25])
    chol = np.linalg.cholesky(np.cov(z.T) + 1e-7 * np.eye(9))
    jumps += 0.05 * (rng.normal(size=(n, 4, 9)) @ chol.T)
    pool = np.empty((n, 4, 9))
    group = rng.choice(len(props), size=(n, 4), p=weights)
    for i, p in enumerate(props):
        sel = group == i
        pool[sel] = p.rvs(sel.sum(), rng)
    qpool = logq(pool.reshape(-1, 9)).reshape(n, 4)
    curq = logq(current)
    chain = np.empty((4, n, 9))
    accepts = np.zeros(4)
    for t in range(n):
        indep = independence[t]
        cand = np.where(indep[:, None], pool[t], current + jumps[t])
        vv, new = target(cand)
        ratio = new - lp + np.where(indep, curq - qpool[t], 0)
        accepted = np.log(rng.random(4)) < ratio
        if accepted.any():
            current[accepted], v[accepted], lp[accepted] = (
                cand[accepted],
                vv[accepted],
                new[accepted],
            )
            curq = np.atleast_1d(logq(current))
            accepts += accepted
        chain[:, t] = v
    chain = chain[:, n // 5 :]
    phys = physical_samples(s.row, chain.reshape(-1, 9)).reshape(chain.shape)
    rh, ess = diagnostics(phys)
    tag += f"_mixed{n}"
    np.savez_compressed(OUT / (tag + ".npz"), chain=chain)
    save_json(
        OUT / (tag + ".json"),
        dict(
            seed=seed,
            n=n,
            seconds=perf_counter() - start,
            rhat=rh,
            ess=ess,
            accept=accepts / n,
            pilots=[p.name for p in files],
        ),
    )
    print(tag, round(max(rh), 4), int(min(ess)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("rep")
    a.add_argument("cases", nargs="+")
    a.add_argument("--steps", type=int, default=4500)
    args = a.parse_args()
    cases = json.loads((OUT / "cases.json").read_text())
    for case in args.cases:
        run(args.rep, cases.get(case, case), args.steps)
