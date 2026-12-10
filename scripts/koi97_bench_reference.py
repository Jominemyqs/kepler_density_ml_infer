"""Exact independent-proposal MH, with optional pilot-informed multivariate t proposal."""

import argparse
from time import perf_counter
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logsumexp
from koi97_ablate import Proposal, diagnostics
from koi97_expanded import orbit, physical_samples, save_json
from koi97_expanded_flow import Posterior
from koi97_expanded_mh import logproposal
from koi97_projection import Projection, OUT


def observations(s, case):
    if case == "real" or s.rep == "full":
        return s.real
    name, idx = ("test", 0) if case == "legacy" else ("independent", int(case))
    return np.load(OUT / (name + ".npz"))["y"][idx, int(s.rep == "R1")]


def cases(s):
    data = np.load(OUT / "independent.npz")
    v = data["v"]
    p = physical_samples(s.row, v)
    e = np.hypot(p[:, 5], p[:, 6])
    signal = np.array(
        [np.linalg.norm((1 - s.fast_curve(c)) / s.err) for c in data["center"]]
    )
    ranks = np.argsort(e)
    return dict(
        real="real",
        legacy="legacy",
        typical=str(ranks[len(v) // 2]),
        high_e1=str(ranks[-8]),
        high_e2=str(ranks[-18]),
        low_snr=str(np.argsort(signal)[5]),
        high_b=str(np.argsort(v[:, 1])[-5]),
        density_edge=str(np.argsort(p[:, 0])[3]),
    )


def run(s, case, n, refine=False):
    t = perf_counter()
    tag = f"chain_{s.rep}_{case}"
    seed = 82100 + sum(map(ord, tag)) + 1000 * int(refine)
    rng = np.random.default_rng(seed)
    y = observations(s, case)
    emb = s.embed(y)
    if not refine:
        proposal = Posterior(s, "Bevent", "matched")
        draws, _ = proposal.sample(emb, 4 * (n + 1), seed, y)
        logq = logproposal(proposal, emb, draws, y)
    else:
        prev = np.load(OUT / (tag + ".npz"))["chain"].reshape(-1, 9)
        cov = np.cov(prev.T)
        white = np.linalg.solve(np.linalg.cholesky(cov), (prev - prev.mean(0)).T).T
        _, group = kmeans2(white, 6, minit="++", iter=30, seed=seed)
        props = [Proposal(prev.mean(0), cov, 5)]
        weights = [0.15]
        for i in range(6):
            sel = prev[group == i]
            if len(sel) > 10:
                props.append(Proposal(sel.mean(0), np.cov(sel.T) + 0.04 * cov, 6))
                weights.append(0.85 * len(sel) / len(prev))
        weights = np.array(weights) / sum(weights)
        draws = np.empty((4 * (n + 1), 9))
        sel = rng.choice(len(props), size=len(draws), p=weights)
        for i, prop in enumerate(props):
            draws[sel == i] = prop.rvs(sum(sel == i), rng)
        logq = logsumexp(
            [np.log(w) + p.logpdf(draws) for w, p in zip(weights, props)], axis=0
        )
    rho = orbit(s.row, draws)[0]
    good = (
        (draws > s.raw.lo).all(1)
        & (draws < s.raw.hi).all(1)
        & (rho >= 2.1)
        & (rho <= 3.4)
    )
    lp = np.full(len(draws), -np.inf)
    for j in np.flatnonzero(good):
        lp[j] = s.loglike(draws[j], y) - 0.5 * (draws[j, 5:7] ** 2).sum()
    chains = []
    acc = []
    for d, r in zip(draws.reshape(4, -1, 9), (lp - logq).reshape(4, -1)):
        ix = np.flatnonzero(np.isfinite(r))[0]
        ids = []
        for j, u in enumerate(np.log(rng.random(n)), 1):
            if u < r[j] - r[ix]:
                ix = j
            ids.append(ix)
        chains.append(d[ids[n // 6 :]])
        acc.append(len(set(ids)) / n)
    chain = np.array(chains)
    phys = physical_samples(s.row, chain.reshape(-1, 9)).reshape(chain.shape)
    rh, ess = diagnostics(phys)
    tag += "_refined" if refine else ""
    np.savez_compressed(OUT / (tag + ".npz"), chain=chain)
    save_json(
        OUT / (tag + ".json"),
        dict(rhat=rh, ess=ess, accept=acc, seconds=perf_counter() - t, seed=seed, n=n),
    )
    print(tag, round(max(rh), 4), int(min(ess)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("rep", choices=["R0", "R1", "full"])
    a.add_argument("which", nargs="*", default=[])
    a.add_argument("--steps", type=int, default=1200)
    a.add_argument("--refine", action="store_true")
    args = a.parse_args()
    s = Projection("R1" if args.rep == "full" else args.rep)
    suite = cases(s)
    save_json(OUT / "cases.json", suite)
    for case in args.which or suite.keys():
        case = suite.get(case, case)
        if args.rep == "full":
            from koi97_bench_full import FullWindow

            s = FullWindow(case)
        run(s, case, args.steps, args.refine)
