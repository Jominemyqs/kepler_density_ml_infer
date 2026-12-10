"""Refine slow-mixing comparisons using a frozen mixture fitted to two pilot chains."""

import argparse
from time import perf_counter

import numpy as np
from koi97_ablate import Proposal, diagnostics
from koi97_expanded import OUT, Experiment, orbit, save_json
from scipy.cluster.vq import kmeans2
from scipy.special import logsumexp


def run(which, key, n):
    s = Experiment()
    y = s.real if which == "real" else np.load(OUT / "test.npz")["y"][int(which), 1]
    start = perf_counter()
    name = which + "_" + key
    seed = 61200 + sum(map(ord, name))
    rng = np.random.default_rng(seed)
    old = np.concatenate(
        [
            np.load(OUT / (k + "_" + name + "_chain.npz"))["chain"][:, :, :-1].reshape(
                -1, 9
            )[::2]
            for k in ["ref", "mh"]
        ]
    )
    cov = np.cov(old.T)
    center = old.mean(0)
    white = np.linalg.solve(np.linalg.cholesky(cov), (old - center).T).T
    _, idx = kmeans2(white, 6, minit="++", iter=30, seed=seed)
    props = [Proposal(center, cov, 5)]
    weights = [0.15]
    for j in range(6):
        chosen = old[idx == j]
        props.append(Proposal(chosen.mean(0), np.cov(chosen.T) + 0.025 * cov, 7))
        weights.append(0.85 * len(chosen) / len(old))

    def logq(v):
        return logsumexp(
            [np.log(w) + p.logpdf(v) for w, p in zip(weights, props)], axis=0
        )

    draws = np.empty((4 * n, 9))
    choice = rng.choice(len(props), size=len(draws), p=weights)
    for j, p in enumerate(props):
        draws[choice == j] = p.rvs((choice == j).sum(), rng)

    def lp(v):
        if not ((v > s.raw.lo) & (v < s.raw.hi)).all():
            return -np.inf
        try:
            return s.loglike(v, y, key == "Bevent") - 0.5 * np.sum(v[5:7] ** 2)
        except ValueError:
            return -np.inf

    ratios = (np.array([lp(v) for v in draws]) - logq(draws)).reshape(4, n)
    chain = []
    accept = []
    for vs, rs in zip(draws.reshape(4, n, 9), ratios):
        state = old[rng.integers(len(old))]
        current = lp(state) - logq(state)
        history = []
        count = 0
        for v, r in zip(vs, rs):
            if np.log(rng.random()) < r - current:
                state = v
                current = r
                count += 1
            history.append(state)
        chain.append(history[n // 6 :])
        accept.append(count / n)
    chain = np.array(chain)
    rho = 10 ** orbit(s.row, chain)[0]
    chain = np.concatenate([chain, rho[..., None]], axis=-1)
    rh, ess = diagnostics(chain)
    np.savez_compressed(
        OUT / ("refined_" + name + "_chain.npz"),
        chain=chain,
        columns=s.raw.names + ["rho_kg_m3"],
    )
    save_json(
        OUT / ("refined_" + name + ".json"),
        {
            "seed": seed,
            "nsteps": n,
            "accept": accept,
            "rhat": rh,
            "ess": ess,
            "seconds": perf_counter() - start,
        },
    )
    print(name, max(rh), min(ess), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("key")
    p.add_argument("--steps", type=int, default=2400)
    a = p.parse_args()
    run(a.case, a.key, a.steps)
