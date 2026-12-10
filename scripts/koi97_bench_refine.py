"""Frozen t-mixture proposals in bounded coordinates; exact MH target, independent chains."""

import argparse
import json
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from scipy.cluster.vq import kmeans2
from koi97_ablate import Proposal, diagnostics
from koi97_bench_neural import encode, decode, precondition, sd_cdf
from koi97_bench_reference import observations
from koi97_expanded import orbit, physical_samples, save_json
from koi97_projection import Projection, OUT


def coords(s, emb, v):
    z, j = encode(s, emb[0], precondition(*emb[:2]), sd_cdf(emb[3], True), v)
    lr = orbit(s.row, v)[0]
    j += np.log(10**lr * np.log(10)) + v[:, 8]
    for col, key in ((5, "ECOSW"), (6, "ESINW")):
        j += np.log(
            np.where(v[:, col] >= 0, abs(s.row[key + "_EUP"]), abs(s.row[key + "_ELO"]))
        )
    return z, j


def intensity_coords(s, emb, v):
    b, r = v[:, 1], v[:, 2]
    u = 2 * np.sqrt(v[:, 3]) * v[:, 4]
    w = np.sqrt(v[:, 3]) - u
    norm = 1 - u / 3 - w / 6
    z = np.c_[
        b * b,
        v[:, 0] - 1.5 * np.log10(1 - b * b),
        np.log(r),
        u / norm,
        w / norm,
        v[:, 5:7],
        v[:, 7] + orbit(s.row, v)[3],
        v[:, 8],
    ]
    return z, np.log(2 * b / r) - 3 * np.log(norm)


def intensity_decode(s, emb, z):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        denom = 1 + z[:, 3] / 3 + z[:, 4] / 6
        u, w = z[:, 3] / denom, z[:, 4] / denom
        root = u + w
        v = np.c_[
            z[:, 1] + 1.5 * np.log10(1 - z[:, 0]),
            np.sqrt(z[:, 0]),
            np.exp(z[:, 2]),
            root**2,
            u / (2 * root),
            z[:, 5:],
        ]
        v[:, 7] -= orbit(s.row, v)[3]
        v[(root <= 0) | (denom <= 0)] = np.nan
    return v


def mixture(z, seed, intensity=False):
    cov = np.cov(z.T)
    cov += 1e-6 * (np.diag(np.diag(cov)) if intensity else np.eye(z.shape[1]))
    white = np.linalg.solve(np.linalg.cholesky(cov), (z - z.mean(0)).T).T
    _, idx = kmeans2(white, 4, minit="++", iter=30, seed=seed)
    props = [Proposal(z.mean(0), cov * 1.1, 7)]
    weights = [0.4]
    for i in range(4):
        subset = z[idx == i]
        if len(subset) > 10:
            props.append(Proposal(subset.mean(0), np.cov(subset.T) + 0.10 * cov, 8))
            weights.append(0.6 * len(subset) / len(z))
    return props, np.array(weights) / sum(weights)


def refine(rep, case, n, intensity=False):
    forward, inverse = (
        (intensity_coords, intensity_decode) if intensity else (coords, decode)
    )
    start = perf_counter()
    if rep == "full":
        from koi97_bench_full import FullWindow

        s = FullWindow(case)
    else:
        s = Projection(rep)
    y = observations(s, case)
    emb = s.embed(y)
    tag = f"chain_{rep}_{case}"
    seed = 520011 + sum(map(ord, tag)) + (0 if n == 2200 else n)
    rng = np.random.default_rng(seed)
    earlier = sorted(
        (f for f in OUT.glob(tag + "_z*.npz") if int(f.stem.rsplit("z", 1)[1]) < n),
        key=lambda f: int(f.stem.rsplit("z", 1)[1]),
    )
    source = earlier[-1] if earlier else OUT / (tag + ".npz")
    pilot = np.load(source)["chain"].reshape(-1, 9)
    z, _ = forward(s, emb, pilot)
    # All auxiliary observations inform proposal geometry only. The target is unchanged.
    if n != 2200:
        donor = OUT / f"chain_R0_{case}_z2200.npz"
        if not donor.exists():
            donor = OUT / f"R0_MDN_{case}.npz"
        with np.load(donor) as d:
            aux = d[d.files[0]].reshape(-1, 9).copy()
        aux[:, 8] = rng.choice(pilot[:, 8], size=len(aux))
        subset = aux[rng.choice(len(aux), len(z) // 2)]
        za, _ = forward(s, emb, subset)
        z = np.r_[z, za]
    # Separate, discarded adaptive importance pass before production.
    for phase, size in enumerate((1000, 4 * (n + 1))):
        props, weights = mixture(z, seed + phase, intensity)
        choice = rng.choice(len(props), p=weights, size=size)
        cand = np.empty((size, 9))
        for i, prop in enumerate(props):
            group = choice == i
            if group.any():
                cand[group] = prop.rvs(group.sum(), rng)
        q = logsumexp(
            [np.log(w) + p.logpdf(cand) for w, p in zip(weights, props)], axis=0
        )
        vv = inverse(s, emb, cand)
        # Exclude machine-rounded boundary points in the otherwise open support.
        lr = orbit(s.row, vv)[0]
        ok = (vv > s.raw.lo).all(1) & (vv < s.raw.hi).all(1) & (lr > 2.1) & (lr < 3.4)
        ids = np.flatnonzero(ok)
        with np.errstate(divide="ignore", invalid="ignore"):
            _, j = forward(s, emb, vv[ids])
        r = np.full(size, -np.inf)
        for index, jac in zip(ids, j):
            if np.isfinite(jac):
                v = vv[index]
                r[index] = s.loglike(v, y) - 0.5 * (v[5:7] ** 2).sum() - jac - q[index]
        if phase == 0:
            w = np.exp(r - logsumexp(r))
            z = np.r_[z[::4], cand[rng.choice(size, 2000, p=w)]]
    chains = []
    accept = []
    for d, ratio in zip(vv.reshape(4, n + 1, 9), r.reshape(4, n + 1)):
        cur = np.flatnonzero(np.isfinite(ratio))[0]
        ids = []
        for index, u in enumerate(np.log(rng.random(n)), 1):
            if u < ratio[index] - ratio[cur]:
                cur = index
            ids.append(cur)
        chains.append(d[ids[n // 6 :]])
        accept.append(len(set(ids)) / n)
    chain = np.array(chains)
    p = physical_samples(s.row, chain.reshape(-1, 9)).reshape(chain.shape)
    rh, ess = diagnostics(p)
    tag += f"_z{n}"
    np.savez_compressed(OUT / (tag + ".npz"), chain=chain)
    save_json(
        OUT / (tag + ".json"),
        dict(
            seed=seed,
            pilot=source.name,
            proposal_coordinates="intensity" if intensity else "bounded",
            rhat=rh,
            ess=ess,
            accept=accept,
            n=n,
            seconds=perf_counter() - start,
        ),
    )
    print(tag, round(max(rh), 4), int(min(ess)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("rep")
    a.add_argument("cases", nargs="+")
    a.add_argument("--steps", type=int, default=2200)
    a.add_argument("--intensity", action="store_true")
    args = a.parse_args()
    suite = json.loads((OUT / "cases.json").read_text())
    for case in args.cases:
        refine(args.rep, suite.get(case, case), args.steps, args.intensity)
