"""Exact R1 independent MH in physical support, with discarded proposal adaptation."""

import argparse
import json
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from koi97_ablate import diagnostics
from koi97_bench_neural import encode, decode, precondition, sd_cdf
from koi97_bench_refine import mixture
from koi97_bench_transport import Triangular
from koi97_expanded import orbit, physical_samples, save_json
from koi97_workstream_a import OUT, CASES, SEEDS, Projection, suffix


def internal_jac(s, emb, v):
    z, j = encode(s, emb[0], precondition(*emb[:2]), sd_cdf(emb[-1], True), v, True)
    rho, h, k, _ = orbit(s.row, v)
    j += np.log(10**rho * np.log(10)) + v[:, 8]
    for col, key in ((5, "ECOSW"), (6, "ESINW")):
        j += np.log(
            np.where(v[:, col] >= 0, abs(s.row[key + "_EUP"]), abs(s.row[key + "_ELO"]))
        )
    return z, j


def run(s, name, steps, previous=None):
    st = perf_counter()
    y = np.load(OUT / (name + ".npz"))["y"]
    emb = s.embed(y)
    seed = 31823 + 1009 * CASES.index(name) + steps
    rng = np.random.default_rng(seed)
    # Initial proposals depend only on the observation. No injected parameters enter MH.
    with np.load(OUT / (name + "_neural.npz")) as d:
        pilot = np.concatenate(
            [d[arch + suffix(True, SEEDS[0])][::4] for arch in ("MDN", "NSF")]
        )
    if previous:
        chain = np.load(OUT / f"{name}_ref{previous}.npz")["v"]
        pilot = np.concatenate([pilot[::4], chain.reshape(-1, 9)[::2]])
    z, _ = internal_jac(s, emb, pilot)
    z = z[np.isfinite(z).all(1)]
    pilot_stats = []
    for stage, n in enumerate([1100, 1500, 4 * (steps + 1)]):
        # Fixed triangular transport removes residual curvature before the t mixture.
        transport = Triangular(z)
        standardized, _ = transport.transform(z)
        props, weights = mixture(standardized, seed + stage)
        choose = rng.choice(len(props), size=n, p=weights)
        u = np.empty((n, 9))
        for i, prop in enumerate(props):
            mask = choose == i
            if mask.any():
                u[mask] = prop.rvs(mask.sum(), rng)
        q = logsumexp([np.log(w) + p.logpdf(u) for w, p in zip(weights, props)], axis=0)
        cand = transport.transform(u, inverse=True)
        with np.errstate(all="ignore"):
            vv = decode(s, emb, cand, True)
            lr = orbit(s.row, vv)[0]
            ok = (
                (vv > s.raw.lo).all(1)
                & (vv < s.raw.hi).all(1)
                & (lr > 2.1)
                & (lr < 3.4)
            )
            ix = np.flatnonzero(ok)
            back, j1 = internal_jac(s, emb, vv[ix])
            _, j2 = transport.transform(cand[ix])
        ratios = np.full(n, -np.inf)
        for i, j, err in zip(ix, j1 + j2, np.max(np.abs(back - cand[ix]), axis=1)):
            if np.isfinite(j) and err < 1e-4:
                v = vv[i]
                ratios[i] = s.loglike(v, y) - 0.5 * np.sum(v[5:7] ** 2) - j - q[i]
        if stage < 2:
            w = np.exp(ratios - logsumexp(ratios))
            pilot_stats.append(float(1 / (w @ w)))
            z = np.concatenate([z[::4], cand[rng.choice(n, size=3000, p=w)]])
    chains = []
    accept = []
    for v, r in zip(vv.reshape(4, -1, 9), ratios.reshape(4, -1)):
        current = np.flatnonzero(np.isfinite(r))[0]
        ids = []
        for i, uniform in enumerate(np.log(rng.random(steps)), 1):
            if uniform < r[i] - r[current]:
                current = i
            ids.append(current)
        chains.append(v[ids[steps // 5 :]])
        accept.append(len(set(ids)) / steps)
    chain = np.array(chains)
    phys = physical_samples(s.row, chain.reshape(-1, 9)).reshape(chain.shape)
    rh, ess = diagnostics(phys)
    name_out = f"{name}_ref{steps}"
    np.savez_compressed(OUT / (name_out + ".npz"), v=chain)
    info = dict(
        seed=seed,
        steps=steps,
        rhat=rh,
        ess=ess,
        accept=accept,
        pilot_ess=pilot_stats,
        max_chain_median_span=np.ptp(np.median(phys, axis=1), axis=0)
        / (
            (
                np.quantile(phys, 0.84, axis=(0, 1))
                - np.quantile(phys, 0.16, axis=(0, 1))
            )
            / 2
        ),
        seconds=perf_counter() - st,
        passed=bool(max(rh) <= 1.01 and min(ess) >= 400),
    )
    save_json(OUT / (name_out + ".json"), info)
    print(name, steps, max(rh), min(ess), flush=True)
    return info["passed"]


def main(names):
    s = Projection("R1")
    for name in names:
        prev = None
        for steps in (1800, 4800, 12000):
            path = OUT / f"{name}_ref{steps}.json"
            ok = (
                json.loads(path.read_text())["passed"]
                if path.exists()
                else run(s, name, steps, prev)
            )
            if ok:
                break
            prev = steps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="+", choices=CASES)
    main(p.parse_args().cases)
