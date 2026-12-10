"""Seed-crossed calibration, exact reference scores, and observation-only flag validation."""

import sys
from time import perf_counter

import numpy as np
import pandas as pd
from koi97_expanded import NAMES, physical_samples
from koi97_factorial import (
    BUDGETS,
    OUT,
    SEEDS,
    draws,
    experiment,
    item,
    loadset,
    model,
)
from koi97_factorial_importance import (
    ess,
    proposal_logp,
    ratios,
    supported,
    tail_index,
    weights,
)
from koi97_factorial_metrics import Reference, coordinates
from koi97_factorial_reference import qualified
from koi97_prior_audit import valid
from koi97_robust_evaluate import getchain, predictive


def tag(arch, rep, n, seed):
    return f"{arch}_t{rep}_{n}_{seed}"


def calibrate(arch, rep):
    s = experiment()
    sets = {k: loadset(k) for k in ("blind", "geometry")}
    for n in BUDGETS:
        for seed in SEEDS:
            label = tag(arch, rep, n, seed)
            dest = OUT / f"uq_{label}.csv.gz"
            if dest.exists():
                continue
            net = model(arch, rep, n, seed)
            rows = []
            joint = []
            saved = {}
            start = perf_counter()
            for split, data in sets.items():
                for i in range(len(data["v"])):
                    obs = item(data, i)
                    ns = 512 if split == "blind" else 1024
                    v = draws(
                        s,
                        net,
                        obs,
                        ns,
                        247300 + i + (10000 if split == "geometry" else 0),
                    )
                    truth = obs["v"]
                    group = str(obs.get("group", "prior"))
                    case = str(obs.get("case", f"test{i:03d}"))
                    if split == "geometry":
                        saved[case] = v
                    base = {
                        "arch": arch,
                        "rep": rep,
                        "n": n,
                        "seed": seed,
                        "split": split,
                        "case": case,
                        "group": group,
                        "block": int(obs.get("block", i)),
                        "observable_grazing": bool(sum(obs["c"][1:3]) >= 0.98),
                    }
                    p = physical_samples(s.row, v)
                    target = physical_samples(s.row, truth[None])[0]
                    ranks = (p < target).mean(0)
                    q = np.quantile(
                        p,
                        [0.025, 0.05, 0.16, 0.25, 0.5, 0.75, 0.84, 0.95, 0.975],
                        axis=0,
                    )
                    for j, k in enumerate(NAMES):
                        rows.append(
                            dict(
                                **base,
                                param=k,
                                truth=target[j],
                                rank=ranks[j],
                                median=q[4, j],
                                width68=q[6, j] - q[2, j],
                                error=q[4, j] - target[j],
                                **{
                                    f"hit{level}": bool(
                                        q[b, j] <= target[j] <= q[-1 - b, j]
                                    )
                                    for b, level in enumerate((95, 90, 68, 50))
                                },
                            )
                        )
                    lp = proposal_logp(s, net, obs, np.vstack([truth, v]), "joint")
                    finite = np.isfinite(lp[1:])
                    nbad = np.sum(~finite)
                    # HPD ranks bound the effect of rounded draws with undefined density.
                    rank_lo = (lp[1:][finite] > lp[0]).sum() / ns
                    rank_hi = rank_lo + nbad / ns
                    x = coordinates(p)
                    x0 = coordinates(target)
                    half = ns // 2
                    center = x[:half].mean(0)
                    scale = x[:half].std(0).clip(min=1e-14)
                    A = (x[:half] - center) / scale
                    L = np.linalg.cholesky(np.cov(A.T) + np.eye(9) * 1e-10)

                    def radial(pts, center=center, scale=scale, L=L):
                        return np.sum(
                            np.linalg.solve(L, ((pts - center) / scale).T) ** 2, axis=0
                        )

                    mass = np.mean(radial(x[half:]) < radial(x0))
                    if not np.isfinite(lp[0]):
                        raise ValueError("truth has invalid log density")
                    joint.append(
                        dict(
                            **base,
                            hpd_low=rank_lo,
                            hpd_high=rank_hi,
                            ellipsoid_rank=mass,
                            unresolved_q=int(nbad),
                            out_of_support=int((~supported(s, v)).sum()),
                            outside_tolerance=int((~valid(s, v)).sum()),
                            draws=ns,
                            nll=-lp[0],
                        )
                    )
            np.savez_compressed(OUT / f"post_{label}.npz", **saved)
            pd.DataFrame(joint).to_csv(OUT / f"jointuq_{label}.csv.gz", index=False)
            pd.DataFrame(rows).to_csv(dest, index=False)
            print(label, perf_counter() - start, flush=True)


def flags(arch):
    s = experiment()
    net = model(arch, 1, 8160, SEEDS[0])
    data = loadset("geometry")
    results = []
    for i in range(len(data["v"])):
        obs = item(data, i)
        v = draws(s, net, obs, 256, 480012 + i)
        lw, _, q = ratios(s, net, obs, v, "joint")
        w = weights(lw)
        high = sum(obs["c"][1:3]) >= 0.98
        bad = ess(w) < 20 or w.max() > 0.20
        results.append(
            {
                "case": str(obs["case"]),
                "group": str(obs["group"]),
                "arch": arch,
                "fit_b": obs["c"][1],
                "fit_r": obs["c"][2],
                "geometry_flag": high,
                "ess": ess(w),
                "max_weight": w.max(),
                "k": tail_index(lw),
                "undefined": int((~np.isfinite(q)).sum()),
                "weight_flag": bad,
                "flag": bool(high or bad),
            }
        )
    pd.DataFrame(results).to_csv(OUT / f"flags_{arch}.csv", index=False)


def region_mass(physical, prefix):
    x = physical.reshape(-1, 9)
    rho = np.log10(x[:, 0])
    return {
        prefix + "grazing_mass": np.mean(x[:, 1] + x[:, 2] > 1),
        prefix + "low_edge_mass": np.mean(rho < 2.14),
        prefix + "high_edge_mass": np.mean(rho > 3.36),
    }


def compare(name):
    f = qualified(name)
    if not f:
        return
    scores = OUT / f"comparison_{name}.csv"
    if scores.exists() and all(
        (OUT / f"{tag}_{name}.csv").exists() for tag in ("predictive", "ref_interval")
    ):
        cached = pd.read_csv(scores)
        if len(cached) == 24 and cached.ref.eq(f.name).all():
            return
    s = experiment()
    ch = getchain(f)
    if ch.shape[0] != 4 or not supported(s, ch.reshape(-1, 9)).all():
        raise ValueError(f"Reference chain shape or physical support: {name}")
    ref = Reference(s, ch)
    reference_mass = region_mass(ref.physical, "ref_")
    with np.load(OUT / f"block{name[2:]}.npz") as block:
        obs = item(block, list(block["case"]).index(name))
    rng = np.random.default_rng(782410)
    probes = np.concatenate(
        [chain[rng.choice(len(chain), 128, replace=False)] for chain in ch]
    )
    with np.load(OUT / f"{name}.npz") as d:
        y = d["y"]
    rows = []
    ppc = []
    cols = ["fold_obs", "event_obs", "fold_rep", "event_rep", "fold_tail", "event_tail"]

    def ppc_row(label, points):
        avg, rejected = predictive(s, y, points, report_rejected=True)
        return dict(case=name, model=label, rejected=rejected, **dict(zip(cols, avg)))

    ppc.append(ppc_row("MCMC", ch))
    for arch in ("MDN", "NSF"):
        for rep in (1, 2):
            for n in BUDGETS:
                for seed in SEEDS:
                    label = tag(arch, rep, n, seed)
                    with np.load(OUT / f"post_{label}.npz") as d:
                        v = d[name]
                    p = physical_samples(s.row, v)
                    score = ref.score(p)
                    ref_q = proposal_logp(
                        s, model(arch, rep, n, seed), obs, probes, "joint"
                    )
                    finite = np.isfinite(ref_q)
                    rows.append(
                        dict(
                            case=name,
                            group=name[:2],
                            block=int(name[2:]),
                            arch=arch,
                            rep=rep,
                            n=n,
                            seed=seed,
                            ref=f.name,
                            **reference_mass,
                            **region_mass(p, "net_"),
                            ref_cross_entropy=-ref_q.mean() if finite.all() else np.nan,
                            ref_undefined_q=int((~finite).sum()),
                            **score,
                        )
                    )
                    ppc.append(ppc_row(label, v))
    pd.DataFrame(rows).to_csv(OUT / f"comparison_{name}.csv", index=False)
    pd.DataFrame(ppc).to_csv(OUT / f"predictive_{name}.csv", index=False)
    q = np.quantile(
        ref.physical.reshape(-1, 9), [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
    )
    pd.DataFrame(
        q.T, columns=["p025", "p16", "median", "p84", "p975"], index=NAMES
    ).to_csv(OUT / f"ref_interval_{name}.csv")


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "flags":
        flags(sys.argv[2])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2])
