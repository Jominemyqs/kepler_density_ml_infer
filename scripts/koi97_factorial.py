"""Frozen geometry-by-density design and nested training budgets for KOI-97.01."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from koi97_bench_neural import (
    decode,
    encode,
    features,
    fit,
    make_model,
    precondition,
    sd_cdf,
)
from koi97_expanded import orbit, save_json
from koi97_ridge import ARCHS, event_cdf, experiment
from koi97_ridge import OUT as OLD
from koi97_ridge import load as archived
from koi97_robust import extract
from scipy.optimize import brentq

OUT = OLD.parent / "koi97_factorial"
OUT.mkdir(exist_ok=True)
GROUPS = ("NI", "NB", "GI", "GB")
SEEDS = (17291, 52093)
BUDGETS = (2048, 4096, 8160)
BLOCKS = 16
PRIMARY_REFS = [f"{g}{i:02d}" for i in (0, 1) for g in GROUPS]
REFS = PRIMARY_REFS + [f"{g}{i:02d}" for i in (6, 7) for g in GROUPS]
KEYS = ("v", "y", "c", "L", "cdf", "event", "x")


def freeze():
    cfg = {
        "target": "KOI-97.01",
        "observation": "P2 safe R1 ±0.34 d, 98 SC events, three-start winner",
        "transform": "joint (q2 first plus event dispersion CDF) for all budget comparisons",
        "train_prefix": "Reuse both independent archived 2048 sets; independent 6112 continuations. Each budget is nested within realization.",
        "budgets": BUDGETS,
        "optimizer_seeds": SEEDS,
        "validation": "shared archived 192; existing early stopping, architecture variant 1",
        "blind": 384,
        "seeds": {
            "extra1": 342811,
            "extra2": 342812,
            "blind": 342813,
            "blocks": 342814,
        },
        "blocks": BLOCKS,
        "references": PRIMARY_REFS,
        "sides": "even blocks low, odd high",
        "geometry": "NI/NB b uniform [.25,.72]; GI/GB b=1-alpha*r, alpha uniform [.55,.90]; radius solves common SNR",
        "densities": "interior U(2.45,3.05); boundary distance U(.005,.035) dex to low/high bound",
        "matching": "shared eclipse residuals, epoch, q1,q2,s_d and sampling. Common SNR chosen log-uniform in overlapping achievable noiseless formal-cadence matched-filter SNR ranges. Independent noise.",
        "gate": "reference max rank split Rhat <= 1.01 and min integrated-time ESS >= 400; NPE 9D whitened SW <= split floor+.20, abs rho,b median shifts <= .30 reference 68% halfwidth",
        "is_screen": "raw weights; each half ESS>=30 and max weight<=.10; full ESS>=100, raw GPD k<.7, no unresolved numerical ratios; both half estimates must reproduce reference gate to call allocation correctable",
        "overlap": "event defined by exact native log posterior above MCMC median; zero hits indicative of finite-budget undercoverage. Also fraction of reference pilot log-ratios above maximum proposal ratio",
        "flag": "observation-only fit b+r>=.98 OR 256-draw exact-weight ESS<20 OR max weight>.20; assess on first realization/first seed 8160 for both models",
        "UQ": "equal-tail 50/68/90/95%; rank of truth joint log q physical relative to draws and joint Mahalanobis rank on independent draws; Wilson per model; paired bootstrap over observations/blocks",
        "decision": "No deployment for any stratum without passing all matched primary configurations on both test blocks, explaining support errors and adequate unconditional calibration. Two references/cell are exploratory.",
        "importance": "six old observations, archived train1 optimizer17291, both architectures base and joint; 2048 new draws in two independent batches; reference only if separately qualified",
        "references_protocol": "four chains; exact delayed acceptance 2400/3200 steps, then discarded pilots for exact transport at 4800 and 9600 as needed. Exclude unconverged cases.",
    }
    p = OUT / "design.json"
    if p.exists():
        assert json.loads(p.read_text()) == json.loads(json.dumps(cfg))
    else:
        save_json(p, cfg)


def record(s, v, y):
    _, emb, _, _ = extract(s, y)
    c, L, _, cdf = emb
    return dict(zip(KEYS, (v, y, c, L, cdf, event_cdf(s, y, c), features(s, y, emb))))


def stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def shard(key, a, b):
    assert (OUT / "design.json").exists()
    seed = {"extra1": 342811, "extra2": 342812, "blind": 342813}[key]
    p = OUT / f"{key}_{a}_{b}.npz"
    if p.with_suffix(".json").exists():
        return
    s = experiment()
    rows = []
    t = perf_counter()
    for i in range(a, b):
        rng = np.random.default_rng([seed, i])
        v = s.prior(rng)
        rows.append(record(s, v, s.simulate_pair(v, rng)[1]))
    np.savez_compressed(p, **stack(rows))
    save_json(
        p.with_suffix(".json"), {"start": a, "end": b, "seconds": perf_counter() - t}
    )


def block(s, index):
    rng = np.random.default_rng([342814, index])
    for attempt in range(100):
        v = s.prior(rng)
        rho = orbit(s.row, v)[0]
        d = rng.uniform(0.005, 0.035)
        densities = [rng.uniform(2.45, 3.05), 2.1 + d if index % 2 == 0 else 3.4 - d]
        impact = rng.uniform(0.25, 0.72)
        alpha = rng.uniform(0.55, 0.90)

        def param(
            group, r, v=v, densities=densities, rho=rho, alpha=alpha, impact=impact
        ):
            p = v.copy()
            p[0] += densities[int(group[1] == "B")] - rho
            p[1] = 1 - alpha * r if group[0] == "G" else impact
            p[2] = r
            return p

        def snr(group, r):
            p = param(group, r)
            if np.any(p <= s.raw.lo) or np.any(p >= s.raw.hi):
                raise ValueError("box")
            return np.linalg.norm((1 - s.mean_curve(p)) / s.s)

        bounds = {
            g: (max(0.02501, 0.02001 / alpha) if g[0] == "G" else 0.02501, 0.17999)
            for g in GROUPS
        }
        try:
            low = max(snr(g, bounds[g][0]) for g in GROUPS) * 1.02
            high = min(snr(g, bounds[g][1]) for g in GROUPS) / 1.02
        except ValueError:
            continue
        if high <= low:
            continue
        target = np.exp(rng.uniform(np.log(low), np.log(high)))
        result = []
        for group in GROUPS:
            r = brentq(
                lambda x, group=group, target=target: snr(group, x) - target,
                *bounds[group],
                xtol=1e-11,
            )
            p = param(group, r)
            y = s.simulate_pair(p, rng)[1]
            result.append(
                dict(
                    **record(s, p, y),
                    snr=snr(group, r),
                    block=index,
                    case=f"{group}{index:02d}",
                    group=group,
                )
            )
        return result
    raise ValueError("no overlap in SNR")


def geometry():
    assert (OUT / "design.json").exists()
    s = experiment()
    for i in range(BLOCKS):
        path = OUT / f"block{i:02d}.npz"
        if path.exists():
            continue
        data = stack(block(s, i))
        for name, v, y in zip(data["case"], data["v"], data["y"]):
            np.savez(OUT / f"{name}.npz", v=v, y=y)
        np.savez_compressed(path, **data)


def concat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def loadset(key):
    if key == "geometry":
        paths = [OUT / f"block{i:02d}.npz" for i in range(BLOCKS)]
    else:
        paths = sorted(
            OUT.glob(key + "_*.npz"), key=lambda p: int(p.stem.split("_")[1])
        )
        end = 0
        for p in paths:
            left, right = map(int, p.stem.split("_")[1:])
            assert left == end
            end = right
        assert end == (384 if key == "blind" else 6112), (key, end)
    parts = []
    for p in paths:
        with np.load(p) as f:
            parts.append(dict(f))
    return concat(parts)


def checkpoint(arch, rep, n, seed):
    if n == 2048 and seed == SEEDS[0]:
        return OLD / f"R1_{arch}_1_train{rep}_joint.pt"
    return OUT / f"R1_{arch}_1_t{rep}_{n}_{seed}.pt"


def model(arch, rep, n, seed):
    m = make_model(arch, 1)
    m.load_state_dict(torch.load(checkpoint(arch, rep, n, seed), weights_only=True))
    return m.eval()


def tensors(s, d):
    z, j = encode(
        s,
        d["c"],
        precondition(d["c"], d["L"]),
        sd_cdf(d["event"], True),
        d["v"],
        True,
        ridge=True,
    )
    if not (np.isfinite(z).all() and np.isfinite(j).all()):
        raise ValueError("training transform")
    return [torch.tensor(t, dtype=torch.float32) for t in (d["x"], z, j)]


def train(rep):
    s = experiment()
    tr = tensors(s, concat([archived(f"train{rep}"), loadset(f"extra{rep}")]))
    va = tensors(s, archived("validation"))
    for n in BUDGETS:
        for seed in SEEDS:
            for arch in ARCHS:
                if checkpoint(arch, rep, n, seed).with_suffix(".json").exists():
                    continue
                fit(
                    s,
                    arch,
                    1,
                    [t[:n] for t in tr],
                    va,
                    suffix=f"_t{rep}_{n}_{seed}",
                    seed=seed,
                    output=OUT,
                )


@torch.no_grad()
def draws(s, m, obs, n, seed, mode="joint"):
    torch.manual_seed(seed)
    raw = m(torch.tensor(obs["x"], dtype=torch.float32)).sample((n,)).double().numpy()
    cdf = obs["event"] if mode == "joint" else obs["cdf"]
    return decode(s, (obs["c"], obs["L"], None, cdf), raw, True, ridge=mode != "base")


def item(d, i):
    return {k: v[i] for k, v in d.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["freeze", "shard", "geometry", "train"])
    p.add_argument("args", nargs="*")
    args = p.parse_args()
    if args.task == "freeze":
        freeze()
    if args.task == "shard":
        shard(args.args[0], *map(int, args.args[1:]))
    if args.task == "geometry":
        geometry()
    if args.task == "train":
        train(int(args.args[0]))
