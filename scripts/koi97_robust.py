"""Frozen P2 geometry-feature comparison; all estimators see the same R1 observations."""

import argparse
import json
from time import perf_counter
import numpy as np
import torch
from koi97_prior_audit import OUT as OLD, design, records
from koi97_bench_neural import features, fit, make_model, decode
from koi97_expanded import physical_samples, save_json
from koi97_workstream_delayed import run
from koi97_prior_grazing import GrazingCoordinates

OUT = OLD.parent / "koi97_robust"
OUT.mkdir(exist_ok=True)
SEEDS = (17291, 52093)
MODES = ("single", "best", "branches")
CASES = ("normal", "grazing", "near", "lower", "upper", "shallow", "interior")
ARCHS = ("MDN", "NSF")


def freeze():
    cfg = dict(
        prior="P2 unchanged; P1 window trials separate",
        training="paired archived 2048 train/192 validation P2; no new training labels",
        seeds=SEEDS,
        starts=[0.52, 0.15, 0.95],
        branches="best and geometrically distinct alternative (|delta b|>.03, else no alternative); score log1p(delta chi2) and six scaled differences",
        blind_seed=610341,
        unselected=192,
        cases=CASES,
        methods=MODES,
        gate="joint SW <= independent-chain floor + 0.20 and density and b median errors <= 0.30 matched 68% half-width; all reference Rhat<=1.01 ESS>=400; unconditional coverage Wilson 95% includes nominal",
        windows="P1 geometry envelope rounded outward; common noisy raw events, fixed baseline orders",
        ppc="replicate vs observed fold chi-square and event projection scatter; same posterior draws",
        alternative_dataset="optional independent training realization; primary study pairs all inputs",
    )
    path = OUT / "frozen.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(cfg))
    else:
        save_json(path, cfg)


def extract(s, y):
    starts = (0.52, 0.15, 0.95)
    trials = [s.embed(y, b, True) for b in starts]
    best = min(range(len(trials)), key=lambda i: trials[i][1])
    emb, cost = trials[best]
    other = [p for p in trials if abs(p[0][0][1] - emb[0][1]) > 0.03]
    extra = np.zeros(8)
    if other:
        alt, altcost = min(other, key=lambda p: p[1])
        extra = np.r_[
            1.0,
            np.log1p(max(0, altcost - cost)),
            (alt[0] - emb[0]) / [0.4, 0.25, 0.02, 0.3, 0.3, 200],
        ]
    return (
        trials[0][0],
        emb,
        extra,
        np.array([[e[0][0], e[0][1], cost] for e, cost in trials]),
    )


def store_set(name, vs, ys, s):
    path = OUT / (name + ".npz")
    if path.exists():
        return
    start = perf_counter()
    rows = []
    for y in ys:
        single, best, extra, trials = extract(s, y)
        rows.append(
            (
                *single,
                features(s, y, single),
                *best,
                features(s, y, best),
                extra,
                trials,
            )
        )
    keys = "cs Ls ctxs cdfs xs cb Lb ctxb cdfb xb extra trials".split()
    np.savez_compressed(
        path, v=vs, y=ys, **dict(zip(keys, map(np.asarray, zip(*rows))))
    )
    save_json(
        path.with_suffix(".json"), dict(n=len(vs), seconds=perf_counter() - start)
    )


def prepare(split):
    freeze()
    s = design("P2")
    if split in ("train", "validation"):
        with np.load(OLD / "P2" / (split + ".npz")) as d:
            store_set(split, d["v"], d["y"], s)
        return
    if split == "independent":
        vs = []
        ys = []
        for i in range(2048):
            rng = np.random.default_rng([611555, i])
            v = s.prior(rng)
            vs.append(v)
            ys.append(s.simulate_pair(v, rng)[1])
        store_set(split, vs, ys, s)
        return
    if split == "development":
        with np.load(OLD / "P2/grazing.npz") as d:
            store_set(split, d["v"][None], d["y"][None], s)
        return
    vs = []
    ys = []
    for i in range(192 if split == "blind" else len(CASES)):
        rng = np.random.default_rng([610341, i, int(split == "cases")])
        while True:
            v = s.prior(rng)
            p = physical_samples(s.row, v[None])[0]
            margin = 1 - v[2] - v[1]
            ok = (
                margin > 0.15,
                margin < 0,
                0 < margin < 0.025,
                np.log10(p[0]) < 2.14,
                np.log10(p[0]) > 3.36,
                v[2] < 0.038,
                2.5 < np.log10(p[0]) < 3 and margin > 0.15,
            )
            if split == "blind" or ok[i]:
                break
        vs.append(v)
        ys.append(s.simulate_pair(v, rng)[1])
    store_set(split, vs, ys, s)
    if split == "cases":
        for i, name in enumerate(CASES):
            np.savez(OUT / (name + ".npz"), v=vs[i], y=ys[i])


def arrays(d, mode):
    a = "s" if mode == "single" else "b"
    x = d["x" + a] if mode != "branches" else np.c_[d["x" + a], d["extra"]]
    return dict(
        v=d["v"], c=d["c" + a], L=d["L" + a], ctx=d["ctx" + a], cdf=d["cdf" + a], x=x
    )


def tag(mode, seed):
    return f"_{mode}_{seed}"


def train(mode, independent=False):
    s = design("P2")
    with (
        np.load(OUT / ("independent.npz" if independent else "train.npz")) as tr,
        np.load(OUT / "validation.npz") as va,
    ):
        data = [records(s, arrays(d, mode), True) for d in (tr, va)]
    for seed in SEEDS[:1] if independent else SEEDS:
        for arch in ARCHS:
            suffix = tag(mode, seed) + ("_rep" if independent else "")
            path = OUT / f"R1_{arch}_1{suffix}.pt"
            if path.exists():
                continue
            if mode == "single" and seed == 17291 and not independent:
                # Use exact original control and record its location.
                continue
            fit(s, arch, 1, *data, suffix=suffix, seed=seed, output=OUT)


def network(mode, arch, seed, independent=False):
    m = make_model(arch, 1, 232 if mode == "branches" else 224)
    path = OUT / (
        f"R1_{arch}_1{tag(mode, seed)}" + ("_rep" if independent else "") + ".pt"
    )
    if mode == "single" and seed == 17291 and not independent:
        path = OLD / "P2" / f"R1_{arch}_1_corrected.pt"
    m.load_state_dict(torch.load(path, weights_only=True))
    return m.eval()


@torch.no_grad()
def samples(s, mode, arch, seed, d, n, independent=False):
    a = arrays(d, mode)
    torch.manual_seed(12701)
    model = network(mode, arch, seed, independent)
    result = []
    for i in range(len(a["x"])):
        emb = tuple(a[k][i] for k in ("c", "L", "ctx", "cdf"))
        raw = (
            model(torch.tensor(a["x"][i], dtype=torch.float32))
            .sample((n,))
            .double()
            .numpy()
        )
        result.append(decode(s, emb, raw, True))
    return np.array(result)


def chain(name, steps):
    s = design("P2")
    idx = CASES.index(name)
    with np.load(OUT / "cases.npz") as d:
        data = {k: d[k][idx : idx + 1] for k in d}
    with torch.no_grad():
        donor = {
            f"{arch}_corrected_17291": samples(s, "single", arch, 17291, data, 2048)[0]
            for arch in ARCHS
        }
    np.savez(OUT / (name + "_neural.npz"), **donor)
    coord = (
        GrazingCoordinates(s, data["y"][0])
        if name in ("grazing", "near", "lower")
        else None
    )
    run(s, name, steps, directory=OUT, case_index=18100 + idx, coordinates=coord)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["prepare", "train", "chain"])
    p.add_argument("name")
    p.add_argument("--replicate", action="store_true")
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    if a.task == "chain":
        chain(a.name, a.steps)
    elif a.task == "train":
        train(a.name, a.replicate)
    else:
        prepare(a.name)
