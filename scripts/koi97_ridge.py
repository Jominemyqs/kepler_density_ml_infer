"""KOI-97.01 fixed-window P2 ridge experiment. Run freeze before creating blind data."""

import argparse
import json
from time import perf_counter
import numpy as np
import torch
from koi97_prior_audit import design
from koi97_expanded import SD_GRID, orbit, save_json
from koi97_robust import OUT as PREVIOUS, extract, ARCHS
from koi97_bench_neural import (
    features,
    precondition,
    sd_cdf,
    encode,
    decode,
    make_model,
    fit,
)
from koi97_window import certificate

OUT = PREVIOUS.parent / "koi97_ridge"
OUT.mkdir(exist_ok=True)
CASES = ("grazing1", "grazing2", "near1", "near2", "lower1", "normal1")
MODES = ("base", "ridge", "joint")
SETS = {
    "train1": (2048, 217031),
    "train2": (2048, 217032),
    "validation": (192, 217033),
    "blind": (192, 217034),
    "cases": (len(CASES), 217035),
}


def experiment():
    return design("P2", half_window=0.34, continuum_edge=0.34)


def freeze():
    s = experiment()
    guard = certificate(s, n=80, nphi=1800)
    if guard > 0.34:
        raise ValueError("unsafe fixed window")
    cfg = dict(
        target="KOI-97.01",
        prior="P2",
        guard=0.34,
        certificate_days=guard,
        certificate_resolution=[80, 1800],
        features="same three-start winner and 224 original features for every estimator",
        sets=SETS,
        cases=CASES,
        strata="grazing: b>1-r; near: 0<1-b-r<0.025; lower: physical logrho<2.14 and apparent below 2.1; normal: 1-b-r>0.15",
        architecture=list(ARCHS),
        training_seed=17291,
        modes={
            "base": "shape-first existing",
            "ridge": "q2 first using logit; other local coordinates conditional on q2",
            "joint": "ridge plus observation-only event dispersion CDF for the output transform",
        },
        gate="SW <= split reference floor + .20, and absolute median offsets for density and b <= .30 reference 68% half-width. Reference max Rhat<=1.01 min ESS>=400.",
        calibration="192 unconditional independent observations per configuration. Wilson 95% intervals; not pooled across configurations.",
        development="archived prior grazing case; four-stratum contact-shape/ridge and exact likelihood checks; old window evaluated only in development",
    )
    p = OUT / "freeze.json"
    if p.exists():
        assert json.loads(p.read_text()) == json.loads(json.dumps(cfg))
    else:
        save_json(p, cfg)


def event_cdf(s, y, c):
    # Approximate geometric loadings at the observed best fit. The exact generative
    # likelihood is unchanged. Projection coordinates are one independent datum/event.
    m = s.fast_curve(c)[s.bin]
    den = np.where(s.sumw > 0, s.sumw, 1.0)

    def project(a):
        return np.sum(s.H * s.cell(a) / den, axis=1)

    basis = np.asarray([project(m * x) for x in s.basis.T])
    var0 = s.cs**2 + (basis * basis).sum(0)
    depth = project((m - 1) / s.baseline)
    residual = s.independent_coordinates(y - 1)[1] - project(m - 1)
    var = var0 + depth**2 * np.exp(2 * SD_GRID[:, None])
    w = 1 / var
    # Marginalize a common depth shift with a flat offset prior in this proxy.
    mu = (w @ residual) / w.sum(1)
    logp = -0.5 * (
        (w * (residual - mu[:, None]) ** 2).sum(1)
        + np.log(var).sum(1)
        + np.log(w.sum(1))
    )
    p = np.exp(logp - logp.max())
    mass = np.r_[0, np.cumsum((p[1:] + p[:-1]) / 2)]
    return mass / mass[-1]


def prepare(key, start, end):
    if not (OUT / "freeze.json").exists():
        raise RuntimeError("freeze required")
    s = experiment()
    rows = []
    n, seed = SETS[key]
    if not 0 <= start < end <= n:
        raise ValueError("invalid shard")
    path = OUT / f"{key}_{start}_{end}.npz"
    if path.exists() and path.with_suffix(".json").exists():
        return
    t = perf_counter()
    for i in range(start, end):
        rng = np.random.default_rng([seed, i])
        while True:
            v = s.prior(rng)
            if key != "cases":
                break
            g = 1 - v[1] - v[2]
            name = CASES[i]
            if (
                (name.startswith("grazing") and g < 0)
                or (name.startswith("near") and 0 < g < 0.025)
                or (
                    name.startswith("lower")
                    and v[0] < 2.1
                    and orbit(s.row, v)[0] < 2.14
                )
                or (name.startswith("normal") and g > 0.15)
            ):
                break
        y = s.simulate_pair(v, rng)[1]
        _, emb, _, _ = extract(s, y)
        c, L, ctx, original = emb
        rows.append((v, y, c, L, original, event_cdf(s, y, c), features(s, y, emb)))
        if key == "cases":
            np.savez(OUT / (CASES[i] + ".npz"), v=v, y=y)
    np.savez_compressed(
        path,
        **dict(
            zip(("v", "y", "c", "L", "cdf", "event", "x"), map(np.array, zip(*rows)))
        ),
    )
    save_json(
        path.with_suffix(".json"),
        dict(seconds=perf_counter() - t, start=start, end=end),
    )


def load(key):
    sets = []
    first = 0
    paths = sorted(OUT.glob(key + "_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    for p in paths:
        _, a, b = p.stem.split("_")
        if int(a) != first:
            raise ValueError("shard gap")
        first = int(b)
        with np.load(p) as d:
            sets.append(dict(d))
    if first != SETS[key][0]:
        raise ValueError(f"incomplete {key}")
    return {k: np.concatenate([d[k] for d in sets]) for k in sets[0]}


def cdf_for(d, mode):
    return d["event"] if mode == "joint" else d["cdf"]


def train(dataset):
    s = experiment()
    tr, va = load(dataset), load("validation")
    for mode in MODES:
        tensors = []
        for d in (tr, va):
            z, j = encode(
                s,
                d["c"],
                precondition(d["c"], d["L"]),
                sd_cdf(cdf_for(d, mode), True),
                d["v"],
                True,
                ridge=mode != "base",
            )
            if not np.isfinite(z).all() or not np.isfinite(j).all():
                raise FloatingPointError(mode)
            tensors.append(
                [torch.tensor(a, dtype=torch.float32) for a in (d["x"], z, j)]
            )
        for a in ARCHS:
            suffix = f"_{dataset}_{mode}"
            stem = OUT / f"R1_{a}_1{suffix}"
            if not all(stem.with_suffix(ext).exists() for ext in (".pt", ".json")):
                fit(s, a, 1, *tensors, suffix=suffix, seed=17291, output=OUT)


@torch.no_grad()
def predict(s, d, arch, dataset, mode, n):
    model = make_model(arch, 1)
    model.load_state_dict(
        torch.load(OUT / f"R1_{arch}_1_{dataset}_{mode}.pt", weights_only=True)
    )
    model.eval()
    result = []
    for i, x in enumerate(d["x"]):
        torch.manual_seed(712037 + i)
        raw = model(torch.tensor(x, dtype=torch.float32)).sample((n,)).double().numpy()
        a = decode(
            s,
            (d["c"][i], d["L"][i], None, cdf_for(d, mode)[i]),
            raw,
            True,
            ridge=mode != "base",
        )
        result.append(a)
    return np.asarray(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["freeze", "prepare", "train"])
    p.add_argument("key", nargs="?")
    p.add_argument("start", type=int, nargs="?")
    p.add_argument("end", type=int, nargs="?")
    a = p.parse_args()
    if a.task == "freeze":
        freeze()
    if a.task == "prepare":
        prepare(a.key, a.start, a.end)
    if a.task == "train":
        train(a.key)
