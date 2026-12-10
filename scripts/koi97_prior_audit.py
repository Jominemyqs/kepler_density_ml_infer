"""Fixed-prior ablations on the same R1 observation design; no external density labels."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from koi97_bench_neural import (
    encode,
    decode,
    features,
    precondition,
    sd_cdf,
    fit,
    make_model,
)
from koi97_expanded import orbit, save_json
from koi97_models import Transit
from koi97_projection import Projection, OUT as BENCH
from koi97_workstream_delayed import run
from model import scaled_axis

OUT = BENCH.parent / "koi97_prior_audit"
# (physical log-density range, impact range, radius ratio range, eclipse error multiplier)
CONTROL = ((2.1, 3.4), (0.15, 0.85), (0.055, 0.12), 1.0)
SETTINGS = {
    "P0": CONTROL,
    "P1": ((1.5, 4.0), *CONTROL[1:]),
    "P2": (CONTROL[0], (0.02, 0.98), (0.025, 0.18), 1.0),
    "P3tight": (*CONTROL[:3], 0.5),
    "P3weak": (*CONTROL[:3], 1.5),
}
SIZES = dict(train=2048, validation=192, test=192)
SPLIT_SEED = dict(train=807314, validation=807315, test=807316, stress=807317)
SEED = 17291
CASES = ("real", "typical", "lower", "upper")
ARCHS = ("MDN", "NSF")


def design(setting, **observation):
    s = Projection("R1", **observation)
    rho, b, r, scale = SETTINGS[setting]
    s.raw.transit.density_bounds = rho
    s.raw.lo[1:3] = [b[0], r[0]]
    s.raw.hi[1:3] = [b[1], r[1]]
    s.eclipse_scale = scale
    # Identical preprocessing for all pilot arms, wider than the tested b,r supports.
    s.fit_box = ([1.22, 0.008, 0.012], [4.28, 0.994, 0.215])
    return s


def case_names(setting):
    return (
        ("real", "typical", "grazing")
        if setting == "P2"
        else (CASES if setting in ("P0", "P1") else ("real", "typical"))
    )


def plan():
    OUT.mkdir(exist_ok=True)
    obj = dict(
        settings=SETTINGS,
        sizes=SIZES,
        seeds=SPLIT_SEED,
        training_seed=SEED,
        archs=ARCHS,
        variants=["orbit-first", "shape-first"],
        npe="same archived width-64 configurations, early stopping by validation physical NLL",
        design="paired random streams across arms; typical=test index 0 (unselected), stress=first accepted original simulator draw in each condition, independent of model predictions",
        stress="lower/upper: true physical log-density within 0.04 dex of current bound AND apparent density beyond that bound; grazing: b>1-r",
        observation="condition on original OOT baseline and fixed R1; report edge/outer model deficits, no rejection on flux or on inference outcomes",
        support="inherited apparent log-density [1.4,4.1]; standardized eclipse components (-12,12) fixed in original measurement units; detached orbit",
        calibration="unselected test set 192 per arm. Marginal equal-tail 68/95%, ranks. Same validation-selected epoch protocol. One training seed pilot.",
        cases={k: case_names(k) for k in SETTINGS},
    )
    file = OUT / "design.json"
    if file.exists():
        assert json.loads(file.read_text()) == json.loads(json.dumps(obj))
    else:
        save_json(file, obj)


def generate(s, key):
    dest = OUT / key
    dest.mkdir(exist_ok=True)
    edges = Transit(s.row, np.array([-0.20, -0.17, 0.17, 0.20]))
    edges.density_bounds = s.raw.transit.density_bounds
    for split, n in SIZES.items():
        path = dest / (split + ".npz")
        if path.exists():
            continue
        start = perf_counter()
        rows = []
        for i in range(n):
            rng = np.random.default_rng([SPLIT_SEED[split], i])
            v = s.prior(rng)
            y = s.simulate_pair(v, rng)[1]
            c, L, ctx, cdf = s.embed(y)
            x = features(s, y, (c, L, ctx, cdf))
            deficit = 1 - edges.evaluate(s.raw.names, v)
            rows.append((v, y, c, L, ctx, cdf, x, deficit))
        np.savez_compressed(
            path,
            **dict(
                zip(
                    ("v", "y", "c", "L", "ctx", "cdf", "x", "edge"),
                    map(np.array, zip(*rows)),
                )
            ),
        )
        save_json(path.with_suffix(".json"), dict(n=n, seconds=perf_counter() - start))
    for ix, name in enumerate(case_names(key)):
        path = dest / (name + ".npz")
        if path.exists():
            continue
        if name == "real":
            y = s.real
            v = np.empty(0)
        elif name == "typical":
            with np.load(dest / "test.npz") as d:
                v, y = d["v"][0], d["y"][0]
        else:
            rng = np.random.default_rng([SPLIT_SEED["stress"], ix])
            lo, hi = s.raw.transit.density_bounds
            while True:
                v = s.prior(rng)
                lr = orbit(s.row, v)[0]
                if (
                    (name == "lower" and lr - lo < 0.04 and v[0] < lo)
                    or (name == "upper" and hi - lr < 0.04 and v[0] > hi)
                    or (name == "grazing" and v[1] > 1 - v[2])
                ):
                    break
            y = s.simulate_pair(v, rng)[1]
        np.savez(path, y=y, v=v)


def records(s, d, corr):
    z, j = encode(
        s, d["c"], precondition(d["c"], d["L"]), sd_cdf(d["cdf"], True), d["v"], corr
    )
    arrays = (d["x"], z, j)
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError("nonfinite training transform")
    return [torch.tensor(a, dtype=torch.float32) for a in arrays]


def train(s, key):
    dest = OUT / key
    sets = [dict(np.load(dest / (split + ".npz"))) for split in ("train", "validation")]
    for corr in (False, True):
        d = [records(s, data, corr) for data in sets]
        for arch in ARCHS:
            suffix = "_" + ("corrected" if corr else "original")
            if not (dest / ("R1_" + arch + "_1" + suffix + ".pt")).exists():
                fit(s, arch, 1, *d, suffix=suffix, seed=SEED, output=dest)


def load_models(key):
    models = {}
    for arch in ARCHS:
        for tag in ("original", "corrected"):
            m = make_model(arch, 1)
            m.load_state_dict(
                torch.load(OUT / key / f"R1_{arch}_1_{tag}.pt", weights_only=True)
            )
            models[(arch, tag)] = m.eval()
    return models


def valid(s, v):
    rho, h, k, _ = orbit(s.row, v)
    lo, hi = s.raw.transit.density_bounds
    return (
        np.isfinite(v).all(1)
        & (v >= s.raw.lo - 1e-10).all(1)
        & (v <= s.raw.hi + 1e-10).all(1)
        & (rho >= lo - 1e-10)
        & (rho <= hi + 1e-10)
        & (scaled_axis(rho, s.row["NEA_PERIOD"]) * (1 - np.hypot(h, k)) > 1 + v[:, 2])
    )


@torch.no_grad()
def predict(s, key, refresh=False):
    models = load_models(key)
    dest = OUT / key
    for i, name in enumerate(case_names(key)):
        path = dest / (name + "_neural.npz")
        if path.exists() and not refresh:
            continue
        y = np.load(dest / (name + ".npz"))["y"]
        emb = s.embed(y)
        x = torch.tensor(features(s, y, emb), dtype=torch.float32)
        draws = {}
        for (arch, tag), m in models.items():
            torch.manual_seed(50123 + i)
            z = m(x).sample((4096,)).double().numpy()
            draws[f"{arch}_{tag}_{SEED}"] = decode(s, emb, z, tag == "corrected")
        np.savez_compressed(path, **draws)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("setting", choices=SETTINGS)
    p.add_argument("stage", choices=["prepare", "chain"])
    p.add_argument("--case", default="real")
    p.add_argument("--steps", type=int, default=1600)
    a = p.parse_args()
    plan()
    s = design(a.setting)
    if a.stage == "prepare":
        generate(s, a.setting)
        train(s, a.setting)
        predict(s, a.setting)
    else:
        run(
            s,
            a.case,
            a.steps,
            directory=OUT / a.setting,
            case_index=13000
            + 40 * list(SETTINGS).index(a.setting)
            + case_names(a.setting).index(a.case),
        )
