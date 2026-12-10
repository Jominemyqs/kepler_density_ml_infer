"""Isolate density support in the exact R1 likelihood. Run from the project root."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from koi97_expanded import save_json
from koi97_workstream_a import OUT as FROZEN, Projection, SEEDS, digest, samples
from koi97_workstream_delayed import run

OUT = FROZEN.parent / "koi97_density_scan"
OLD = (2.1, 3.4)
MEDIUM = (1.8, 3.7)
WIDE = (1.5, 4.0)
SEED = 20612047
BANDS = [
    (-0.09, -0.045),
    (-0.045, -0.015),
    (-0.015, 0.015),
    (0.015, 0.055),
    (0.055, 0.11),
    (0.11, 0.22),
]
CASES = ["real"] + [
    f"{side}{i + 1}{rep}"
    for i in range(len(BANDS))
    for rep in ("a", "b")
    for side in ("lower", "upper")
]


def prepare(s):
    OUT.mkdir(exist_ok=True)
    ck = json.loads((FROZEN / "frozen.json").read_text())["checkpoints"]
    assert all(digest(FROZEN / f) == h for f, h in ck.items())
    settings = dict(
        seed=SEED,
        cases=CASES,
        old=OLD,
        medium=MEDIUM,
        wide=WIDE,
        apparent_box=s.raw.lo[[0]].tolist() + s.raw.hi[[0]].tolist(),
        bands=BANDS,
        seeds=SEEDS,
        checkpoints=ck,
        rule="first prior draw in each signed true apparent-log-density band, inward positive; two independent draws per side and band; no selection on MCMC or network error",
        diagnostic="9D whitened SW against nested old-prior MCMC; report split-chain noise, seed spread and density median displacement. No universal error cutoff assumed.",
    )
    lock = OUT / "design.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == json.loads(json.dumps(settings))
    else:
        save_json(lock, settings)
    for i, name in enumerate(CASES):
        if (OUT / f"{name}_neural.npz").exists():
            continue
        rng = np.random.default_rng([SEED, i])
        truth = np.empty(0)
        y = s.real
        if i:
            lo, hi = BANDS[(i - 1) // 4]
            while True:
                truth = s.prior(rng)
                distance = (
                    truth[0] - OLD[0] if name.startswith("lower") else OLD[1] - truth[0]
                )
                if lo <= distance < hi:
                    break
            base, depth = s.simulate_flux(truth, rng)
            y = s.compress(base + np.exp(truth[-1]) * depth)
        np.savez(OUT / f"{name}.npz", y=y, truth=truth)
        emb = s.embed(y)
        draws = {
            f"{arch}_corrected_{seed}": samples(
                s, y, emb, arch, True, seed, draw_seed=SEED + i
            )
            for arch in ("MDN", "NSF")
            for seed in SEEDS
        }
        np.savez_compressed(OUT / f"{name}_neural.npz", **draws)
        print("prepared", name, flush=True)


def chain(name, family, steps):
    s = Projection("R1")
    idx = CASES.index(name)
    tilt = int(family[4:]) if family.startswith("tilt") else 0
    s.raw.transit.density_bounds = OLD if family == "old" else WIDE
    run(
        s,
        name,
        steps,
        directory=OUT,
        case_index=6000 + 2 * idx + (family == "old") + tilt,
        chain_label=family + "_" if tilt else family,
        density_tilt=tilt,
    )


def batch(names, family, steps, workers):
    def one(name):
        tag = family + "_" if family.startswith("tilt") else family
        dest = OUT / f"{name}_{tag}{steps}.json"
        if not dest.exists():
            with (OUT / f"{name}_{family}{steps}.log").open("w") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        __file__,
                        "chain",
                        name,
                        "--family",
                        family,
                        "--steps",
                        str(steps),
                    ],
                    check=True,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
        print(name, family, steps, json.loads(dest.read_text())["passed"], flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, names))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "chain", "batch"])
    p.add_argument("names", nargs="*")
    p.add_argument(
        "--family",
        choices=["wide", "old", "tilt-30", "tilt-60", "tilt-90", "tilt-120", "tilt30"],
        default="wide",
    )
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.mode == "prepare":
        prepare(Projection("R1"))
    elif a.mode == "chain":
        chain(a.names[0], a.family, a.steps)
    else:
        batch(a.names or CASES, a.family, a.steps, a.workers)
