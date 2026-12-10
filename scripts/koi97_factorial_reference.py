"""Fixed-prior, exact-R1 references for predeclared matched blocks."""

import fcntl
import json
import sys

import numpy as np
from koi97_bench_transport import run_target
from koi97_factorial import OUT, REFS, SEEDS, draws, experiment, item, model
from koi97_prior_grazing import GrazingCoordinates
from koi97_robust_evaluate import getchain
from koi97_workstream_delayed import run


def attempts(name, directory=OUT):
    return [
        (f, json.loads(f.read_text()))
        for f in sorted(directory.glob(f"{name}_*.json"))
        if "rhat" in json.loads(f.read_text())
    ]


def qualified(name, directory=OUT):
    good = [(f, d) for f, d in attempts(name, directory) if d["passed"]]
    return max(good, key=lambda t: min(t[1]["ess"]))[0] if good else None


def reference(name, directory=OUT, cases=REFS, seed_offset=0):
    assert name in cases
    if qualified(name, directory) or (directory / f"{name}_transport9600.json").exists():
        return
    s = experiment()
    with np.load(directory / f"block{name[2:]}.npz") as d:
        obs = item(d, list(d["case"]).index(name))
    i = cases.index(name) + seed_offset
    donor = np.concatenate(
        [
            draws(s, model(a, 1, 2048, SEEDS[0]), obs, 1024, 71360 + i)
            for a in ("MDN", "NSF")
        ]
    )
    grazing = name.startswith("G")
    coord = GrazingCoordinates(s, obs["y"]) if grazing else None
    if not attempts(name, directory):
        run(
            s,
            name,
            3200 if grazing else 2400,
            directory=directory,
            case_index=43700 + i,
            coordinates=coord,
            proposal_samples=donor,
        )
    for n in (4800, 9600):
        if qualified(name, directory):
            break
        if (directory / f"{name}_transport{n}.json").exists():
            continue
        files = [f for f, _ in attempts(name, directory)]
        pilots = np.concatenate([getchain(f).reshape(-1, 9)[::3] for f in files])
        run_target(
            s,
            obs["y"],
            pilots,
            n,
            217834 + i + n,
            name,
            directory,
            [f.name for f in files],
            coord,
        )


if __name__ == "__main__":
    name = sys.argv[1]
    if name not in REFS:
        raise ValueError(name)
    with (OUT / f".{name}.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        reference(name)
