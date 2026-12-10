"""Secondary raw-posterior sensitivity at identical budget using the remaining frozen checkpoints."""

import json
import sys

import numpy as np
import pandas as pd
from koi97_branch_proposal import (
    ARCHS,
    CASES,
    HALF,
    METHODS,
    OUT,
    PREVIOUS,
    charts,
    getobs,
)
from koi97_expanded import physical_samples
from koi97_factorial import draws, experiment, model
from koi97_factorial_metrics import Reference
from koi97_factorial_reference import qualified
from koi97_robust_evaluate import getchain

SETTINGS = ((1, 17291), (1, 52093), (2, 17291), (2, 52093))


def freeze():
    file = OUT / "seed_sensitivity.json"
    text = json.dumps(
        {
            "checkpoints": SETTINGS,
            "training": 8160,
            "observations": ["GI01", *CASES],
            "methods": METHODS,
            "scope": "Secondary raw distribution only. Fixed seeds common across checkpoints; same anchored chart allocations and 2048 proposal draws. Use original matched references and raw fidelity gate. No impact on primary importance diagnostics, case selection or advancement rule.",
        },
        indent=2,
    )
    if file.exists():
        if file.read_text() != text:
            raise ValueError("secondary design changed")
    else:
        file.write_text(text)


def generate():
    s = experiment()
    models = {(a, t, z): model(a, t, 8160, z) for a in ARCHS for t, z in SETTINGS[1:]}
    for name in ("GI01", *CASES):
        ctx, _, plans = charts(s, getobs(name)["y"])
        out = {}
        for ai, arch in enumerate(ARCHS):
            base = (
                867191
                + ai * 10000
                + (0 if name == "GI01" else CASES.index(name) + 1) * 113
            )
            for t, z in SETTINGS[1:]:
                net = models[(arch, t, z)]
                for method, plan in plans.items():
                    batches = [
                        draws(
                            s,
                            net,
                            ctx[idx],
                            int(HALF * frac),
                            base + 1009 * half + 59 * idx,
                        )
                        for half in (0, 1)
                        for idx, frac in sorted(plan.items())
                    ]
                    out[f"{arch}_{t}_{z}_{method}"] = np.concatenate(batches)
        np.savez_compressed(OUT / f"seeds_{name}.npz", **out)
        print(name, flush=True)


def score():
    s = experiment()
    rows = []
    for name in ("GI01", *CASES):
        rf = qualified(name, PREVIOUS if name == "GI01" else OUT)
        if not rf:
            continue
        ref = Reference(s, getchain(rf))
        ref_mass = np.mean(ref.raw[:, :, 1] + ref.raw[:, :, 2] > 1)
        with np.load(OUT / f"seeds_{name}.npz") as f:
            for arch in ARCHS:
                for t, z in SETTINGS:
                    for method in METHODS:
                        if (t, z) == SETTINGS[0]:
                            with np.load(OUT / f"{name}_{arch}_{method}.npz") as d:
                                v = d["v"]
                        else:
                            v = f[f"{arch}_{t}_{z}_{method}"]
                        p = physical_samples(s.row, v)
                        rows.append(
                            dict(
                                case=name,
                                arch=arch,
                                train=t,
                                seed=z,
                                method=method,
                                ref_grazing=ref_mass,
                                raw_grazing=np.mean(v[:, 1] + v[:, 2] > 1),
                                **ref.score(p),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "seed_sensitivity.csv", index=False)


if __name__ == "__main__":
    freeze()
    if sys.argv[1] == "generate":
        generate()
    elif sys.argv[1] == "score":
        score()
    else:
        raise ValueError(sys.argv[1])
