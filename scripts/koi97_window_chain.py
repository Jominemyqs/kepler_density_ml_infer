"""Matched nine-dimensional references for identical raw timing-window injections."""

import argparse
import numpy as np
import torch
from koi97_robust import OUT
from koi97_window import safe_design, conditioned
from koi97_prior_audit import load_models
from koi97_bench_neural import features, decode
from koi97_workstream_delayed import run
from koi97_prior_grazing import GrazingCoordinates


def main(stress, method, steps):
    d = np.load(OUT / f"window_pair_{stress}_0.npz")
    safe, _ = safe_design()
    old = conditioned(safe, d["raw"])
    s = old if method == "legacy" else safe
    name = f"window{stress}_{method}"
    y = d["old" if method == "legacy" else "safe"]
    np.savez(OUT / (name + ".npz"), v=d["v"], y=y)
    emb = old.embed(old.real)
    x = torch.tensor(features(old, old.real, emb), dtype=torch.float32)
    with torch.no_grad():
        torch.manual_seed(83201)
        models = load_models("P1")
        donor = {
            a + "_corrected_17291": decode(
                old,
                emb,
                models[a, "corrected"](x).sample((2048,)).double().numpy(),
                True,
            )
            for a in ("MDN", "NSF")
        }
    np.savez(OUT / (name + "_neural.npz"), **donor)
    coordinates = GrazingCoordinates(s, y) if steps > 2000 else None
    run(
        s,
        name,
        steps,
        directory=OUT,
        case_index=18940 + 2 * stress + int(method == "safe"),
        coordinates=coordinates,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stress", type=int)
    p.add_argument("method", choices=["legacy", "safe"])
    p.add_argument("--steps", type=int, default=1800)
    a = p.parse_args()
    main(a.stress, a.method, a.steps)
