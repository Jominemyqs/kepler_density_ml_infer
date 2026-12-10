"""Exact-likelihood transport MH with pilots drawn from the recorded first reference."""

import argparse
import numpy as np
from koi97_bench_transport import run_target
from koi97_robust import OUT, design
from koi97_robust_evaluate import getchain, bestref
from koi97_prior_grazing import GrazingCoordinates
from koi97_window import safe_design, conditioned
from koi97_projection import Projection


def model(case):
    if case == "p0low":
        return Projection("R1")
    if case.startswith("window"):
        i = int(case[6])
        s, _ = safe_design()
        if case.endswith("legacy"):
            s = conditioned(s, np.load(OUT / f"window_pair_{i}_0.npz")["raw"])
        return s
    return design("P2")


def refine(case, n):
    if bestref(case) is not None:
        return
    s = model(case)
    y = np.load(OUT / (case + ".npz"))["y"]
    files = sorted(OUT.glob(case + "_delayed*.npz"))
    files += sorted(
        f
        for f in OUT.glob(case + "_transport*.npz")
        if int(f.stem.split("transport")[-1]) < n
    )
    seeds = np.concatenate(
        [getchain(f.with_suffix(".json")).reshape(-1, 9)[::3] for f in files]
    )
    coord = (
        GrazingCoordinates(s, y)
        if case in ("grazing", "near", "lower", "window1_safe", "window1_legacy")
        else None
    )
    run_target(
        s,
        y,
        seeds,
        n,
        712345 + n + sum(map(ord, case)),
        case,
        OUT,
        [p.name for p in files],
        coord,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--steps", type=int, default=4800)
    a = p.parse_args()
    refine(a.case, a.steps)
