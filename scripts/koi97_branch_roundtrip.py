"""Check the forward and inverse physical-coordinate maps using the actual proposal draws."""

import sys

import numpy as np
import pandas as pd
import torch
from koi97_bench_neural import decode, encode, precondition, sd_cdf
from koi97_branch_proposal import ARCHS, CASES, HALF, OUT, charts, getobs
from koi97_factorial import experiment, model
from koi97_factorial_importance import supported


def check(name):
    s = experiment()
    contexts, records, plans = charts(s, getobs(name)["y"])
    rows = []
    for ai, arch in enumerate(ARCHS):
        net = model(arch, 1, 8160, 17291)
        seed = (
            867191 + ai * 10000 + (0 if name == "GI01" else CASES.index(name) + 1) * 113
        )
        plan = plans["mixture"]
        with np.load(OUT / f"{name}_{arch}_mixture.npz") as draws:
            v = draws["v"]
        start = 0
        for half in (0, 1):
            for idx, p in sorted(plan.items()):
                n = int(HALF * p)
                c = contexts[idx]
                with torch.no_grad():
                    torch.manual_seed(seed + 1009 * half + 59 * idx)
                    latent = (
                        net(torch.tensor(c["x"], dtype=torch.float32))
                        .sample((n,))
                        .double()
                        .numpy()
                    )
                orig = v[start : start + n]
                start += n
                np.testing.assert_array_equal(
                    decode(
                        s, (c["c"], c["L"], None, c["event"]), latent, True, ridge=True
                    ),
                    orig,
                )
                ok = supported(s, orig)
                delta = np.full(n, np.nan)
                if ok.any():
                    with np.errstate(all="ignore"):
                        z, _ = encode(
                            s,
                            c["c"],
                            precondition(c["c"], c["L"]),
                            sd_cdf(c["event"], True),
                            orig[ok],
                            True,
                            ridge=True,
                        )
                        delta[ok] = np.max(
                            abs(z - latent[ok]) / (1 + np.abs(latent[ok])), axis=1
                        )
                valid = np.isfinite(delta)
                rows.append(
                    {
                        "case": name,
                        "arch": arch,
                        "anchor": records[idx]["anchor"],
                        "half": half,
                        "n": n,
                        "open_support": int(ok.sum()),
                        "finite_roundtrip": int(valid.sum()),
                        "above_1e_5": int((delta[valid] > 1e-5).sum()),
                        "max_relative": delta[valid].max() if valid.any() else np.nan,
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / f"roundtrip_{name}.csv", index=False)


if __name__ == "__main__":
    check(sys.argv[1])
