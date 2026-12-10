"""Inspect the previously disclosed grazing example before using any fresh test cases."""

import numpy as np
import pandas as pd
from koi97_ridge import OUT, PREVIOUS
from koi97_prior_audit import design
from koi97_robust_evaluate import getchain


def measure():
    s = design("P2")
    y = np.load(PREVIOUS / "grazing.npz")["y"]
    draws = {"MCMC": getchain(PREVIOUS / "grazing_transport4800.json").reshape(-1, 9)}
    for arch in ("MDN", "NSF"):
        draws[arch] = np.load(PREVIOUS / f"samples_cases_best_{arch}_17291.npz")[
            "grazing"
        ]
    rows = []
    for name, v in draws.items():
        for p in v[np.random.default_rng(907972).choice(len(v), 512, replace=False)]:
            depth = 1 - s.raw.transit.evaluate(s.raw.names, p)
            t = s.raw.knots
            j = depth.argmax()
            frac = depth / depth[j]
            levels = [0.1, 0.5, 0.9]
            left = np.interp(levels, frac[: j + 1], t[: j + 1])
            right = np.interp(levels, frac[j:][::-1], t[j:][::-1])
            rows.append(
                [
                    name,
                    p[1],
                    p[2],
                    p[4],
                    np.exp(p[8]),
                    (right[1] - left[1]) * 1440.0,
                    (left[2] - left[0] + right[0] - right[2]) * 720.0,
                    s.loglike(p, y),
                ]
            )
    d = pd.DataFrame(
        rows, columns="method b radius q2 sd duration_min ingress_min loglike".split()
    )
    ref = d.query("method=='MCMC'")
    ok = np.ones(len(d), bool)
    for col in ["duration_min", "ingress_min"]:
        lo, hi = ref[col].quantile([0.1, 0.9])
        ok &= d[col].between(lo, hi)
    d["shape_band"] = ok
    d.to_csv(OUT / "development.csv", index=False)
    print(
        d[ok]
        .groupby("method")
        .agg(
            n=("b", "size"),
            q2=("q2", "median"),
            radius=("radius", "median"),
            sd=("sd", "median"),
            ll=("loglike", "median"),
        )
        .round(4)
    )


if __name__ == "__main__":
    measure()
