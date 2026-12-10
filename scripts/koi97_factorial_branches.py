"""Observation-only replay of the exact three preliminary fits supplied to the networks."""

import numpy as np
import pandas as pd
from koi97_factorial import OUT, experiment, loadset


def replay():
    s = experiment()
    d = loadset("geometry")
    rows = []
    for name, y, stored in zip(d["case"], d["y"], d["c"]):
        fits = [s.embed(y, start, True) for start in (0.52, 0.15, 0.95)]
        winner = int(np.argmin([x[1] for x in fits]))
        np.testing.assert_allclose(fits[winner][0][0], stored, atol=1e-8, rtol=1e-8)
        for i, (emb, chi2) in enumerate(fits):
            c = emb[0]
            rows.append(
                {
                    "case": name,
                    "start": (0.52, 0.15, 0.95)[i],
                    "b": c[1],
                    "r": c[2],
                    "q1": c[3],
                    "q2": c[4],
                    "grazing": bool(c[1] + c[2] > 1),
                    "winning": (i == winner),
                    "chi2": chi2,
                    "delta_chi2": chi2 - fits[winner][1],
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "fit_branches.csv", index=False)
    alt = []
    for name, y in zip(d["case"], d["y"]):
        candidates = [
            s.embed(y, start, True, fit_limb_upper=(1.0, 1.0))
            for start in (0.52, 0.15, 0.95)
        ]
        emb, chi2 = min(candidates, key=lambda pair: pair[1])
        c = emb[0]
        alt.append(
            {
                "case": name,
                "b": c[1],
                "r": c[2],
                "q1": c[3],
                "q2": c[4],
                "chi2": chi2,
                "grazing": c[1] + c[2] > 1,
            }
        )
    pd.DataFrame(alt).to_csv(OUT / "fit_limb_sensitivity.csv", index=False)


if __name__ == "__main__":
    replay()
