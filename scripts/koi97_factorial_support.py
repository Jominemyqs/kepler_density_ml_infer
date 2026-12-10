"""Attribute finite-precision support failures in the stored stress posteriors."""

import numpy as np
import pandas as pd
from koi97_expanded import orbit
from koi97_factorial import BUDGETS, OUT, SEEDS, experiment
from koi97_factorial_importance import supported
from koi97_prior_audit import valid


def audit():
    s = experiment()
    rows = []
    for arch in ("MDN", "NSF"):
        for n in BUDGETS:
            for rep in (1, 2):
                for seed in SEEDS:
                    with np.load(OUT / f"post_{arch}_t{rep}_{n}_{seed}.npz") as data:
                        for case in data.files:
                            v = data[case]
                            rho = orbit(s.row, v)[0]
                            hits = (v <= s.raw.lo) | (v >= s.raw.hi)
                            row = {
                                "case": case,
                                "group": case[:2],
                                "rep": rep,
                                "seed": seed,
                                "arch": arch,
                                "n": n,
                                "draws": len(v),
                                "strict": int((~supported(s, v)).sum()),
                                "beyond_tolerance": int((~valid(s, v)).sum()),
                                "physical_logrho": int(
                                    (
                                        (rho <= s.raw.transit.density_bounds[0])
                                        | (rho >= s.raw.transit.density_bounds[1])
                                    ).sum()
                                ),
                            }
                            row.update(dict(zip(s.raw.names, hits.sum(0))))
                            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "support_by_coordinate.csv", index=False)


if __name__ == "__main__":
    audit()
