"""Post-hoc training-design counts. Truth is used only to audit simulation coverage."""

import numpy as np
import pandas as pd
from koi97_expanded import physical_samples
from koi97_factorial import BUDGETS, OUT, concat, experiment, loadset
from koi97_ridge import load as archived


def counts():
    s = experiment()
    design = pd.read_csv(OUT / "matched_design.csv")
    rows = []
    for rep in (1, 2):
        d = concat([archived(f"train{rep}"), loadset(f"extra{rep}")])
        v = d["v"]
        p = physical_samples(s.row, v)
        lr = np.log10(p[:, 0])
        snrs = {}
        for case in design.itertuples():
            test_lr = np.log10(case.rho_kg_m3)
            if case.group[1] == "I":
                band = (lr >= 2.45) & (lr <= 3.05)
            else:
                edge = lr - 2.1 if test_lr < 2.75 else 3.4 - lr
                band = (edge >= 0.005) & (edge <= 0.035)
            grazing = v[:, 1] + v[:, 2] > 1
            geom = (
                grazing
                if case.group[0] == "G"
                else (v[:, 1] >= 0.25) & (v[:, 1] <= 0.72) & ~grazing
            )
            possible = band & geom
            near = (
                possible
                & (abs(lr - test_lr) <= 0.08)
                & (abs(v[:, 2] - case.radius_ratio) <= 0.02)
            )
            inds = np.flatnonzero(near)
            for i in inds:
                if i not in snrs:
                    snrs[i] = np.linalg.norm((1 - s.mean_curve(v[i])) / s.s)
            local = inds[
                np.array(
                    [0.5 <= snrs[i] / case.formal_snr <= 2 for i in inds], dtype=bool
                )
            ]
            for n in BUDGETS:
                rows.append(
                    {
                        "case": case.case,
                        "group": case.group,
                        "rep": rep,
                        "n": n,
                        "geometry_and_density": int(possible[:n].sum()),
                        "nearby": int((local < n).sum()),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "training_neighborhoods.csv", index=False)


if __name__ == "__main__":
    counts()
