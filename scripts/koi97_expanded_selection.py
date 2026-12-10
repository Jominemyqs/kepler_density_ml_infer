"""Idealized coverage conditional on exactly known apparent density and timing."""

import numpy as np
import pandas as pd
from koi97_expanded import OUT, Experiment, orbit


def main(split=None, output=OUT):
    s = Experiment()
    truth = np.load(split if split is not None else OUT / "test.npz")["v"]
    rho, h, k, shift = orbit(s.row, truth)
    e = np.hypot(h, k)
    rng = np.random.default_rng(3412)
    rows = []
    for i, v in enumerate(truth):
        trial = np.tile(v, (16000, 1))
        trial[:, 5:7] = rng.normal(size=(len(trial), 2))
        logr, _, _, dt = orbit(s.row, trial)
        epoch = v[7] + shift[i] - dt
        mask = (logr >= 2.1) & (logr <= 3.4) & (abs(epoch) <= 300)
        for name, draws, t in [
            ("rho_kg_m3", 10**logr, 10 ** rho[i]),
            ("epoch_seconds", epoch, v[7]),
        ]:
            lo, hi = np.quantile(draws[mask], [0.16, 0.84])
            rows.append(
                {
                    "i": i,
                    "parameter": name,
                    "true_e": e[i],
                    "truth": t,
                    "cover68": lo <= t <= hi,
                    "p16": lo,
                    "p84": hi,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(output / "idealized_eclipse_check.csv", index=False)
    print(df.groupby("parameter").cover68.mean())
    print(df[df.true_e >= np.quantile(e, 0.75)].groupby("parameter").cover68.mean())


if __name__ == "__main__":
    main()
