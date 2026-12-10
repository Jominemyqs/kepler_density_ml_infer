"""Refine global and local quadrature for two paired injections."""

import numpy as np
import pandas as pd
from koi97_robust import OUT
from koi97_window import safe_design, conditioned, oracle


def main():
    s, _ = safe_design()
    rows = []
    original = pd.concat([pd.read_csv(f) for f in OUT.glob("window_[01]_*_*.csv")])
    for i in [0, 1]:
        data = np.load(OUT / f"window_pair_{i}_0.npz")
        raw = data["raw"]
        v = data["v"]
        s.real = data["safe"]
        for key, obs in (("safe", s), ("legacy", conditioned(s, raw))):
            q, t = oracle(obs, v, global_nodes=101, local_nodes=321)
            r = original[
                (original.stress == bool(i))
                & (original.case == 0)
                & (original.procedure == key)
            ].iloc[0]
            delta = q - r[["q025", "q16", "q50", "q84", "q975"]].to_numpy(dtype=float)
            rows.append(
                dict(
                    stress=bool(i),
                    procedure=key,
                    max_quantile_delta_dex=np.max(abs(delta)),
                    median_delta_over_half_width=delta[2] / (0.5 * (r.q84 - r.q16)),
                    seconds=t,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "window_quadrature_check.csv", index=False)


if __name__ == "__main__":
    main()
