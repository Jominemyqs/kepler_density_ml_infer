"""Test the frozen C1 posterior under segment-level OOT trend and noise resampling."""

import numpy as np
import torch
from check_shared import fold
from shared_segments import OUT, Simulator, load, inject, LOW, HIGH
from pilot import draw, Estimator
from archive import write


def run():
    r, d = load("KOI-97.01")
    s = Simulator(OUT / "folded.npz")
    net = Estimator()
    net.load_state_dict(torch.load(OUT / "checkpoint.pt"))
    net.eval()
    rng = np.random.default_rng(3497)
    records = []
    for i in range(80):
        theta = rng.uniform(LOW, HIGH)
        seed = int(rng.integers(2**31))
        for empirical in (False, True):
            segs = inject(
                r,
                d,
                theta,
                [0, 0],
                s.p.u,
                np.random.default_rng(seed),
                empirical=empirical,
            )
            kept = [v for v in segs if v["KEPT"]]

            def arr(k):
                return np.concatenate([v[k][v["FLAG"] == 0] for v in kept])

            x = fold(
                arr("DT"),
                arr("FLUX_DET"),
                arr("FLUX_DET_ERR"),
                np.linspace(-r["T_HALF"], r["T_HALF"], 61),
            )
            samples = draw(net, s, x, rng, 1000)
            q = np.quantile(samples, [0.16, 0.5, 0.84], axis=0)
            covered = (q[0] <= theta) & (theta <= q[2])
            records.append(
                dict(
                    trial=i,
                    bootstrap=int(empirical),
                    selected=len(kept),
                    density_covered=int(covered[0]),
                    b_covered=int(covered[1]),
                    ror_covered=int(covered[2]),
                    median_rho_over_true=10 ** (q[1, 0] - theta[0]),
                )
            )
    write(OUT / "transfer.csv", records)


if __name__ == "__main__":
    run()
