"""Paired transfer tests on contiguous-quarter noise donors and altered coverage."""

from time import perf_counter

import numpy as np
import pandas as pd
from koi97_expanded import NAMES, OUT, Experiment, physical_samples, save_json
from koi97_expanded_flow import Posterior


def donor_windows(s, quarter, width=32):
    chunks = []
    for epoch, d in s.raw.obs.groups():
        if s.raw.obs.quarter(epoch) != quarter:
            continue
        t = d["DT"]
        ok = (d["FLAG"] == 0) & (np.abs(t) > 0.20)
        idx = np.flatnonzero(ok)
        z = (d["FLUX_DET"] - 1) / d["FLUX_DET_ERR"]
        breaks = (np.diff(idx) != 1) | (np.diff(t[idx]) > 1.5 * 58.8488 / 86400)
        for run in np.split(idx, np.flatnonzero(breaks) + 1):
            if len(run) >= width:
                chunks.append(np.lib.stride_tricks.sliding_window_view(z[run], width))
    bank = np.concatenate(chunks)
    return bank - bank.mean()


def main(label):
    s = Experiment()
    missing = Experiment(excluded_quarters=[8])
    net = Posterior(s, "Bevent", label)
    other = Posterior(missing, "Bevent", label)
    bank = donor_windows(s, 8)
    rows = []
    st = perf_counter()
    for i in range(96):
        v = s.prior(np.random.default_rng([518, i]))
        truth = physical_samples(s.row, v[None, :])[0]
        rng = np.random.default_rng([519, i])
        blocks = []
        for event in np.unique(s.ev):
            n = (s.ev == event).sum()
            blocks.extend(
                bank[rng.integers(len(bank), size=(n + 31) // 32)].reshape(-1)[:n]
            )
        for key, design, est, noise in [
            ("Gaussian", s, net, None),
            ("Q8_OOT_32cad", s, net, np.asarray(blocks)),
            ("omit_Q8", missing, other, None),
        ]:
            y = design.simulate_pair(v, np.random.default_rng([520, i]), noise)[1]
            draws, _ = est.sample(design.embed(y), 512, 52100 + i, y)
            p = physical_samples(s.row, draws)
            for name, t, q in zip(
                NAMES, truth, np.quantile(p, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0).T
            ):
                rows.append(
                    {
                        "case": key,
                        "sim": i,
                        "parameter": name,
                        "truth": t,
                        "median": q[2],
                        "cover68": q[1] <= t <= q[3],
                        "cover95": q[0] <= t <= q[4],
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stress_draw_checks.csv", index=False)
    df.groupby(["case", "parameter"])[["cover68", "cover95"]].mean().to_csv(
        OUT / "stress_coverage.csv"
    )
    d = s.raw.obs.data
    # Compare delivered one-time division to the conditional outer-wing normalization.
    delivered = d["FLUX_DET"][d["FLAG"] == 0][s.mask]
    alternative = s.compress(delivered)
    results = {}
    for name, y in [
        ("outer_conditional", s.real),
        ("delivered_detrended", alternative),
    ]:
        p, _ = net.sample(s.embed(y), 4096, 522, y)
        results[name] = np.quantile(
            physical_samples(s.row, p), [0.16, 0.5, 0.84], axis=0
        )
    save_json(
        OUT / "stress.json",
        {
            "seed": 518,
            "n": 96,
            "donor_quarter": 8,
            "donor_blocks": len(bank),
            "block_cadences": 32,
            "omitted_quarter_events": len(np.unique(s.ev)) - len(np.unique(missing.ev)),
            "preprocessing": results,
            "seconds": perf_counter() - st,
        },
    )


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "calibrated")
