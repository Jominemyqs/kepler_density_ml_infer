"""Coverage, SBC ranks and conditional performance on independent simulations."""

from time import perf_counter

import numpy as np
import pandas as pd
from koi97_expanded import (
    FIXED_SD,
    NAMES,
    OUT,
    Experiment,
    orbit,
    physical_samples,
    save_json,
)
from koi97_expanded_flow import Posterior
from scipy.stats import kstest


def diagnostic_coords(s, v):
    p = physical_samples(s.row, v)
    return np.c_[p, v[:, 0], v[:, 7] + orbit(s.row, v)[3]]


COLS = NAMES + ["logrho_apparent", "effective_epoch_sec"]


def metrics(truth, draws):
    q = np.quantile(draws, [0.025, 0.16, 0.25, 0.5, 0.75, 0.84, 0.975], axis=0)
    return q, (draws < truth).sum(0) / len(draws)


def evaluate(s, file="test", label="expanded", n=512):
    d = np.load(OUT / (file + ".npz"))
    records = []
    rows = []
    timings = {}
    for method in ("Afold", "Bfold", "Bevent"):
        est = Posterior(s, method, label)
        j = int(method[0] == "B")
        all_draws = []
        start = perf_counter()
        for i, v in enumerate(d["v"]):
            embed = tuple(d[k][i, j] for k in ("center", "L", "ctx", "cdf"))
            p, rate = est.sample(embed, n, 91000 + i, d["y"][i, j])
            all_draws.append(p.astype("float32"))
            truth = v.copy()
            if not j:
                truth[-1] = np.log(FIXED_SD)
            phys = diagnostic_coords(s, p)
            t = diagnostic_coords(s, truth[None, :])[0]
            q, rank = metrics(t, phys)
            snr = (1 - d["y"][i, j, s.central]) / s.err[s.central]
            for k, name in enumerate(COLS):
                if not j and k == 8:
                    continue
                rows.append(
                    {
                        "method": method,
                        "sim": i,
                        "parameter": name,
                        "truth": t[k],
                        "rank": rank[k],
                        "acceptance": rate,
                        "p025": q[0, k],
                        "p16": q[1, k],
                        "p25": q[2, k],
                        "median": q[3, k],
                        "p75": q[4, k],
                        "p84": q[5, k],
                        "p975": q[6, k],
                        "b": v[1],
                        "ecc": np.hypot(t[5], t[6]),
                        "snr": snr,
                        "logrho": np.log10(t[0]),
                    }
                )
        timings[method] = perf_counter() - start
        if file == "test" and label == "calibrated":
            np.savez_compressed(
                OUT / ("heldout_" + method + ".npz"), v=np.array(all_draws), seed=91000
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (label + "_" + file + "_ranks.csv"), index=False)
    for (method, k), sub in df.groupby(["method", "parameter"]):
        for group, mask in {
            "all": np.ones(len(sub), bool),
            "low_b": sub.b < 0.3,
            "high_b": sub.b > 0.7,
            "high_e": sub.ecc >= sub.ecc.quantile(0.75),
            "low_SNR": sub.snr <= sub.snr.quantile(0.25),
            "edge_rho": (sub.logrho < 2.23) | (sub.logrho > 3.27),
        }.items():
            g = sub[mask]
            records.append(
                {
                    "method": method,
                    "parameter": k,
                    "group": group,
                    "n": len(g),
                    "cover50": ((g.truth >= g.p25) & (g.truth <= g.p75)).mean(),
                    "cover68": ((g.truth >= g.p16) & (g.truth <= g.p84)).mean(),
                    "cover95": ((g.truth >= g.p025) & (g.truth <= g.p975)).mean(),
                    "mean_rank": g["rank"].mean(),
                    "sbc_ks": kstest(g["rank"], "uniform").statistic,
                    "median_width68": (g.p84 - g.p16).median(),
                }
            )
    stats = pd.DataFrame(records)
    stats.to_csv(OUT / (label + "_" + file + "_coverage.csv"), index=False)
    save_json(OUT / (label + "_" + file + "_timing.json"), timings)
    print(
        stats[
            (stats.group == "all")
            & stats.parameter.isin(
                ["rho_kg_m3", "depth_sd", "epoch_seconds", "logrho_apparent"]
            )
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("--label", default="expanded")
    p.add_argument("--draws", type=int, default=512)
    a = p.parse_args()
    evaluate(Experiment(), a.split, a.label, a.draws)
