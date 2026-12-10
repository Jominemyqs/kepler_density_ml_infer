"""Blind prior-predictive and paired held-quarter checks. No test-based tuning."""

import argparse
import json
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import kstest
from koi97_bench_neural import Neural
from koi97_bench_reference import observations
from koi97_expanded import NAMES, physical_samples, save_json
from koi97_projection import Projection, OUT

LEVELS = (0.50, 0.68, 0.90, 0.95)


def predictive(s, v, y, rng):
    mean, cov, cross, var = s.gaussian(v)
    f, c = s.independent_coordinates(y - mean)
    f -= cross @ (c / var)
    A = cho_factor(cov - (cross / var) @ cross.T)
    fold = f @ cho_solve(A, f)
    depth = (c * c / var).sum()
    return [fold, depth, rng.chisquare(len(f)) >= fold, rng.chisquare(len(c)) >= depth]


def run(s, arch, file, n=512):
    start = perf_counter()
    rep = int(s.rep == "R1")
    model = Neural(s, arch)
    with np.load(OUT / (file + ".npz")) as d:
        vv, y, c, L, x, cdf = [d[k] for k in ("v", "y", "center", "L", "ctx", "cdf")]
    truth = physical_samples(s.row, vv)
    ranks = []
    draws = []
    checks = []
    sampler_seconds = 0.0
    for i, truth_i in enumerate(truth):
        emb = (c[i], L[i], x[i], cdf[i, rep])
        yy = y[i, rep]
        then = perf_counter()
        v = model.sample(yy, emb, n, 33511 + i)
        sampler_seconds += perf_counter() - then
        draws.append(v.astype("f4"))
        p = physical_samples(s.row, v)
        rank = (p < truth_i).sum(0)
        pp = np.percentile(p, [2.5, 5, 16, 25, 50, 75, 84, 95, 97.5], axis=0)
        nll = -model.log_prob(yy, emb, vv[i : i + 1])[0]
        snr = np.linalg.norm((s.compress(s.mean_curve(vv[i]))[: s.nb] - 1) / s.err)
        for j, name in enumerate(NAMES):
            row = dict(
                i=i,
                param=name,
                rank=rank[j],
                median=pp[4, j],
                truth=truth_i[j],
                nll=nll,
                ecc=np.hypot(*truth_i[5:7]),
                b=truth_i[1],
                snr=snr,
                rho=truth_i[0],
                q1=truth_i[3],
                q2=truth_i[4],
                sd=truth_i[8],
                corr_rho_k=np.corrcoef(p[:, 0], p[:, 6])[0, 1],
                corr_t_h=np.corrcoef(p[:, 7], p[:, 5])[0, 1],
            )
            for k, level in enumerate(LEVELS):
                lo, hi = pp[3 - k, j], pp[5 + k, j]
                row[f"width{int(100 * level)}"] = hi - lo
                row[f"cover{int(100 * level)}"] = int(lo <= truth_i[j] <= hi)
            ranks.append(row)
        rng = np.random.default_rng([8223, i])
        # Independent predictive draws, retaining the two orthogonal Gaussian discrepancies.
        scores = np.array(
            [predictive(s, v[j], yy, rng) for j in rng.choice(n, 4, replace=False)]
        )
        checks.append([i, *scores.mean(0)])
    tag = f"{s.rep}_{arch}_{file}"
    np.savez_compressed(OUT / (tag + "_draws.npz"), draws=draws)
    df = pd.DataFrame(ranks)
    df.to_csv(OUT / (tag + "_metrics.csv.gz"), index=False)
    ppc = pd.DataFrame(
        checks, columns=["i", "wing_chi", "event_chi", "wing_pp", "event_pp"]
    )
    ppc.to_csv(OUT / (tag + "_predictive.csv"), index=False)
    metrics = []
    labels = [("all", np.ones(len(df), bool))]
    for key in ("ecc", "b", "snr", "rho", "q1", "q2", "sd"):
        q = df[key].quantile([0.25, 0.5, 0.75]).to_numpy()
        group = np.searchsorted(q, df[key])
        labels.extend((key + str(j + 1), group == j) for j in range(4))
    # Explicit prior-boundary slices supplement equal-count strata.
    labels.extend(
        [("b>.83", df.b > 0.83), ("q1<.03", df.q1 < 0.03), ("rho<140", df.rho < 140)]
    )
    for label, mask in labels:
        for param, block in df[mask].groupby("param"):
            rank = (block["rank"] + 0.5) / (n + 1)
            item = dict(
                stratum=label,
                param=param,
                n=len(block),
                median_bias=np.median(block["median"] - block.truth),
                mae=np.median(abs(block["median"] - block.truth)),
                ks=kstest(rank, "uniform").statistic,
                rank_mean=rank.mean(),
                corr_rho_k=block.corr_rho_k.median(),
                corr_t_h=block.corr_t_h.median(),
            )
            ix = ppc.set_index("i").loc[block.i]
            item.update(pp_wing=ix.wing_pp.mean(), pp_event=ix.event_pp.mean())
            for level in LEVELS:
                key = str(int(100 * level))
                item["coverage" + key] = block["cover" + key].mean()
                item["width" + key] = block["width" + key].median()
            metrics.append(item)
    pd.DataFrame(metrics).to_csv(OUT / (tag + "_strata.csv"), index=False)
    save_json(
        OUT / (tag + "_timing.json"),
        dict(
            seconds=perf_counter() - start,
            sample_seconds=sampler_seconds,
            n=n,
            cases=len(y),
        ),
    )


def real_cases(s, arch):
    model = Neural(s, arch)
    for label, case in json.loads((OUT / "cases.json").read_text()).items():
        y = observations(s, case)
        then = perf_counter()
        emb = s.embed(y)
        fit_time = perf_counter() - then
        then = perf_counter()
        v = model.sample(y, emb, 4096, 81732)
        sample_time = perf_counter() - then
        tag = f"{s.rep}_{arch}_{case}"
        rng = np.random.default_rng(713)
        ppc = [
            predictive(s, a, y, rng) for a in v[rng.choice(len(v), 128, replace=False)]
        ]
        np.savez_compressed(OUT / (tag + ".npz"), v=v, ppc=ppc)
        save_json(
            OUT / (tag + ".json"),
            dict(fit_seconds=fit_time, sample_seconds=sample_time, n=len(v)),
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("rep")
    a.add_argument("--file", choices=["independent", "empirical", "empirical_q6"])
    args = a.parse_args()
    s = Projection(args.rep)
    for arch in ("MDN", "NSF"):
        if args.file is None:
            real_cases(s, arch)
        for file in [args.file] if args.file else ["independent", "empirical"]:
            run(s, arch, file)
