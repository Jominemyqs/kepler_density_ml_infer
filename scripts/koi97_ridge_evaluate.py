"""Matched validation: joint, contact-conditional, marginal and prior predictive."""

import argparse
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from koi97_bench_neural import encode, precondition, sd_cdf, make_model
from koi97_ridge import cdf_for
from scipy.stats import kstest
from koi97_ridge import OUT, ARCHS, MODES, CASES, experiment, load, predict
from koi97_prior_audit import valid
from koi97_ridge_reference import qualified, attempts
from koi97_robust_evaluate import getchain, predictive
from koi97_bench_compare import comparisons, block_sample
from koi97_expanded import physical_samples, NAMES
from koi97_prior_evaluate import wilson


def infer(dataset):
    s = experiment()
    rows = []
    for split, n in (("blind", 512), ("cases", 2048)):
        d = load(split)
        for arch in ARCHS:
            for mode in MODES:
                t = perf_counter()
                draws = predict(s, d, arch, dataset, mode, n)
                elapsed = perf_counter() - t
                net = make_model(arch, 1)
                net.load_state_dict(
                    torch.load(
                        OUT / f"R1_{arch}_1_{dataset}_{mode}.pt", weights_only=True
                    )
                )
                z, jac = encode(
                    s,
                    d["c"],
                    precondition(d["c"], d["L"]),
                    sd_cdf(cdf_for(d, mode), True),
                    d["v"],
                    True,
                    ridge=mode != "base",
                )
                with torch.no_grad():
                    nll = -(
                        net.eval()(torch.tensor(d["x"], dtype=torch.float32))
                        .log_prob(torch.tensor(z, dtype=torch.float32))
                        .numpy()
                        + jac
                    )
                if split == "cases":
                    np.savez_compressed(
                        OUT / f"post_{dataset}_{arch}_{mode}.npz",
                        **dict(zip(CASES, draws)),
                    )
                for i, (v, truth) in enumerate(zip(draws, d["v"])):
                    ok = valid(s, v)
                    if not np.isfinite(v).all():
                        raise ValueError(f"nonfinite {dataset} {arch} {mode} {i}")
                    p = physical_samples(s.row, v)
                    target = physical_samples(s.row, truth[None])[0]
                    q = np.quantile(p, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
                    for j, param in enumerate(NAMES):
                        rows.append(
                            (
                                dataset,
                                arch,
                                mode,
                                split,
                                i,
                                param,
                                target[j],
                                *q[:, j],
                                int((p[:, j] < target[j]).sum()),
                                int((~ok).sum()),
                                truth[1] > 1 - truth[2],
                                elapsed / len(draws),
                                nll[i],
                                np.mean((p[:, 4] < 1e-8) | (p[:, 4] > 1 - 1e-8)),
                            )
                        )
    pd.DataFrame(
        rows,
        columns="dataset arch mode split case param truth lo95 lo68 median hi68 hi95 rank invalid grazing seconds nll limb_edge_fraction".split(),
    ).to_csv(OUT / (dataset + "_ranks.csv.gz"), index=False)


def ridge_coords(p):
    return np.stack(
        [p[..., 1], np.log(p[..., 2]), p[..., 4], np.log(p[..., 8])], axis=-1
    )


def ridge_distance(ref, other):
    x = ridge_coords(ref)
    z = ridge_coords(other)
    base = x.reshape(-1, 4)
    L = np.linalg.inv(np.linalg.cholesky(np.cov(base.T))).T
    rng = np.random.default_rng(48312)
    dirs = rng.normal(size=(4, 48))
    dirs /= np.linalg.norm(dirs, axis=0)
    proj = L @ dirs

    def draw(t):
        return (
            block_sample(t, rng, 768)
            if t.ndim == 3
            else t[rng.integers(len(t), size=768)]
        )

    values = [
        np.abs(np.sort(draw(x) @ proj, axis=0) - np.sort(draw(z) @ proj, axis=0)).mean()
        for _ in range(20)
    ]
    return np.mean(values), np.std(values, ddof=1)


def shape(s, v):
    deficit = 1 - s.raw.transit.evaluate(s.raw.names, v)
    j = deficit.argmax()
    t = s.raw.knots
    fr = deficit / deficit[j]
    levels = [0.1, 0.5, 0.9]
    l = np.interp(levels, fr[: j + 1], t[: j + 1])
    r = np.interp(levels, fr[j:][::-1], t[j:][::-1])
    return (r[1] - l[1]) * 1440, (l[2] - l[0] + r[0] - r[2]) * 720


def exact_band(s, vs, y, cut=None):
    # Independent repetitions across methods use the same fixed count.
    rng = np.random.default_rng(7768)
    vs = vs.reshape(-1, 9)
    vs = vs[rng.choice(len(vs), 256, replace=False)]
    shapes = np.array([shape(s, v) for v in vs])
    if cut is None:
        cut = np.quantile(shapes, [0.1, 0.9], axis=0)
    ok = ((shapes >= cut[0]) & (shapes <= cut[1])).all(1)
    p = vs[ok]
    stats = dict(frac=ok.mean(), count=len(p))
    if len(p):
        stats.update(
            b=np.median(p[:, 1]),
            q2=np.median(p[:, 4]),
            radius=np.median(p[:, 2]),
            sd=np.exp(np.median(p[:, 8])),
            ll=np.median([s.loglike(v, y) for v in p]),
        )
    return cut, stats


def evaluate(names=CASES, output=OUT):
    s = experiment()
    rows = []
    bands = []
    predictions = []
    diags = []
    quant = []
    qmc = []
    for name in names:
        f = qualified(name)
        for ff, d in attempts(name):
            diags.append(
                (
                    name,
                    ff.name,
                    d["passed"],
                    ff == f,
                    max(d["rhat"]),
                    min(d["ess"]),
                    d["seconds"],
                )
            )
        if not f:
            continue
        y = np.load(OUT / (name + ".npz"))["y"]
        v = getchain(f)
        predictions.append([name, "MCMC", "", "", *predictive(s, y, v)])
        ref = physical_samples(s.row, v.reshape(-1, 9)).reshape(v.shape)
        flat = ref.reshape(-1, 9)
        qq = np.quantile(flat, [0.16, 0.5, 0.84], axis=0)
        for j, k in enumerate(NAMES):
            qmc.append(
                [name, k, *np.quantile(flat[:, j], [0.025, 0.16, 0.5, 0.84, 0.975])]
            )
        floor = comparisons(ref[:2], ref[2:], 70144)["sw"]
        floor4 = ridge_distance(ref[:2], ref[2:])[0]
        lim, st = exact_band(s, v, y)
        bands.append(
            dict(
                case=name,
                method="MCMC",
                dataset="",
                arch="",
                **st,
                **dict(
                    zip(
                        ("duration_lo", "ingress_lo", "duration_hi", "ingress_hi"),
                        lim.ravel(),
                    )
                ),
            )
        )
        for dataset in ("train1", "train2"):
            for arch in ARCHS:
                for mode in MODES:
                    with np.load(OUT / f"post_{dataset}_{arch}_{mode}.npz") as d:
                        v = d[name]
                    predictions.append([name, mode, arch, dataset, *predictive(s, y, v)])
                    p = physical_samples(s.row, v)
                    m = comparisons(ref, p, 70144)
                    dist, err = ridge_distance(ref, p)
                    bs = (np.median(p[:, 1]) - qq[1, 1]) / ((qq[2, 1] - qq[0, 1]) / 2)
                    # Quantile masses along the limb-darkening direction of the ridge.
                    cuts = np.quantile(flat[:, 4], [0.25, 0.5, 0.75])
                    occupancy = np.bincount(
                        np.searchsorted(cuts, p[:, 4]), minlength=4
                    ) / len(p)
                    row = dict(
                        case=name,
                        dataset=dataset,
                        arch=arch,
                        mode=mode,
                        sw4=dist,
                        sw4_mc=err,
                        floor4=floor4,
                        floor=floor,
                        b_shift=bs,
                        q2_mass_error=max(abs(occupancy - 0.25)),
                        gate=(
                            m["sw"] <= floor + 0.20
                            and abs(m["rho_shift"]) <= 0.3
                            and abs(bs) <= 0.3
                        ),
                        **m,
                    )
                    rows.append(row)
                    _, st = exact_band(s, v, y, lim)
                    bands.append(
                        dict(case=name, method=mode, dataset=dataset, arch=arch, **st)
                    )
                    for j, k in enumerate(NAMES):
                        quant.append(
                            [
                                name,
                                dataset,
                                arch,
                                mode,
                                k,
                                *np.quantile(p[:, j], [0.025, 0.16, 0.5, 0.84, 0.975]),
                            ]
                        )
    pd.DataFrame(
        diags, columns="case file passed selected max_rhat min_ess seconds".split()
    ).to_csv(output / "convergence.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "joint.csv", index=False)
    pd.DataFrame(bands).to_csv(output / "contact_conditioned.csv", index=False)
    pd.DataFrame(
        predictions,
        columns=("case mode arch dataset fold_observed event_observed fold_replicated "
                 "event_replicated fold_tail event_tail").split(),
    ).to_csv(output / "predictive.csv", index=False)
    cols = "param p025 p16 median p84 p975".split()
    pd.DataFrame(quant, columns=["case", "dataset", "arch", "mode", *cols]).to_csv(
        output / "intervals.csv", index=False
    )
    pd.DataFrame(qmc, columns=["case", *cols]).to_csv(
        output / "mcmc_intervals.csv", index=False
    )
    if output == OUT:
        calibration_table()


def calibration_table():
    df = pd.concat(
        [pd.read_csv(OUT / (label + "_ranks.csv.gz")) for label in ("train1", "train2")]
    )
    calibration = []
    for keys, g in df[df.split == "blind"].groupby(
        ["dataset", "arch", "mode", "param"]
    ):
        for st, x in (("all", g), ("grazing", g[g.grazing])):
            hit = x.truth.between(x.lo68, x.hi68)
            hi = x.truth.between(x.lo95, x.hi95)
            calibration.append(
                [
                    *keys,
                    st,
                    len(x),
                    hit.mean(),
                    *wilson(hit.sum(), len(x)),
                    hi.mean(),
                    kstest((x["rank"] + 0.5) / 513, "uniform").statistic,
                    x.invalid.sum(),
                ]
            )
    pd.DataFrame(
        calibration,
        columns="dataset arch mode param stratum n coverage wilson_lo wilson_hi coverage95 rank_D invalid".split(),
    ).to_csv(OUT / "calibration.csv", index=False)


def collect():
    directories = [OUT / "case_scores" / name for name in CASES]
    ledger_rows = []
    for name, directory in zip(CASES, directories):
        ref = qualified(name)
        ledger = pd.read_csv(directory / "convergence.csv")
        if list(ledger.loc[ledger.selected, "file"]) != ([ref.name] if ref else []):
            raise ValueError(f"Recalculate {name}: reference selection changed")
        for f, d in attempts(name):
            ledger_rows.append([name, f.name, d["passed"], f == ref, max(d["rhat"]),
                                min(d["ess"]), d["seconds"]])
    pd.DataFrame(ledger_rows, columns="case file passed selected max_rhat min_ess seconds".split()
                 ).to_csv(OUT / "convergence.csv", index=False)
    for filename in ("joint", "contact_conditioned", "predictive",
                     "intervals", "mcmc_intervals"):
        selected = [d for d in directories if qualified(d.name)]
        pd.concat([pd.read_csv(d / f"{filename}.csv") for d in selected]).to_csv(
            OUT / f"{filename}.csv", index=False
        )
    calibration_table()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["infer", "evaluate", "case", "collect"])
    p.add_argument("dataset", nargs="?")
    a = p.parse_args()
    if a.task == "infer":
        infer(a.dataset)
    elif a.task == "case":
        if a.dataset not in CASES:
            p.error("unknown case")
        output = OUT / "case_scores" / a.dataset
        output.mkdir(parents=True, exist_ok=True)
        evaluate([a.dataset], output)
    elif a.task == "collect":
        collect()
    else:
        evaluate()
