"""Blind validation of fixed-budget features. Keep chain failures and invalid draws."""

import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import kstest
from koi97_robust import OUT, OLD, CASES, ARCHS, SEEDS, design, samples
from koi97_prior_audit import valid
from koi97_expanded import physical_samples, NAMES
from koi97_bench_compare import comparisons
from koi97_prior_evaluate import wilson
from koi97_bench_corners import corner
import matplotlib.pyplot as plt


def infer(mode, rep):
    s = design("P2")
    rows = []
    for split in ("development", "cases", "blind"):
        d = dict(np.load(OUT / (split + ".npz")))
        names = (
            ("development",)
            if split == "development"
            else CASES
            if split == "cases"
            else tuple(range(len(d["v"])))
        )
        for seed in SEEDS[:1] if rep else SEEDS:
            for arch in ARCHS:
                draws = samples(
                    s, mode, arch, seed, d, 512 if split == "blind" else 2048, rep
                )
                label = f"{mode}_{arch}_{seed}" + ("_rep" if rep else "")
                if split != "blind":
                    np.savez_compressed(
                        OUT / f"samples_{split}_{label}.npz", **dict(zip(names, draws))
                    )
                for name, v, x in zip(names, d["v"], draws):
                    ok = valid(s, x)
                    truth = physical_samples(s.row, v[None])[0]
                    if not np.isfinite(x).all():
                        raise FloatingPointError(f"invalid draw in {label}/{name}")
                    p = physical_samples(s.row, x)
                    q = np.quantile(p, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
                    for j, param in enumerate(NAMES):
                        rows.append(
                            (
                                split,
                                name,
                                mode,
                                arch,
                                seed,
                                rep,
                                param,
                                truth[j],
                                *q[:, j],
                                (p[:, j] < truth[j]).mean(),
                                int((~ok).sum()),
                                v[1] > 1 - v[2],
                                v[2],
                            )
                        )
    pd.DataFrame(
        rows,
        columns="split case mode arch seed replicate param truth p025 p16 median p84 p975 rank invalid grazing radius".split(),
    ).to_csv(OUT / ("ranks_" + mode + ("_rep" if rep else "") + ".csv.gz"), index=False)


def bestref(name):
    if name == "development":
        file = OLD / "P2/grazing_profile4800.json"
        return file
    trials = [
        (f, json.loads(f.read_text()))
        for f in OUT.glob(name + "_*.json")
        if "rhat" in json.loads(f.read_text())
    ]
    good = [(f, d) for f, d in trials if d["passed"]]
    return max(good, key=lambda item: min(item[1]["ess"]))[0] if good else None


def getchain(f):
    with np.load(f.with_suffix(".npz")) as d:
        return d["v"] if "v" in d else d["chain"]


def predictive(s, y, chain, *, report_rejected=False):
    # Paired posterior predictive discrepancies under the identical summary likelihood.
    rng = np.random.default_rng(61981)
    vals = []
    for v in chain.reshape(-1, 9)[rng.integers(chain.size // 9, size=24)]:
        try:
            mu, b, c, var = s.gaussian(v)
        except ValueError as exc:
            if not report_rejected or str(exc) != "physical log density outside prior":
                raise
            continue
        observed = s.independent_coordinates(y - mu)
        sim = s.independent_coordinates(s.simulate_pair(v, rng)[1] - mu)

        def stats(parts):
            fold, ev = parts
            return np.array([np.mean(fold**2 / np.diag(b)), np.mean(ev**2 / var)])

        obs, rep = stats(observed), stats(sim)
        vals.append([*obs, *rep, *(rep >= obs)])
    average = np.mean(vals, axis=0) if vals else np.full(6, np.nan)
    return (average, 24 - len(vals)) if report_rejected else average


def evaluate():
    s = design("P2")
    results = []
    refs = []
    ppcs = []
    intervals = []
    basins = []
    for name in ("development", *CASES):
        f = bestref(name)
        if f is None:
            continue
        data = np.load(
            OLD / "P2/grazing.npz" if name == "development" else OUT / (name + ".npz")
        )
        truth = physical_samples(s.row, data["v"][None])[0]
        y = data["y"]
        v = getchain(f)
        p = physical_samples(s.row, v.reshape(-1, 9)).reshape(v.shape)
        floor = comparisons(p[:2], p[2:], 7211)["sw"]
        diag = json.loads(f.read_text())
        refs.append(
            dict(
                case=name,
                path=str(f.relative_to(OUT.parent)),
                rhat=max(diag["rhat"]),
                ess=min(diag["ess"]),
                floor=floor,
            )
        )

        split = "development" if name == "development" else "cases"
        with np.load(OUT / (split + ".npz")) as featureset:
            trials = featureset["trials"][
                0 if name == "development" else CASES.index(name)
            ]
        first = trials[np.argmin(trials[:, 2])]
        distinct = trials[abs(trials[:, 1] - first[1]) > 0.03]

        def record(label, raw):
            if len(distinct):
                alt = distinct[np.argmin(distinct[:, 2])]
                b = raw[..., 1]
                near = abs(b - alt[1]) < abs(b - first[1])
                by_chain = np.atleast_1d(near.mean(axis=-1))
                basins.append(
                    dict(
                        case=name,
                        method=label,
                        b_best=first[1],
                        b_alt=alt[1],
                        delta_chi2=alt[2] - first[2],
                        p_alt=near.mean(),
                        chain_min=by_chain.min(),
                        chain_max=by_chain.max(),
                    )
                )
            z = physical_samples(s.row, raw.reshape(-1, 9))
            for j, k in enumerate(NAMES):
                intervals.append(
                    [
                        name,
                        label,
                        k,
                        *np.quantile(z[:, j], [0.025, 0.16, 0.5, 0.84, 0.975]),
                        truth[j],
                    ]
                )

        record("MCMC", v)
        ppcs.append([name, "MCMC", *predictive(s, y, v)])
        q = np.quantile(p.reshape(-1, 9)[:, 1], [0.16, 0.5, 0.84])
        split = "development" if name == "development" else "cases"
        viz = {"MCMC": p.reshape(-1, 9)}
        for path in sorted(OUT.glob(f"samples_{split}_*.npz")):
            mode, arch, seed, *rep = path.stem.split("_")[2:]
            with np.load(path) as d:
                vv = d[name]
            z = physical_samples(s.row, vv)
            label = "_".join([mode, arch, seed, *rep])
            record(label, vv)
            metric = comparisons(p, z, 7211)
            bshift = (np.median(z[:, 1]) - q[1]) / ((q[2] - q[0]) / 2)
            results.append(
                dict(
                    case=name,
                    mode=mode,
                    arch=arch,
                    seed=seed,
                    replicate=bool(rep),
                    b_shift=bshift,
                    floor=floor,
                    gate=(
                        metric["sw"] <= floor + 0.20
                        and abs(metric["rho_shift"]) <= 0.30
                        and abs(bshift) <= 0.30
                    ),
                    **metric,
                )
            )
            if seed == str(SEEDS[0]) and not rep:
                ppcs.append([name, label, *predictive(s, y, vv)])
                if arch == "NSF":
                    viz[mode] = z
        if name in ("development", "grazing", "near", "lower"):
            fig = corner(
                viz,
                truth,
                [0, 1, 2, 4],
                f"P2 {name}  ·  matched reference and NSF, seed {SEEDS[0]}",
                colors=dict(
                    MCMC="black", single="#ba6229", best="#3974ad", branches="#5c9461"
                ),
            )
            fig.savefig(OUT / f"corner_{name}.png", dpi=140)
            plt.close(fig)
    pd.DataFrame(results).to_csv(OUT / "joint.csv", index=False)
    pd.DataFrame(basins).to_csv(OUT / "basin_mass.csv", index=False)
    pd.DataFrame(refs).to_csv(OUT / "references.csv", index=False)
    pd.DataFrame(
        intervals, columns="case method param p025 p16 median p84 p975 truth".split()
    ).to_csv(OUT / "cases_intervals.csv", index=False)
    pd.DataFrame(
        ppcs,
        columns="case method obs_fold obs_event rep_fold rep_event p_fold p_event".split(),
    ).to_csv(OUT / "predictive.csv", index=False)
    ranks = pd.concat([pd.read_csv(f) for f in OUT.glob("ranks_*.csv.gz")])
    ranks = ranks[ranks.split == "blind"].copy()
    geometry = {}
    for split in ("blind", "cases"):
        with np.load(OUT / (split + ".npz")) as data:
            vals = []
            for idx, v in enumerate(data["v"]):
                p = physical_samples(s.row, v[None])[0]
                formal = np.linalg.norm((s.mean_curve(v) - 1) / s.s)
                vals.append(
                    dict(
                        case=idx if split == "blind" else CASES[idx],
                        snr_formal=formal,
                        rho=p[0],
                        b=p[1],
                        radius=p[2],
                        grazing=p[1] > 1 - p[2],
                        depth_sd=p[-1],
                    )
                )
            geometry[split] = pd.DataFrame(vals)
            geometry[split].to_csv(OUT / (split + "_geometry.csv"), index=False)
    snr = geometry["blind"].set_index("case").snr_formal
    ranks["snr"] = ranks["case"].astype(int).map(snr)
    q25, q75 = snr.quantile([0.25, 0.75])
    rows = []
    for keys, d in ranks.groupby(["mode", "arch", "seed", "replicate", "param"]):
        for group, g in (
            ("all", d),
            ("grazing", d[d.grazing]),
            ("nongrazing", d[~d.grazing]),
            ("low_snr", d[d.snr <= q25]),
            ("high_snr", d[d.snr >= q75]),
        ):
            cover = g["truth"].between(g.p16, g.p84)
            n = len(g)
            rows.append(
                [
                    *keys,
                    group,
                    n,
                    cover.mean(),
                    *wilson(cover.sum(), n),
                    g["truth"].between(g.p025, g.p975).mean(),
                    kstest(g["rank"], "uniform").statistic,
                    g.invalid.sum(),
                ]
            )
    pd.DataFrame(
        rows,
        columns="mode arch seed replicate param group n coverage lo hi coverage95 rank_D invalid".split(),
    ).to_csv(OUT / "calibration.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["infer", "metrics"])
    p.add_argument("mode", nargs="?")
    p.add_argument("--replicate", action="store_true")
    a = p.parse_args()
    if a.task == "infer":
        infer(a.mode, a.replicate)
    else:
        evaluate()
