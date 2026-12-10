"""Collect finite-observation uncertainty, budget contrasts and matched reference diagnostics."""

import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from koi97_factorial import BUDGETS, OLD, OUT, REFS, SEEDS, checkpoint
from koi97_factorial_reference import attempts, qualified
from koi97_prior_evaluate import wilson
from scipy.stats import kstest


def read(pattern):
    return pd.concat(
        [pd.read_csv(f) for f in sorted(OUT.glob(pattern))], ignore_index=True
    )


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(149871)
    return tuple(
        np.quantile(
            x[rng.integers(len(x), size=(4000, len(x)))].mean(1), [0.025, 0.975]
        )
    )


def summary():
    uq = read("uq_*.csv.gz")
    joint = read("jointuq_*.csv.gz")
    assert len(joint) == (384 + 64) * 24 and len(uq) == 9 * len(joint)
    imp = read("importance_*.csv")
    assert len(imp) == 24
    for idx, row in imp.iterrows():
        with np.load(
            OUT / f"weights_{row['case']}_{row['arch']}_{row['mode']}.npz"
        ) as draws:
            ratio = np.sort(draws["logweight"])
            for tail in (32, 64, 128):
                imp.loc[idx, f"hill_{tail}"] = np.mean(ratio[-tail:] - ratio[-tail - 1])
            if "reference_ratio" in draws:
                unresolved = (~np.isfinite(draws["reference_ratio"])).sum()
                imp.loc[idx, "unresolved_reference_ratios"] = unresolved
                imp.loc[idx, "ref_above_ratio_max_upper"] = min(
                    1.0, row.ref_above_ratio_max + unresolved / 512
                )
                a, b = wilson(row.core_hits, len(ratio))
                imp.loc[idx, "core_proposal_lo"] = a
                imp.loc[idx, "core_proposal_hi"] = b
    imp.to_csv(OUT / "importance.csv", index=False)
    c = read("comparison_*.csv")
    assert len(c) == 24 * sum(qualified(name) is not None for name in REFS)
    c["cohort"] = np.where(c.block < 2, "primary", "supplement")
    c.to_csv(OUT / "matched.csv", index=False)
    pp = pd.concat(
        [
            pd.read_csv(OUT / f"predictive_{name}.csv")
            for name in REFS
            if qualified(name)
        ],
        ignore_index=True,
    )
    pp["rejected"] = (
        pp.get("rejected", pd.Series(0, index=pp.index)).fillna(0).astype(int)
    )
    for part in ("fold", "event"):
        tail = pp[f"{part}_tail"]
        pp[f"{part}_tail_min"] = np.where(
            pp.rejected == 24, 0, tail * (24 - pp.rejected) / 24
        )
        pp[f"{part}_tail_max"] = pp[f"{part}_tail_min"] + pp.rejected / 24
    pp.to_csv(OUT / "ppc.csv", index=False)
    design = pd.read_csv(OUT / "matched_design.csv").set_index("case")
    recovery = []
    for name in REFS:
        if not qualified(name):
            continue
        quant = pd.read_csv(OUT / f"ref_interval_{name}.csv", index_col=0)
        for param, interval in quant.iterrows():
            truth = design.loc[name, param]
            recovery.append(
                {
                    "case": name,
                    "group": name[:2],
                    "param": param,
                    "truth": truth,
                    "hit68": interval.p16 <= truth <= interval.p84,
                    "hit95": interval.p025 <= truth <= interval.p975,
                    "median_error": interval["median"] - truth,
                    "width68": interval.p84 - interval.p16,
                }
            )
    recovered = pd.DataFrame(recovery)
    recovered.to_csv(OUT / "reference_recovery.csv", index=False)
    common = uq.merge(
        recovered[["case", "param", "hit68", "hit95"]],
        on=["case", "param"],
        suffixes=("", "_ref"),
    )
    for level in (68, 95):
        col = f"hit{level}"
        common[f"disagree{level}"] = common[col] != common[col + "_ref"]
    common.groupby(["arch", "n", "group", "param"])[
        ["hit68", "hit68_ref", "disagree68", "hit95", "hit95_ref", "disagree95"]
    ].mean().to_csv(OUT / "matched_coverage.csv")
    baseline = pp[pp.model == "MCMC"].set_index("case")
    neural = pp[pp.model != "MCMC"].copy()
    neural[["arch", "train_stream", "budget", "optimizer"]] = neural.model.str.split(
        "_", expand=True
    ).values
    neural["group"] = neural.case.str[:2]
    for part in ("fold", "event"):
        neural[f"{part}_tail_difference"] = neural[f"{part}_tail"] - neural.case.map(
            baseline[f"{part}_tail"]
        )
        neural[f"{part}_observed_ratio"] = neural[f"{part}_obs"] / neural.case.map(
            baseline[f"{part}_obs"]
        )
    neural.groupby(["arch", "budget", "group"])[
        [
            "fold_observed_ratio",
            "event_observed_ratio",
            "fold_tail_difference",
            "event_tail_difference",
        ]
    ].median().to_csv(OUT / "predictive_groups.csv")
    refs = []
    for name in REFS:
        selected = qualified(name)
        for f, d in attempts(name):
            refs.append(
                {
                    "case": name,
                    "file": f.name,
                    "passed": d["passed"],
                    "selected": f == selected,
                    "rhat": max(d["rhat"]),
                    "ess": min(d["ess"]),
                    "seconds": d["seconds"],
                }
            )
    pd.DataFrame(refs).to_csv(OUT / "references.csv", index=False)
    keys = ["arch", "n", "rep", "seed", "group"]
    out = []
    for ids, x in uq.groupby(keys + ["param"]):
        base = dict(zip(keys + ["param"], ids))
        for level in (50, 68, 90, 95):
            hits = x[f"hit{level}"].sum()
            out.append(
                dict(
                    **base,
                    level=level,
                    total=len(x),
                    coverage=hits / len(x),
                    lo=wilson(hits, len(x))[0],
                    hi=wilson(hits, len(x))[1],
                    median_abs_error=x.error.abs().median(),
                    median_width68=x.width68.median(),
                    rank_D=kstest(x["rank"], "uniform").statistic,
                )
            )
    pd.DataFrame(out).to_csv(OUT / "marginal_calibration.csv", index=False)
    out = []
    for ids, x in joint.groupby(keys):
        base = dict(zip(keys, ids))
        for level in (50, 68, 90, 95):
            for metric in ("hpd", "ellipsoid"):
                lo = x.hpd_low if metric == "hpd" else x.ellipsoid_rank
                hi = x.hpd_high if metric == "hpd" else x.ellipsoid_rank
                yes = (hi <= level / 100).sum()
                possible = (lo <= level / 100).sum()
                out.append(
                    dict(
                        **base,
                        metric=metric,
                        level=level,
                        total=len(x),
                        coverage=yes / len(x),
                        possible_coverage=possible / len(x),
                        lo=wilson(yes, len(x))[0],
                        hi=wilson(possible, len(x))[1],
                        mean_nll=x.nll.mean(),
                        undefined_draws=x.unresolved_q.sum(),
                        invalid=x.out_of_support.sum(),
                        outside_tolerance=x.outside_tolerance.sum(),
                        rank_D=kstest((lo + hi) / 2, "uniform").statistic,
                    )
                )
    pd.DataFrame(out).to_csv(OUT / "joint_calibration.csv", index=False)
    # Common observations and paired train realizations. Do not count seeds as test cases.
    pairs = []
    blind = uq.query("group=='prior'")
    for (arch, param), x in blind.groupby(["arch", "param"]):
        panel = x.pivot_table(index="case", columns="n", values="hit68")
        for n in BUDGETS[1:]:
            delta = (panel[n] - panel[2048]).to_numpy()
            lo, hi = ci(delta)
            pairs.append(
                {
                    "arch": arch,
                    "param": param,
                    "n": n,
                    "baseline": panel[2048].mean(),
                    "achieved": panel[n].mean(),
                    "achieved_lo": ci(panel[n])[0],
                    "achieved_hi": ci(panel[n])[1],
                    "delta": delta.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
    pd.DataFrame(pairs).to_csv(OUT / "paired_budget.csv", index=False)
    # Differences between seeds at fixed data and vice versa. These describe two realizations.
    variation = []
    for (arch, n), x in joint.query("group=='prior'").groupby(["arch", "n"]):
        means = x.groupby(["rep", "seed"]).nll.mean().unstack()
        dif_data = np.abs(means.loc[1] - means.loc[2]).mean()
        dif_init = np.abs(means[SEEDS[0]] - means[SEEDS[1]]).mean()
        cov = (
            blind.query("arch==@arch and n==@n and param=='depth_sd'")
            .groupby(["rep", "seed"])
            .hit68.mean()
            .unstack()
        )
        variation.append(
            {
                "arch": arch,
                "n": n,
                "data_nll_contrast": dif_data,
                "optimizer_nll_contrast": dif_init,
                "data_coverage_contrast": abs(cov.loc[1] - cov.loc[2]).mean(),
                "optimizer_coverage_contrast": abs(
                    cov[SEEDS[0]] - cov[SEEDS[1]]
                ).mean(),
            }
        )
    pd.DataFrame(variation).to_csv(OUT / "replication_contrasts.csv", index=False)
    # Paired main effects/interaction; retain contributing blocks and raw contrasts.
    effects = []

    def contrast(frame, label, arch, n):
        for terms, signs, effect in (
            (["GI", "NI"], [1, -1], "grazing_interior"),
            (["GB", "NB"], [1, -1], "grazing_boundary"),
            (["NB", "NI"], [1, -1], "boundary_nongrazing"),
            (["GB", "GI"], [1, -1], "boundary_grazing"),
            (["GB", "GI", "NB", "NI"], [1, -1, -1, 1], "interaction"),
        ):
            t = frame.reindex(columns=terms).dropna()
            diff = (t * np.array(signs)).sum(1)
            lo, hi = ci(diff)
            effects.append(
                {
                    "metric": label,
                    "arch": arch,
                    "n": n,
                    "effect": effect,
                    "n_blocks": len(t),
                    "mean": diff.mean(),
                    "lo": lo,
                    "hi": hi,
                    "individual": ";".join(f"{k}:{v:.5g}" for k, v in diff.items()),
                }
            )

    for (arch, n), x in c.groupby(["arch", "n"]):
        contrast(
            x.pivot_table(index="block", columns="group", values="sw"), "SW9", arch, n
        )
    for (arch, n, param), x in uq.query("group!='prior'").groupby(
        ["arch", "n", "param"]
    ):
        contrast(
            x.pivot_table(index="block", columns="group", values="hit68"),
            "coverage68_" + param,
            arch,
            n,
        )
    pd.DataFrame(effects).to_csv(OUT / "factorial_contrasts.csv", index=False)
    fl = read("flags_*.csv")
    primary = c[(c.rep == 1) & (c.n == 8160) & (c.seed == SEEDS[0])]
    flag = fl.merge(
        primary[["case", "arch", "passed", "sw", "floor"]],
        how="left",
        on=["arch", "case"],
    )
    flag.to_csv(OUT / "screening.csv", index=False)
    fc = []
    for arch, sub in flag.groupby("arch"):
        x = sub.dropna(subset=["passed"]).copy()
        fail = ~x.passed.astype(bool)
        for criterion in ("geometry_flag", "weight_flag", "flag"):
            z = x[criterion].astype(bool)
            fc.append(
                {
                    "arch": arch,
                    "criterion": criterion,
                    "n": len(x),
                    "TP": (z & fail).sum(),
                    "FN": (~z & fail).sum(),
                    "FP": (z & ~fail).sum(),
                    "TN": (~z & ~fail).sum(),
                    "flag_rate64": sub[criterion].mean(),
                }
            )
    pd.DataFrame(fc).to_csv(OUT / "screening_performance.csv", index=False)
    root = OUT.parents[1]
    files = set((root / "scripts").glob("koi97_factorial*.py")) | {
        OUT / "design.json",
        OUT / "supplement.json",
        root / "requirements.lock",
        root / "scripts" / "run_koi97_factorial.sh",
        root / "scripts" / "koi97_expanded.py",
        root / "scripts" / "koi97_robust_evaluate.py",
        root / "scripts" / "koi97_ridge.py",
        root / "scripts" / "koi97_projection.py",
        root / "tests" / "test_koi97_factorial.py",
    }
    for source, patterns in (
        (OLD, ("train[12]_*.npz", "validation_*.npz", "R1_*_1_train1_base.pt")),
        (OUT, ("extra*.npz", "block*.npz", "blind_*.npz")),
    ):
        for pattern in patterns:
            files.update(source.glob(pattern))
    files.update(
        checkpoint(a, i, n, z)
        for a in ("MDN", "NSF")
        for i in (1, 2)
        for n in BUDGETS
        for z in SEEDS
    )
    provenance = {
        "python": platform.python_version(),
        "system": platform.platform(),
        "libraries": {
            k: version(k)
            for k in ("numpy", "scipy", "torch", "zuko", "batman-package", "emcee")
        },
        "sha256": {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(files)
        },
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    summary()
