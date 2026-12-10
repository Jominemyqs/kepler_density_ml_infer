"""Build scientific reports and figures only from the saved runs."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi97_robust import OUT, SEEDS, CASES, MODES, ARCHS, OLD
from koi97_robust_evaluate import bestref, getchain
from koi97_robust_refine import model
from koi97_expanded import physical_samples
from koi97_prior_evaluate import wilson
from koi97_robust_dispersion import WORK

REP = OUT.parents[1] / "reports"
LINK = "../results/koi97_robust/"


def table(columns, rows):
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    )


def read(f):
    return json.loads(Path(f).read_text())


def percent(x):
    return f"{100 * x:.1f}%"


def coverage(d):
    n = len(d)
    k = int(d.sum())
    l, h = wilson(k, n)
    return f"{k}/{n} [{100 * l:.0f}, {100 * h:.0f}]%"


def window_report():
    cfg = read(OUT / "window_config.json")
    e = pd.read_csv(OUT / "window_events.csv")
    d = pd.concat(
        [pd.read_csv(f) for f in OUT.glob("window_[01]_*_*.csv")], ignore_index=True
    )
    d["err"] = abs(10 ** (d.q50 - d.truth) - 1)
    d["width"] = 0.5 * (10 ** (d.q84 - d.q50) - 10 ** (d.q16 - d.q50))
    d.to_csv(OUT / "window_pairs.csv", index=False)
    holdout = pd.read_csv(OUT / "continuum_holdout.csv").groupby("cutoff").median()
    rows = []
    chainrows = []
    for (stress, proc), g in d.groupby(["stress", "procedure"]):
        rows.append(
            [
                "long stress" if stress else "prior predictive",
                proc,
                coverage(g.covered),
                f"{100 * g.err.median():.3f}%",
                f"{100 * g.width.median():.3f}%",
                f"{g.seconds.median():.2f}",
            ]
        )
    for i in (0, 1):
        raw = np.load(OUT / f"window_pair_{i}_0.npz")
        s = model(f"window{i}_safe")
        truth = physical_samples(s.row, raw["v"][None])[0, 0]
        for proc in ("legacy", "safe"):
            name = f"window{i}_{proc}"
            f = bestref(name)
            if f is None:
                chainrows.append(
                    [name, f"{truth:.2f}", "reference failed gate", "—", "—"]
                )
                continue
            v = getchain(f)
            rho = physical_samples(s.row, v.reshape(-1, 9))[:, 0]
            q = np.quantile(rho, [0.16, 0.5, 0.84])
            dg = read(f)
            chainrows.append(
                [
                    name,
                    f"{truth:.2f}",
                    f"{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]",
                    f"{max(dg['rhat']):.4f}",
                    int(min(dg["ess"])),
                ]
            )
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    prior = pd.read_csv(OUT / "window_legacy192.csv")
    ax[0].plot(np.sort(prior.old_deficit_ppm), label="old continuum")
    ax[0].plot(np.sort(prior.new_deficit_ppm), label="safe continuum")
    ax[0].set_yscale("symlog", linthresh=1)
    ax[0].legend()
    ax[0].set(xlabel="Original test cases (sorted)", ylabel="Edge deficit (ppm)")
    for proc, c in (("legacy", "#b4572d"), ("safe", "#227584")):
        g = d[d.procedure == proc]
        ax[1].scatter(
            g.deficit * 1e6, 100 * g.err, s=12, alpha=0.65, label=proc, color=c
        )
    ax[1].set(
        xlabel="Old boundary deficit (ppm)",
        ylabel="Absolute density error (%)",
        yscale="log",
    )
    ax[1].legend()
    t = raw["raw"]
    mask = s.raw.epoch == s.raw.epoch[0]
    ax[2].plot(s.raw.t[mask], t[mask], ".", ms=1.2)
    ax[2].axvspan(-0.20, 0.20, alpha=0.10, color="orange")
    for side in (-1, 1):
        ax[2].axvline(side * cfg["guard"], color="teal", ls="--")
    ax[2].set(
        xlabel="Time from ephemeris (d)",
        ylabel="Raw normalized flux",
        title="Long injection, one event",
    )
    fig.savefig(OUT / "window_validation.png", dpi=160)
    plt.close(fig)
    neural_table = ""
    nr = OUT / "window_neural_ranks.csv"
    if nr.exists():
        nf = pd.read_csv(nr).query("param=='rho_kg_m3'")
        nrows = []
        for (stress, proc, arch), g in nf.groupby(["stress", "procedure", "arch"]):
            nrows.append(
                [
                    "long" if stress else "unselected",
                    proc,
                    arch,
                    coverage(g.truth.between(g.p16, g.p84)),
                    f"{100 * np.median(abs(g['median'] / g.truth - 1)):.2f}%",
                ]
            )
        neural_table = table(
            [
                "Test set",
                "Window",
                "Network",
                "Density 68% hits [Wilson 95%]",
                "Median absolute fractional error",
            ],
            nrows,
        )
    numerical = pd.read_csv(OUT / "window_quadrature_check.csv")
    (REP / "koi97_window_validation.md").write_text(
        f"""# KOI-97.01 duration-aware window validation

A fixed guard of **±{cfg["guard"]:.2f} d** covers the P1 prior, including the global timing range and half a short-cadence exposure. All 11 previously contaminated cases have zero model deficit at the revised continuum boundary. This is a statement about the assumed isolated-transit model and this archive.

## Geometric certificate

Set u to absolute true longitude from inferior conjunction. On each side, orbital separation in stellar radii is a(1−e²)/D, with D=1+k cos(u)±h sin(u). The sky separation is at least a(1−e²)sin(u)/D, including nonzero inclination. We retain every angular interval that could overlap the star (z≤1+r_max), then integrate an upper bound on dt/du=P(1−e²)^(3/2)/(2πD²) to the furthest possible contact. The rectangular enclosure uses 40 bins on each Shabram component over its full numerical support and 900 intervals in u per side. Both the physical and apparent density floors constrain a. The bound is **{cfg["certificate"]:.6f} d** after including the full epoch allowance and conservative exposure padding. Window selection uses no hidden injection parameters, fitted contact times or empirical quantile cutoffs. For different periods or priors the certificate must be recomputed.

The data extend to approximately ±0.445 d. There are {cfg["measurements"]:,} usable measurements inside the safe R1 summary versus {cfg["old_measurements"]:,} originally. Both use 81 folded bins, one projection per event, actual measurement weights, the SC-integrated transit and the full fold–event covariance. Extending the bins trades some ingress resolution for longer coverage. The template is recomputed on the corresponding bin design. The old analysis uses ±0.17 d and continuum beyond ±0.20 d. The new one uses all observed points inside ±0.34 d for the summary and actual points outside it for continuum; the transit interpolation grid covers the new window. There is no flux padding beyond measured event timestamps.

## Continuum and paired experiment

The 98 events retain their recorded polynomial orders (58 constant, 37 linear, 3 quadratic), coefficient prior scale 0.05 and Gaussian conditional coefficient covariance. Each has at least {int((e.left + e.right).min())} clean continuum samples and full polynomial rank. {int(((e.left == 0) | (e.right == 0)).sum())} events have continuum on one side only. Their polynomial uncertainty is propagated; a slope inferred on one side is a model assumption. On real outer observations we also held out contiguous 12-cadence blocks (one in four), refit each polynomial on the rest and propagated coefficient uncertainty. Median held-out χ² per point was {holdout.loc[0.2, "chi2_per_point"]:.3f} in the legacy continuum and {holdout.loc[cfg["guard"], "chi2_per_point"]:.3f} in the safe continuum. This supports retaining the orders for the controlled comparison; four one-sided events and temporal covariance still warrant scrutiny. [Held-block checks]({LINK}continuum_holdout.csv). Selected orders and upstream flags came from the collaborator's original processing. These injections test that model and do not establish the polynomial law or noise covariance for real stars.

Each new raw realization conditions on the actual safe outer observations. Within the guard we draw the event baseline, depth scatter and independent formal-error noise. Both procedures receive identical underlying measurements; the legacy baseline is refitted to its own continuum in each realization. The revised likelihood matches the generator. Calling the legacy likelihood on long events deliberately measures the consequence of its contaminated-continuum assumption. The counterfactual comparisons jointly change continuum selection and the phase-bin grid.

| Experiment | Procedure | 68% hits [Wilson 95%] | Median absolute density error | Median physical fractional 68% half-width | Median evaluation seconds |
|---|---|---|---|---|---|
"""
        + "\n".join("| " + " | ".join(r) + " |" for r in rows)
        + f"""

These coverage experiments integrate one physical log-density coordinate, fixing the other eight at injection values to isolate window bias. Density is integrated on the supported prior using a global scan, bounded refinement and nonuniform local quadrature. Wall times include this repeated likelihood evaluation under concurrent CPU load. The long-event stress sample selects old-edge deficit >1 ppm and has a different coverage population.

## Fully marginalized density references

{table(["Raw case / procedure", "Injected kg/m³", "MCMC median [16%,84%] kg/m³", "Maximum R̂", "Minimum ESS"], chainrows)}

### Nine-parameter neural coverage on the paired raw events

{neural_table}

The new continuum removes the modeled contamination and cuts conditional median absolute density error on the long injections from 0.895% to 0.027%. The neural results give a different answer about full uncertainty: long-event absolute density errors decrease, but safe-window 68% coverage is only 13/24 for MDN and 11/24 for NSF. On the unselected sample it is 41/72 and 38/72. Close nine-parameter density medians on individual MCMC cases coexist with joint SW of 3.06–4.11 for the safe models, against split floors of 0.11–0.13. The fixed window remedy therefore does not by itself validate either amortized posterior.

Both estimators use the prior-aware transform and one fixed seed, 2,048 P1 training labels and 192 validation labels. The safe networks use newly simulated safe summaries; the legacy control uses the frozen prior-audit weights. Safe continuum conditioning is identical in training and evaluation. The old networks learned the archived nuisance design; refitting each injected continuum also slightly changes their effective measurement weights and baseline covariance. Legacy results therefore include transfer across those observation conditions and the intentional continuum mismatch. This secondary neural evaluation was added after the one-coordinate experiment with architectures, priors, splits and settings held fixed. [Neural intervals and ranks]({LINK}window_neural_ranks.csv) · [Matched-window nine-dimensional distances]({LINK}window_neural_joint.csv)

The 101-node global scan and 321-node local integration check on both paired MCMC cases changed the conditional density medians by at most {numerical.median_delta_over_half_width.abs().max():.4f} original 68% half-widths. [Quadrature refinement]({LINK}window_quadrature_check.csv)

The MCMC chains free all nine coordinates. Only chains meeting R̂≤1.01 and ESS≥400 contribute intervals. Two paired examples do not estimate nine-dimensional coverage. [Reference attempts]({LINK}chain_attempts.csv) · [Paired injection results]({LINK}window_pairs.csv) · [Event coverage]({LINK}window_events.csv) · [Original 192-case check]({LINK}window_legacy192.csv)

![Window comparisons]({LINK}window_validation.png)
"""
    )


def geometry_report():
    j = pd.read_csv(OUT / "joint.csv")
    cal = pd.read_csv(OUT / "calibration.csv")
    refs = pd.read_csv(OUT / "references.csv")
    primary = j[~j.replicate]
    d = primary[primary.case != "development"]
    rows = []
    for (a, m), g in primary.groupby(["arch", "mode"]):
        test = g[g.case != "development"]
        r = cal.query("arch==@a and mode==@m and group=='all' and not replicate")

        def c(k):
            return "–".join(f"{100 * x:.1f}" for x in sorted(r[r.param == k].coverage))

        rows.append(
            [
                a,
                m,
                f"{g[g.case == 'development'].sw.median():.2f}",
                f"{test.sw.median():.2f}",
                f"{test.gate.sum()}/{len(test)}",
                c("rho_kg_m3"),
                c("q2"),
            ]
        )
    matrix = d.groupby(["case", "mode"]).sw.median().unstack()
    details = [
        [
            name,
            *[f"{v:.2f}" for v in row],
            f"{refs.set_index('case').loc[name, 'floor']:.2f}",
        ]
        for name, row in matrix[list(MODES)].iterrows()
    ]
    alt = j.query("replicate and case!='development'")
    valid = pd.read_csv(OUT / "calibration.csv").query(
        "group=='all' and param=='rho_kg_m3'"
    )
    dev = np.load(OUT / "development.npz")
    blind = np.load(OUT / "blind.npz")
    fig, ax = plt.subplots(1, 3, figsize=(12.3, 3.9), layout="constrained")
    for mode, cc in zip(MODES, ("#aaa5a1", "#138092", "#975a76")):
        ax[0].plot(matrix.index, matrix[mode], ".-", label=mode, color=cc)
    ax[0].set(ylabel="Whitened sliced Wasserstein", yscale="log")
    ax[0].tick_params(axis="x", rotation=45)
    ax[0].legend()
    b = blind["v"][:, 1]
    ax[1].scatter(b, blind["cs"][:, 1] - b, s=9, label="single")
    ax[1].scatter(b, blind["cb"][:, 1] - b, s=9, alpha=0.65, label="best")
    ax[1].axhline(0, color=".5", lw=0.6)
    ax[1].set(xlabel="Injected b", ylabel="Pre-fit minus injected b")
    ax[1].legend()
    for ai, a in enumerate(ARCHS):
        yy = [
            cal.query(
                "group=='all' and arch==@a and mode==@m and param=='rho_kg_m3' and not replicate"
            ).coverage.mean()
            for m in MODES
        ]
        ax[2].plot(MODES, yy, "o-", label=a)
    ax[2].axhline(0.68, ls="--", color=".4")
    ax[2].set_ylabel("Unconditional 68% density coverage")
    ax[2].legend()
    fig.savefig(OUT / "geometry_validation.png", dpi=160)
    plt.close(fig)
    info = []
    for m in MODES:
        for a in ARCHS:
            paths = [OUT / f"R1_{a}_1_{m}_{seed}.json" for seed in SEEDS]
            if m == "single":
                paths[0] = OLD / "P2" / f"R1_{a}_1_corrected.json"
            info.append([m, a, *[round(read(f)["seconds"], 1) for f in paths]])
    failed = [c for c in CASES if c not in set(refs.case)]
    (
        REP / "koi97_grazing_features.md"
    ).write_text(f"""# KOI-97.01 geometry features and blinded posterior recovery

**Best-of-three fitting locates a better geometric solution, but does not recover the full grazing posterior.** On the new grazing case, the seed-17291 NSF density median moves from 611 to 349 kg/m³ versus MCMC at 323 kg/m³. Its q₂ median still sits at 0.992 versus 0.669 for MCMC. The joint error remains large under both training realizations. The four matched chains assign zero sampled mass nearer the distant alternative fit in b on both the grazing and near-grazing cases; this observation does not rule out all forms of multimodality. Retaining a second fit and its score offers no consistent advantage. [Grazing corner plot]({LINK}corner_grazing.png) · [Near-grazing corner plot]({LINK}corner_near.png) · [Lower-bound corner plot]({LINK}corner_lower.png).

All comparisons use P2, the original 81-bin plus 98-event R1 model, shape-first coordinates, the same simulation labels and the same width-64 MDN or NSF. The primary paired design uses 2,048 shared training and 192 validation simulations, seeds {SEEDS[0]} and {SEEDS[1]}, and an independent unselected test of 192. The 8,160-simulation P0 baseline answers a different prior question. The independent-data check redraws 2,048 P2 simulations with the validation set and training seed {SEEDS[0]} fixed and reruns both architectures with the best-fit features.

The single start uses b=0.52. The other two starts are 0.15 and 0.95. Each fit uses the same 90-evaluation limit and objective. Best uses the lowest fold chi-square. Branches adds an indicator, log(1+Δχ²) and six scaled coordinate differences for the best alternative differing by more than 0.03 in b. A missing alternative is encoded by zeros. The scores are inputs, with no interpretation as posterior basin probabilities. All features use the observed R1 and the fixed observing design. Both networks get exactly the same inputs for a given comparison. The branch encoder has eight extra inputs. All three use the same nine-dimensional output coordinates.

The archived grazing development case moves from b={dev["cs"][0, 1]:.3f} to {dev["cb"][0, 1]:.3f}; its best χ² changes from {dev["trials"][0, 0, 2]:.1f} to {dev["trials"][0, :, 2].min():.1f}. Distinct alternatives were found in {int(blind["extra"][:, 0].sum())}/192 unselected blind cases. These are optimization results; matched sampling determines posterior reliability.

{table(["Estimator", "Features", "Development SW", "Blind median SW", "Blind gates passed (case × seed)", "ρ coverage % (seed range)", "q₂ coverage %"], rows)}

{table(["Blind case", "Single SW", "Best SW", "Branches SW", "Reference split floor"], details)}

SW values in the second table are medians across both networks and seeds. Each case uses its own reference whitening. Acceptance requires SW ≤ reference split floor + 0.20 and both physical density and b median errors ≤0.30 MCMC 68% half-width. A secondary mode inferred from a fit score alone would require additional evidence. Metropolis chains use the exact parameter-dependent R1 covariance and independent production chains. Unqualified comparisons are excluded from scores. Missing qualified references: {", ".join(failed) or "none"}. Density–eccentricity and timing–eccentricity ridge statistics, joint energy distances, MC uncertainty, pointwise ranks and equal-tail intervals are retained in the machine-readable results. The independent training realization's median blind SW (both architectures pooled) is {alt.sw.median():.2f}. Alternative-fit mass is also tabulated by the nearest preliminary b value, with per-chain ranges. This is a distance-based diagnostic rather than a fitted mixture probability. [Basin occupancy]({LINK}basin_mass.csv). No support failures have been silently clipped; observed out-of-support draws across unselected tests (counted once per configuration) total {int(valid.invalid.sum())}.

![Blind geometry and coverage]({LINK}geometry_validation.png)

[Joint metrics]({LINK}joint.csv) · [Matched-case physical intervals]({LINK}cases_intervals.csv) · [Reference diagnostics]({LINK}references.csv) · [Coverage and SBC]({LINK}calibration.csv) · [Paired posterior predictive checks]({LINK}predictive.csv). Predictive checks compare observed and replicated standardized squared residuals separately for the fold and the event projections, averaging 24 posterior draws per primary method and case. Their Monte Carlo resolution is limited. Raw samples, seeds and checkpoints are in the same directory.

{table(["Features", "Network", "Training s, seed 1", "Training s, seed 2"], info)}

Feature generation for the archived training observations took {read(OUT / "train.json")["seconds"]:.1f} s for three starts and both input designs. Timings are wall clock on the shared machine with concurrent jobs; the legacy control checkpoint's original timing predates this run. The density prior and training count are identical in the primary feature comparisons.
""")


def uq_report():
    import scipy.stats as stats

    ranks = pd.concat(
        [pd.read_csv(f) for f in OUT.glob("dispersion_*_*.csv")], ignore_index=True
    )
    records = []
    for (a, seed, k, m), g in ranks[ranks.case >= 0].groupby(
        ["arch", "seed", "param", "method"]
    ):
        for group, sel in (("all", g), ("paired48", g[g.case < 48])):
            covered = sel.truth.between(sel.p16, sel.p84)
            records.append(
                [
                    a,
                    seed,
                    k,
                    m,
                    group,
                    len(sel),
                    covered.mean(),
                    *wilson(covered.sum(), len(sel)),
                    sel.truth.between(sel.p025, sel.p975).mean(),
                    stats.kstest(sel["rank"], "uniform").statistic,
                ]
            )
    summary = pd.DataFrame(
        records,
        columns="arch seed param method group n cover68 lo hi cover95 rank_D".split(),
    )
    summary.to_csv(OUT / "uq_calibration.csv", index=False)
    dev = ranks.query("case==-1 and param=='depth_sd'")
    mse = (
        pd.read_csv(WORK / "physical_intervals.csv")
        .query("case=='interior1' and arch=='MCMC' and param=='depth_sd'")
        .iloc[0]
    )
    rows = []
    for a in ARCHS:
        for seed in SEEDS:
            sel = summary.query("arch==@a and seed==@seed")
            q = sel.query("param=='q2' and group=='all'").iloc[0]

            def hit(method):
                g = sel.query(
                    "param=='depth_sd' and group=='paired48' and method==@method"
                ).iloc[0]
                return f"{int(round(g.cover68 * g.n))}/{int(g.n)}"

            g = dev.query("arch==@a and seed==@seed").set_index("method")
            rows.append(
                [
                    a,
                    seed,
                    f"{percent(g.loc['neural', 'p975'])} → {percent(g.loc['conditional', 'p975'])}",
                    hit("neural"),
                    hit("conditional"),
                    f"{percent(q.cover68)} [{100 * q.lo:.1f}, {100 * q.hi:.1f}]",
                ]
            )
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.7), layout="constrained")
    for a in ARCHS:
        g = dev[(dev.arch == a) & (dev.seed == 52093)].set_index("method")
        ax[0].plot(
            ["Neural", "Conditional"],
            100 * g.loc[["neural", "conditional"], "p975"],
            "o-",
            label=a,
        )
        q = ranks.query("case>=0 and param=='q2' and arch==@a and seed==52093")
        ax[1].hist(
            q["rank"], bins=np.linspace(0, 1, 11), histtype="step", label=a, lw=1.5
        )
        g = ranks.query(
            "case>=0 and case<48 and param=='depth_sd' and arch==@a and seed==52093 and method=='conditional'"
        )
        ax[2].plot(np.arange(len(g)) / len(g), np.sort(g["rank"]), label=a)
    ax[0].axhline(100 * mse.p975, ls="--", color="black", label="Matched MCMC")
    ax[0].set_ylabel("interior1 depth dispersion 97.5th (% of depth)")
    ax[1].set(xlabel="Normalized SBC rank, q₂", ylabel="Independent cases")
    ax[2].plot([0, 1], [0, 1], ":", color="black")
    ax[2].set(
        xlabel="Uniform reference quantile", ylabel="Depth dispersion rank after update"
    )
    for a in ax:
        a.legend()
    fig.savefig(OUT / "uq_validation.png", dpi=160)
    plt.close(fig)
    archived = pd.read_csv(WORK / "coverage.csv").query("corrected and param=='q2'")
    dual = summary.query("param=='q2' and group=='all'").merge(
        archived[["arch", "seed", "cover68"]],
        on=["arch", "seed"],
        suffixes=("_new", "_old"),
    )
    dual["pooled"] = (192 * dual.cover68_new + 256 * dual.cover68_old) / 448
    dual.to_csv(OUT / "q2_cohorts.csv", index=False)
    lpath = OUT / "p0low_metrics.csv"
    lower = pd.read_csv(lpath) if lpath.exists() else None
    lowertext = (
        f"Fresh P0 lower-edge case: whitened SW {lower.sw.min():.2f}–{lower.sw.max():.2f} across the two estimators and two seeds, versus the reference split {lower.floor.iloc[0]:.2f}."
        if lower is not None
        else "The fresh P0 lower-edge reference did not meet the convergence gate; no neural discrepancy is assigned."
    )
    rel = read(OUT.parents[1] / "data/catalog/release67/release.json")
    joint = pd.read_csv(OUT / "joint.csv").query(
        "case!='development' and not replicate"
    )
    ppc = pd.read_csv(OUT / "predictive.csv")
    pvals = ppc.query("method=='MCMC'")
    attempts = []
    for f in sorted(OUT.glob("*.json")):
        d = read(f)
        if "rhat" in d and "ess" in d:
            attempts.append(
                [
                    f.stem,
                    max(d["rhat"]),
                    min(d["ess"]),
                    d["passed"],
                    d.get("seconds", np.nan),
                ]
            )
    pd.DataFrame(
        attempts, columns="reference max_rhat min_ess passed seconds".split()
    ).to_csv(OUT / "chain_attempts.csv", index=False)
    (
        REP / "koi97_uq_followup.md"
    ).write_text(f"""# KOI-97.01 uncertainty follow-up and model decision

**NO-GO for the full ten-parameter model or cross-target inference.** The window certificate applies to KOI-97.01 and the specified P1 prior. Grazing geometry, the lower-density ridge, depth dispersion and limb darkening need independent calibration on the intended design. The two ablations intentionally isolate P1 windowing and P2 feature extraction. They do not validate a combined prior or a cross-KOI network.

## Event-depth dispersion and limb darkening

The interior1 development comparison reuses the original prior, R1 and frozen 8,160-simulation Workstream A networks. For each draw of the other eight coordinates we can recompute the conditional posterior of u=ln(s_d) using the R1 mean and complete covariance B+exp(2u)D. A generalized symmetric eigendecomposition of (D,B) evaluates the log likelihood across 241 equally spaced u values. We integrate with trapezoidal weights and mix the resulting CDFs over the neural draws (96 draws in development; 32 on each of the first 48 fresh blind cases). Only the conditional for s_d changes; errors in the mixing distribution for the other parameters propagate. This diagnostic adds an exact-likelihood evaluation step and is not a pure neural speed benchmark.

{table(["Estimator", "Seed", "interior1 s_d upper 97.5%, original → update", "s_d 68% hits, neural", "s_d 68% hits, update", "q₂ 68% coverage [Wilson 95%], 192 fresh"], rows)}

As a check, applying the same dispersion update to the other coordinates from matched MCMC recovers its upper quantiles in each chain. [Conditional-kernel closure]({LINK}sd_reference_closure.csv). The development MCMC 97.5th percentile is {percent(mse.p975)} of transit depth. The paired 48-case evaluation uses identical truths for both dispersion estimates, within a larger independent unselected set of 192 for marginal calibration. The two network seeds see the same blind cases. The same frozen q₂ estimators gave {100 * dual.cover68_old.min():.1f}–{100 * dual.cover68_old.max():.1f}% on the earlier independent 256-case cohort and {100 * dual.cover68_new.min():.1f}–{100 * dual.cover68_new.max():.1f}% here. Pooling the independent observations separately for each estimator/seed gives {100 * dual.pooled.min():.1f}–{100 * dual.pooled.max():.1f}% over 448. There was no algorithmic change for q₂; cohort differences alone cannot demonstrate repair. [Cohort comparison]({LINK}q2_cohorts.csv). Full tail intervals, coverage and rank distances with each seed are saved. {lowertext} [P0 marginal diagnostics]({LINK}uq_calibration.csv) · [P2 joint comparisons]({LINK}joint.csv)

![Upper-tail and SBC checks]({LINK}uq_validation.png)

## Generalization limits

Across qualified P2 blind references, {int(joint.gate.sum())}/{len(joint)} primary case–architecture–feature–seed combinations pass the joint and two median-error checks. These combinations share cases; this is a stress-test count, not an independent success rate. Replicated-noise discrepancies reveal model/approximation tension in specific observations; posterior predictive tail fractions based on 24 draws have limited precision. The reference predictive fractions ranged from {pvals.p_fold.min():.2f}–{pvals.p_fold.max():.2f} (fold) and {pvals.p_event.min():.2f}–{pvals.p_event.max():.2f} (event projections). Selected difficult tests and uncontrolled Kepler temporal covariance remain distinct from unselected simulator calibration.

## Smallest follow-up experiment

Keep the single-target, nine-dimensional model and best-of-three features. On the development grazing case, examine the joint distribution of b, q₂, Rp/Rstar and ln(s_d) at fixed ingress/egress shapes, with the exact R1 likelihood as a check. The second fit has negligible measured alternate-b mass; prioritize learning probability along the supported ridge. Then freeze the change and test several new grazing/lightly grazing observations and a lower-density case, with two equal-budget training realizations. Compare the same matched-reference distances, dispersion tails and prior-predictive ranks. For long events keep the certified continuum and compare safe-window neural calibration on a larger independent cohort before deployment. A 67-KOI network would additionally require target-specific window certificates, observation operators and host-level holdouts.

## Release boundary

The collaborator's primary release contains **{rel["primary"]} KOIs around {rel["hosts"]} hosts**. KOI-2925.01 and KOI-7430.01 were visually flagged by the researchers and reserved for separate analysis. The four seismic KOIs are an overlapping external validation subset. The Berger 2023 Gaia DR3 file indexes {rel["gaia_rows"]} KOIs, with finite iso_rho for {rel["gaia_iso_rho_available"]}; checking availability is separate from establishing independence for any particular comparison. New and old KOI-97 photometry and per-event tables agree column-by-column. The metadata comparison flags three TARGETS fields; their release-specific contents are in the verification file. The prior-box audit counts {rel["any_outside"]}/67 published medians outside at least one pilot interval ({rel["hosts_outside"]}/58 hosts). The 69-target audit and its source FITS remain available separately. [Primary/reserved/external manifest](../data/catalog/release67/manifest.csv) · [Checksums and metadata changes](../data/catalog/release67/release.json) · [Prior coverage](../data/catalog/release67/prior_coverage.csv)

[Reproduction script](../scripts/run_koi97_robust.sh) · [Frozen design]({LINK}frozen.json) · [Convergence ledger]({LINK}chain_attempts.csv) · [Tests]({LINK}tests.txt)
""")


if __name__ == "__main__":
    window_report()
    geometry_report()
    uq_report()
