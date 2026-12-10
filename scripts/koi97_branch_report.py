"""Paired branch and within-branch diagnostics from frozen proposals and independent chains."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi97_bench_corners import corner
from koi97_branch_proposal import ARCHS, CASES, METHODS, OUT, PREVIOUS, getobs
from koi97_branch_seeds import score as score_seeds
from koi97_expanded import NAMES as PARAMETERS
from koi97_expanded import physical_samples
from koi97_factorial import experiment
from koi97_factorial_importance import weights
from koi97_factorial_metrics import Reference, quantiles
from koi97_factorial_reference import attempts, qualified
from koi97_robust_evaluate import getchain

NAMES = ("GI01", *CASES)


def table(frame):
    def fmt(x):
        if pd.isna(x):
            return "—"
        return f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x)

    return "\n".join(
        ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
        + [
            "| " + " | ".join(map(fmt, r)) + " |"
            for r in frame.itertuples(index=False, name=None)
        ]
    )


def conditioning(s, name, file):
    chain = getchain(file)
    side = chain[:, :, 1] + chain[:, :, 2] > 1
    rows = []
    for flag in (False, True):
        indexes = [np.flatnonzero(row == flag) for row in side]
        count = min(map(len, indexes))
        if count < 128:
            continue
        # Even time spacing within each restricted chain for a balanced reference.
        subset = np.stack(
            [
                x[i[np.linspace(0, len(i) - 1, min(count, 2048)).astype(int)]]
                for x, i in zip(chain, indexes)
            ]
        )
        ref = Reference(s, subset)
        for arch in ARCHS:
            for method in METHODS:
                with np.load(OUT / f"{name}_{arch}_{method}.npz") as f:
                    take = (f["v"][:, 1] + f["v"][:, 2] > 1) == flag
                    p = physical_samples(s.row, f["v"][take])
                    lw = f["logweight"][take]
                info = {
                    "case": name,
                    "arch": arch,
                    "method": method,
                    "grazing": flag,
                    "reference_probability": (side == flag).mean(),
                    "min_ref_chain": count,
                    "draws_in_branch": len(lw),
                }
                if len(p) >= 32:
                    info["raw_branch_sw"] = ref.score(p)["sw"]
                    if np.isfinite(lw).any():
                        w = weights(lw)
                        info["branch_ess"] = 1 / (w @ w)
                        info["weighted_branch_sw"] = ref.score(p, w)["sw"]
                rows.append(info)
    return rows


def plots(s, score):
    labels = {
        "legacy": "Original",
        "winner": "Best anchor",
        "mixture": "Branch mixture",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.9), layout="constrained")
    for j, metric in enumerate(["raw_grazing", "ess", "raw_sw"]):
        for i, arch in enumerate(ARCHS):
            ax = axes[i, j]
            for name in CASES:
                g = (
                    score[(score["case"] == name) & (score.arch == arch)]
                    .set_index("method")
                    .reindex(METHODS)
                )
                if metric == "raw_grazing":
                    value = abs(g.raw_grazing - g.ref_grazing)
                else:
                    value = g[metric]
                if not np.isfinite(value).any():
                    continue
                ax.plot(
                    range(3),
                    value,
                    marker="o" if name[0] == "G" else "s",
                    ms=3.8,
                    color=("#ac5739" if name[0] == "G" else "#277890"),
                    alpha=0.67,
                    linestyle="--" if name[1] == "B" else "-",
                )
            ax.set_xticks(range(3), [labels[m] for m in METHODS], fontsize=8)
            ax.set_title(
                arch
                + " · "
                + [
                    "Grazing probability error",
                    "Exact-weight ESS / 2,048",
                    "Nine-dimensional distance",
                ][j],
                fontsize=10,
            )
            if j:
                ax.set_yscale("log")
            if j == 1:
                ax.axhline(100, color=".45", ls=":", lw=1)
    fig.savefig(OUT / "branch_blind.png", dpi=165)
    plt.close(fig)
    return corner_plots(s, ("GI01", "GI20", "GI21"))


def corner_plots(s, names):
    links = []
    for name in names:
        file = qualified(name, PREVIOUS if name == "GI01" else OUT)
        if not file:
            continue
        p = physical_samples(s.row, getchain(file).reshape(-1, 9))
        truth = physical_samples(s.row, getobs(name)["v"][None])[0]
        for arch in ARCHS:
            samples = {"MCMC": p}
            for method, label in [
                ("legacy", "Original"),
                ("winner", "Best anchor"),
                ("mixture", "Branch mixture"),
            ]:
                with np.load(OUT / f"{name}_{arch}_{method}.npz") as d:
                    samples[label] = physical_samples(s.row, d["v"])
            fig = corner(
                samples,
                truth,
                [0, 1, 2, 4],
                f"{name}  ·  {arch}  ·  unweighted proposals",
                colors={
                    "MCMC": "#222222",
                    "Original": "#cc805c",
                    "Best anchor": "#536094",
                    "Branch mixture": "#087869",
                },
            )
            a = fig.axes[2 * 4 + 1]
            x = a.get_xlim()
            y = a.get_ylim()
            line = np.array([max(x[0], 1 - y[1]), min(x[1], 1 - y[0])])
            if np.diff(line)[0] > 0:
                a.plot(line, 1 - line, "--", lw=0.8, color=".5")
            path = f"corner_{name}_{arch}.png"
            fig.savefig(OUT / path, dpi=150)
            plt.close(fig)
            links.append(f"[{name} {arch}](../results/koi97_branch_proposal/{path})")
    return " · ".join(links)


def intervals(s, name, rf):
    levels = [0.025, 0.16, 0.5, 0.84, 0.975]
    truth = physical_samples(s.row, getobs(name)["v"][None])[0]

    def summarize(v, w, estimator, method):
        p = physical_samples(s.row, v)
        q = quantiles(p, w, levels)
        return [
            {
                "case": name,
                "estimator": estimator,
                "method": method,
                "param": param,
                "truth": truth[j],
                **dict(zip(("p025", "p16", "median", "p84", "p975"), q[:, j])),
                "density_fractional_halfwidth": (q[3, j] - q[1, j]) / (2 * q[2, j])
                if j == 0
                else np.nan,
            }
            for j, param in enumerate(PARAMETERS)
        ]

    rows = (
        summarize(getchain(rf).reshape(-1, 9), None, "MCMC", "reference") if rf else []
    )
    for arch in ARCHS:
        for method in METHODS:
            with np.load(OUT / f"{name}_{arch}_{method}.npz") as f:
                rows.extend(summarize(f["v"], None, arch, method))
                rows.extend(
                    summarize(f["v"], weights(f["logweight"]), arch, method + "_IS")
                )
    return rows


def main():
    s = experiment()
    all_scores = []
    chains = []
    branch = []
    designs = []
    allocations = []
    mass_checks = []
    interval_rows = []
    for name in NAMES:
        directory = PREVIOUS if name == "GI01" else OUT
        rf = qualified(name, directory)
        if (
            name != "GI01"
            and not rf
            and not (OUT / f"{name}_transport9600.json").exists()
        ):
            raise RuntimeError("reference still running for " + name)
        g = pd.read_csv(OUT / f"scores_{name}.csv")
        assert len(g) == 6
        all_scores.append(g)
        for f, d in attempts(name, directory):
            trial = getchain(f)
            masses = (trial[..., 1] + trial[..., 2] > 1).mean(1)
            chains.append(
                {
                    "case": name,
                    "attempt": f.name,
                    "selected": f == rf,
                    "max_rhat": max(d["rhat"]),
                    "min_ess": min(d["ess"]),
                    "seconds": d.get("seconds"),
                    "min_chain_grazing": masses.min(),
                    "max_chain_grazing": masses.max(),
                    "pooled_median_b": np.median(trial[..., 1]),
                    "pooled_median_r": np.median(trial[..., 2]),
                }
            )
        if rf:
            branch.extend(conditioning(s, name, rf))
            chain = getchain(rf)
            grazing = chain[..., 1] + chain[..., 2] > 1
            chain_p = grazing.mean(1)
            for arch in ARCHS:
                for method in METHODS:
                    with np.load(OUT / f"{name}_{arch}_{method}.npz") as d:
                        halves = np.split(d["v"][:, 1] + d["v"][:, 2] > 1, 2)
                        hw = [weights(lw) for lw in np.split(d["logweight"], 2)]
                        estimates = [float(w @ events) for w, events in zip(hw, halves)]
                    mass_checks.append(
                        {
                            "case": name,
                            "arch": arch,
                            "method": method,
                            **{f"chain{j + 1}": p for j, p in enumerate(chain_p)},
                            "reference_chain_range": np.ptp(chain_p),
                            "half1": estimates[0],
                            "half2": estimates[1],
                            "half_difference": abs(estimates[0] - estimates[1]),
                        }
                    )
        interval_rows.extend(intervals(s, name, rf))
        obs = getobs(name)
        designs.append(
            {
                "case": name,
                "development": name == "GI01",
                "SNR": obs["snr"],
                "density": physical_samples(s.row, obs["v"][None])[0, 0],
                "b": obs["v"][1],
                "r": obs["v"][2],
            }
        )
        a = pd.read_csv(OUT / f"anchors_{name}.csv")
        alloc = json.loads((OUT / f"allocations_{name}.json").read_text())
        for method, weights_ in alloc.items():
            for anchor, p in weights_.items():
                row = a[a.anchor == anchor].iloc[0].to_dict()
                allocations.append(dict(case=name, method=method, fraction=p, **row))
    score = pd.concat(all_scores, ignore_index=True)
    score["grazing_error_raw"] = abs(score.raw_grazing - score.ref_grazing)
    score["grazing_error_is"] = abs(score.is_grazing - score.ref_grazing)
    score.to_csv(OUT / "comparison.csv", index=False)
    bc = pd.DataFrame(branch)
    intervals_frame = pd.DataFrame(interval_rows)
    intervals_frame.to_csv(OUT / "physical_intervals.csv", index=False)
    dev_density = intervals_frame.query(
        "case == 'GI01' and param == 'rho_kg_m3' and estimator in ['MCMC','NSF'] and method in ['reference','legacy','winner','mixture_IS']"
    )[["estimator", "method", "p16", "median", "p84"]]
    mass_checks = pd.DataFrame(mass_checks)
    mass_checks.to_csv(OUT / "grazing_probability_diagnostics.csv", index=False)
    bc.to_csv(OUT / "conditional.csv", index=False)
    refs = pd.DataFrame(chains)
    refs.to_csv(OUT / "reference_attempts.csv", index=False)
    design = pd.DataFrame(designs)
    design.to_csv(OUT / "observations.csv", index=False)
    alloc = pd.DataFrame(allocations)
    alloc.to_csv(OUT / "anchors_used.csv", index=False)
    active = alloc[
        (alloc["case"] != "GI01")
        & (alloc.method == "mixture")
        & (alloc.fraction > np.where(alloc.anchor == "legacy", 0.125, 0))
    ]
    both = active.groupby("case").grazing.nunique()
    two_sides = ", ".join(both[both == 2].index)
    rt = pd.concat([pd.read_csv(OUT / f"roundtrip_{n}.csv") for n in NAMES])
    rt.to_csv(OUT / "roundtrip.csv", index=False)
    c = score[score["case"] != "GI01"]
    compared = c[c.ref_grazing.notna()]
    n = compared["case"].nunique()
    score_seeds()
    repeated = pd.read_csv(OUT / "seed_sensitivity.csv")
    sr = (
        repeated[repeated["case"] != "GI01"]
        .groupby(["arch", "train", "seed", "method"])
        .agg(passes=("passed", "sum"), sw=("sw", "median"))
        .reset_index()
    )
    seed_table = (
        sr.groupby(["arch", "method"])
        .agg(
            checkpoints=("passes", "size"),
            min_cases_passed=("passes", "min"),
            max_cases_passed=("passes", "max"),
            min_median_SW=("sw", "min"),
            max_median_SW=("sw", "max"),
        )
        .reset_index()
    )
    med = (
        compared.groupby(["arch", "method"], sort=False)
        .agg(
            cases=("case", "size"),
            branch_error=("grazing_error_raw", "median"),
            raw_SW=("raw_sw", "median"),
            IS_SW=("is_sw", "median"),
            ESS=("ess", "median"),
            raw_pass=("raw_passed", "sum"),
            stable_match=("validated", "sum"),
        )
        .reset_index()
    )
    m = compared[compared.method == "mixture"].copy()
    subgroup = compared.copy()
    subgroup["truth_geometry"] = np.where(
        subgroup["case"].str.startswith("G"), "grazing", "non-grazing"
    )
    subgroup = (
        subgroup.groupby(["truth_geometry", "method"], sort=False)
        .agg(
            observations=("case", "nunique"),
            comparisons=("arch", "size"),
            pure_neural_pass=("raw_passed", "sum"),
            stable_corrected_pass=("validated", "sum"),
        )
        .reset_index()
    )
    old = compared[compared.method == "legacy"].set_index(["case", "arch"])
    winner = compared[compared.method == "winner"].set_index(["case", "arch"])
    mix = m.set_index(["case", "arch"])

    def improvement(new, field, reference=old):
        return int((new[field] < reference[field] - 1e-9).sum())

    paired = pd.DataFrame(
        {
            "legacy_sw": old.raw_sw,
            "winner_sw": winner.raw_sw,
            "mixture_sw": mix.raw_sw,
            "legacy_branch_error": old.grazing_error_raw,
            "winner_branch_error": winner.grazing_error_raw,
            "mixture_branch_error": mix.grazing_error_raw,
            "legacy_ess": old.ess,
            "winner_ess": winner.ess,
            "mixture_ess": mix.ess,
        }
    ).reset_index()
    paired.to_csv(OUT / "paired.csv", index=False)
    pp = m[
        [
            "case",
            "arch",
            "ref_grazing",
            "raw_grazing",
            "is_grazing",
            "ess",
            "raw_sw",
            "is_sw",
            "stable",
            "validated",
        ]
    ].copy()
    rr = (
        rt[rt["case"] != "GI01"]
        .groupby("arch")[["n", "open_support", "finite_roundtrip", "above_1e_5"]]
        .sum()
        .reset_index()
    )
    dev = score[score["case"] == "GI01"][
        [
            "arch",
            "method",
            "raw_grazing",
            "ess",
            "raw_sw",
            "is_sw",
            "unresolved",
            "validated",
        ]
    ]
    condition = (
        bc[(bc["case"] != "GI01") & (bc.reference_probability >= 0.50)]
        .groupby(["arch", "method"], sort=False)
        .agg(
            scored=("raw_branch_sw", "count"),
            conditional_SW=("raw_branch_sw", "median"),
            conditional_ESS=("branch_ess", "median"),
        )
        .reset_index()
    )
    shifts = ["rho_shift", "b_shift", "r_shift", "q2_shift", "sd_shift"]
    displacement = []
    for (arch, method), g in compared.groupby(["arch", "method"]):
        displacement.append(
            {
                "arch": arch,
                "method": method,
                **{
                    key.split("_shift")[0]: g["raw_" + key].abs().median()
                    for key in shifts
                },
            }
        )
    pics = plots(s, score)
    qualified_names = set(compared["case"])
    missing = ", ".join(x for x in CASES if x not in qualified_names) or "none"
    validation = int(m.validated.sum())
    score_decision = (
        "NO-GO"
        if validation != 2 * len(CASES)
        else "CONDITIONAL GO for a larger validation study"
    )
    gi21_comment = ""
    gi21 = m.loc[(m["case"] == "GI21") & (m.arch == "NSF")]
    if len(gi21):
        g = gi21.iloc[0]
        fits = pd.read_csv(OUT / "anchors_GI21.csv").set_index("anchor")
        delta = abs(
            fits.at["side_N", "target_proxy"] - fits.at["side_G", "target_proxy"]
        )
        gi21_comment = (
            f"On GI21, the opposite-side physical fits differed by {delta:.2f} native log-target units on the scan. "
            f"The matched MCMC grazing probability was {g.ref_grazing:.3f}, compared with {g.raw_grazing:.3f} for the raw NSF mixture. "
            "A branch probability integrates over the volume around the fit."
        )
    source = "../results/koi97_branch_proposal/"
    report = f"""# KOI-97.01 · Testing competing transit geometries

**{score_decision}.** At the predeclared budget of 2,048 proposal draws, the importance-corrected branch mixture passed all reliability checks in {validation}/{len(m)} scored case–architecture comparisons. {n}/8 blind observations had qualified matched references. Two independent SNR-matched quartets are too small for a population failure-rate estimate.

## Single development case

The old GI01 folded fit has χ² 454.80 and places b+r at 0.874. Restarting the same broad optimizer from the physically bounded limb fit yields χ² 74.21 with b+r=1.033. The separately constrained non-grazing solution has χ² 140.52. At the development observation all matched MCMC samples are grazing. Each row uses the same training realization and optimizer seed, so baseline branch probabilities can differ from the previous four-checkpoint median.

{table(dev)}

For this synthetic case, the physical density illustrates the remaining within-branch error. Even when the single-anchor NSF assigns almost every draw to grazing geometry, its density median is displaced from the reference. Intervals below are equal-tailed and measured in kg/m³; the weighted mixture failed the predeclared stability checks.

{table(dev_density)}

## Blind test

We froze the training-dataset-1, seed-17291 MDN and NSF checkpoints from 8,160 simulations. The P2 prior, nine-parameter physical model, 98-event short-cadence R1 Gaussian likelihood, ±0.34-day windows and all neural weights are shared across all proposals. The two new blocks use unused indices 20 and 21 of the archived generator. Both contain non-grazing and grazing interior observations and the corresponding density boundary (lower in 20, upper in 21). Formal matched-filter SNRs are {design[design["case"] == "NI20"].SNR.iloc[0]:.0f} and {design[design["case"] == "NI21"].SNR.iloc[0]:.0f}. Geometry and density truth labels enter only evaluation. The independent reference sampler uses the archived geometry-specific coordinate chart for proposal efficiency; every chain targets the same full P2 and R1 posterior. Reference selection requires maximum split R̂ ≤1.01 and minimum ESS ≥400. Unqualified cases: {missing}.

{table(med)}

These medians are over qualified observations; the two architectures share cases. Across {len(m)} matched case–architecture comparisons, the new single best anchor decreased raw joint distance in {improvement(winner, "raw_sw")} and the mixture decreased it in {improvement(mix, "raw_sw")}. The mixture decreased absolute raw grazing-probability error in {improvement(mix, "grazing_error_raw")}. Equalities count as ties. The full per-case table distinguishes raw proposal probability, normalized importance-weight probability and effective sample count. SW is the reference-whitened sliced Wasserstein distance in nine dimensions; each observation has its own split-chain sampling floor. [Paired comparisons]({source}paired.csv) · [Density, impact, radius, q₂ and depth-dispersion median errors]({source}comparison.csv).

{table(pp)}

The likelihood scan retained both fitted geometries in {int((both == 2).sum())}/8 observations ({two_sides}). {gi21_comment}

{table(subgroup)}

The subgroup labels refer to simulated geometry. They are available when scoring these experiments. Applying this split to a new observed system would require a separately validated observational criterion.

The largest between-chain range in grazing probability on a scored blind observation was {mass_checks[mass_checks["case"] != "GI01"].reference_chain_range.max():.3f}. Within the mixture the largest difference between independent importance half-batches was {mass_checks[(mass_checks["case"] != "GI01") & (mass_checks.method == "mixture")].half_difference.max():.3f}. A sampled mass of zero or one records which side the finite chains visited. [Individual chain and half-batch probabilities]({source}grazing_probability_diagnostics.csv).

### Frozen checkpoint sensitivity

The networks were trained with the original winning-fit features. Evaluating a frozen network at another fit changes both the input features and the physical-coordinate map. Its raw output is therefore a candidate proposal for this experiment. The numerical comparison measures the effect of that substitution; it does not establish how an estimator trained on branch-conditioned examples would perform.

Before any fresh matched-reference outcome was available, we added a secondary raw-proposal check with the other three existing 8,160-simulation checkpoints per architecture. The two independent training datasets and two optimizer seeds share the blind observations, the three proposal definitions and the posterior sampling seeds. Each range below spans four paired checkpoints. The exact-weight acceptance decision uses the original designated checkpoint only. [Secondary configuration]({source}seed_sensitivity.json) · [Per-case replicate results]({source}seed_sensitivity.csv).

{table(seed_table)}

![Matched blind comparisons. Orange circles indicate grazing truths, blue squares non-grazing. Dashed lines mark density boundaries.](../results/koi97_branch_proposal/branch_blind.png)

## How the proposals and checks work

1. **Original.** Replay the existing three-start broad folded fit, including its original feature vector and inverse map.
2. **Best anchor.** Add the best of three physically bounded limb fits, restart the broad optimizer from that solution, and fit each side of b+r=1 with valid b, radius and quadratic limb coefficients. Map the fit Jacobian into the original coordinates before computing the same local Fisher preconditioner. Rank anchors by the best of five exact native R1 log-target evaluations scanning standardized eclipse k, with h fixed at its measurement and depth dispersion fixed to its event-proxy median. This finite scan can miss high-mass regions. Its score supplies a proposal center, not integrated branch evidence.
3. **Branch mixture.** Keep the best candidate on each side within 12.5 log-target units of the best. Allocate 1/8 of draws to the original neural proposal and divide the other 7/8 equally among retained sides. When the scan has no feasible anchor, the fallback is the original proposal. Each component can generate points on both sides. The fractions govern sampling efficiency and do not impose any branch probability on the physical posterior.
4. **Exact-likelihood correction.** In each independent half, draw fixed integer counts from the mixture. The sampling density in the denominator sums **all** component densities at each draw, using the full physical-coordinate Jacobians. Evaluate the numerator under the original P2 measure and exact R1 likelihood. Unsmoothed relative weights, two independent halves, raw tail fits and unresolved density counts are saved. A zero or tiny sample weight cannot establish a missing mode's true mass.
5. **Acceptance.** Raw and weighted joint checks require SW ≤ the split-chain floor +0.20, and stellar-density and b median errors ≤0.30 reference 68% half-widths. Corrected validation additionally requires both halves to pass; ≥100 pooled and ≥30 per-half importance ESS; each half's largest weight ≤0.10; raw Pareto k<0.7; resolved densities; and grazing mass within 0.10 of MCMC. IS_SW values for unstable rows are diagnostic estimates only.

## Within-branch shape and numerical limits

The chart scan considers up to 25 exact target evaluations per observation and is shared between architectures. The importance diagnostic requires a further 2,048 exact target evaluations per case, architecture and distinct proposal, with identical proposals cached. This cost is additional to neural sampling. Reference sampler times for every attempt are recorded separately in the chain ledger.

The next table compares the distribution *conditional on the majority MCMC branch*. Both samples are restricted to that side, a new whitening is estimated there, and the same nine-dimensional distance is computed. Each chain must supply ≥128 reference draws and the proposal ≥32 branch draws. The conditional distribution can disagree even when its total branch probability agrees. These descriptive tests were calculated after freezing the decision criteria. [All branch-conditional distances and effective sizes]({source}conditional.csv).

{table(condition)}

Median absolute raw-posterior median errors across scored blind cases, in units of each case's reference 68% half-width:

{table(pd.DataFrame(displacement))}

[Physical-coordinate 68% and 95% intervals for all nine parameters]({source}physical_intervals.csv) include the reference, raw and diagnostic weighted distributions. The fractional density half-width is (ρ₈₄−ρ₁₆)/(2ρ₅₀) in physical units. Read each weighted interval together with its stability result.

For each draw of the mixture we replayed the exact RNG stream, decoded its latent coordinates, and attempted to encode them again. A discrepancy above 1e−5 denotes a maximum absolute latent difference divided by (1+absolute input coordinate) exceeding that threshold. The last column counts only finite round trips. The proposal scores retain all returned draws; a rounding-induced undefined density disqualifies a stable-weight claim. The following counts cover all eight blind observations.

{table(rr)}

Corner overlays show the actual **unweighted proposals** and MCMC; the weighted estimates and their stability appear in the tables. {pics}.

## Interpretation and next experiment

The development case demonstrates that supplying a better fit can move most draws onto the MCMC-supported side of contact. A successful change in grazing probability can coexist with substantial error along the within-branch posterior ridge or concentration of the exact weights. The 1/8 defensive component also spends draws on the old solution when it fits poorly. The blind comparison against the single new anchor isolates the cost or benefit of that choice. The design does not estimate population calibration, robustness to real correlated noise, or cross-target performance. No new real-star density is estimated.

Keep matched R1 MCMC as the reference. Use GI20 to estimate each geometry’s integrated likelihood times its original P2 prior mass, with independent repeats and an uncertainty on the resulting branch odds. Use GI01 to test within-grazing recovery of physical density at fixed branch membership. Keep the single best anchor as the control and audit inverse-transform failures separately. Freeze the two changes before applying the same half-batch and joint tests to new light curves.

[Freeze and checkpoint hashes]({source}freeze.json) · [Observations]({source}observations.csv) · [Anchor allocations]({source}anchors_used.csv) · [MCMC attempts]({source}reference_attempts.csv) · [Numerical round trips]({source}roundtrip.csv) · [Reproduce](../scripts/run_koi97_branch_proposal.sh) · [Tests]({source}tests.log).
"""
    (OUT.parents[1] / "reports" / "koi97_branch_proposal.md").write_text(report)


if __name__ == "__main__":
    main()
