"""Generate the research report and figures from completed case-level results."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi97_bench_corners import corner
from koi97_expanded import physical_samples
from koi97_factorial import GROUPS, OUT, REFS, SEEDS, experiment
from koi97_factorial_reference import qualified
from koi97_factorial_summary import read
from koi97_robust_evaluate import getchain

ROOT = OUT.parents[1]
GROUP_LABELS = {
    "NI": "non-grazing / interior",
    "NB": "non-grazing / boundary",
    "GI": "grazing / interior",
    "GB": "grazing / boundary",
}
COLORS = {"MDN": "#286b86", "NSF": "#a65b3e"}


def table(names, rows):
    return "\n".join(
        ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def num(x, d=2):
    return f"{x:.{d}f}" if np.isfinite(x) else "—"


def link(file, label):
    return f"[{label}](../results/koi97_factorial/{file})"


def figures(imp, matched, paired, cal):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for arch, color in COLORS.items():
        g = imp[(imp.arch == arch) & imp.raw_sw.notna()]
        for mode, marker in (("base", "o"), ("joint", "^")):
            t = g[g["mode"] == mode]
            axs[0].scatter(
                t.raw_sw,
                t.weighted_sw,
                c=color,
                marker=marker,
                label=f"{arch} {mode}",
                alpha=0.76,
            )
            axs[1].scatter(t.ess, t.max_weight, c=color, marker=marker, alpha=0.76)
    ax = axs[0]
    lo, hi = ax.get_xlim()
    lo = max(0.01, min(imp.raw_sw.min(), imp.weighted_sw.min()) * 0.8)
    hi = max(imp.raw_sw.max(), imp.weighted_sw.max()) * 1.2
    ax.plot([lo, hi], [lo, hi], ":", c=".5")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Unweighted 9D distance",
        ylabel="Raw-weight corrected 9D distance",
    )
    ax.legend(fontsize=8)
    axs[1].set(
        xscale="log",
        yscale="log",
        xlabel="Importance ESS / 2,048 draws (count)",
        ylabel="Largest normalized weight",
    )
    fig.savefig(OUT / "importance.png", dpi=175)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for arch, color in COLORS.items():
        g = matched[(matched.arch == arch) & (matched.n == 8160)]
        for group_index, group in enumerate(GROUPS):
            by = g[g.group == group].groupby("case").sw.median()
            axs[0].scatter(
                np.full(len(by), group_index + (-0.11 if arch == "MDN" else 0.11)),
                by,
                color=color,
                label=arch if group_index == 0 else None,
            )
        for axis, param in zip(axs[1:], ("depth_sd", "rho_kg_m3")):
            qq = cal[
                (cal.arch == arch)
                & (cal.group == "prior")
                & (cal.param == param)
                & (cal.level == 68)
            ]
            for _, h in qq.groupby(["rep", "seed"]):
                h = h.sort_values("n")
                axis.plot(h.n, h.coverage, c=color, lw=0.9, alpha=0.45)
            m = qq.groupby("n").coverage.mean()
            axis.plot(m.index, m.values, c=color, lw=2.5, marker="o", label=arch)
            axis.axhline(0.68, ls=":", lw=0.8, c=".4")
            axis.set(
                xlabel="Training simulations",
                ylabel=f"{param} 68% coverage",
                xticks=[2048, 4096, 8160],
            )
    axs[0].set(
        yscale="log",
        ylabel="9D sliced Wasserstein",
        xticks=range(4),
        xticklabels=GROUPS,
    )
    axs[0].legend()
    axs[1].legend()
    fig.savefig(OUT / "geometry_budget.png", dpi=175)
    plt.close(fig)
    fig, axes = plt.subplots(
        1, 2, figsize=(9.2, 4.8), sharey=True, layout="constrained"
    )
    for ax, (arch, _) in zip(axes, COLORS.items()):
        sub = matched[(matched.arch == arch) & (matched.n == 8160)]
        med = sub.groupby(["block", "group"]).sw.median().unstack()
        for side, col in (("I", "#216b73"), ("B", "#a65331")):
            for block, r in med.iterrows():
                pair = r.reindex(["N" + side, "G" + side]).to_numpy()
                ax.plot([0, 1], pair, "o-", color=col, alpha=0.8, lw=1.4)
                if np.isfinite(pair[1]):
                    ax.annotate(
                        str(block),
                        (1, pair[1]),
                        xytext=(4, 0),
                        textcoords="offset points",
                        fontsize=7,
                        color=col,
                    )
            ax.plot(
                [],
                [],
                color=col,
                label="Interior density" if side == "I" else "Boundary density",
            )
        ax.set(
            yscale="log",
            title=arch,
            xlim=(-0.13, 1.23),
            xticks=[0, 1],
            xticklabels=["Non-grazing", "Grazing"],
        )
        ax.legend(fontsize=8)
    axes[0].set_ylabel("9D distance to matched MCMC")
    fig.savefig(OUT / "paired_geometry.png", dpi=175)
    plt.close(fig)
    big = matched[matched.n == 8160].copy()
    for source in ("ref", "net"):
        big[source + "_edges"] = (
            big[source + "_low_edge_mass"] + big[source + "_high_edge_mass"]
        )
    fig, axes = plt.subplots(
        2, 2, figsize=(8.2, 7.2), sharex=True, sharey=True, layout="constrained"
    )
    for col, arch in enumerate(COLORS):
        for row, (metric, title) in enumerate(
            (
                ("grazing_mass", "Grazing geometry"),
                ("edges", "Within 0.04 dex of either density bound"),
            )
        ):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], ":", color="0.5", lw=1)
            for group, marker, color in zip(
                GROUPS,
                ("o", "s", "^", "D"),
                ("#236681", "#649bb2", "#994b23", "#c1834b"),
            ):
                data = big[(big.arch == arch) & (big.group == group)]
                grouped = data.groupby("case")
                x = grouped["ref_" + metric].first()
                bounds = grouped["net_" + metric].agg(["min", "median", "max"])
                ax.vlines(
                    x, bounds["min"], bounds["max"], color=color, lw=1.3, alpha=0.7
                )
                ax.scatter(
                    x,
                    bounds["median"],
                    label=group,
                    marker=marker,
                    edgecolors=color,
                    facecolors="none",
                    s=42,
                )
            ax.set_xlim(-0.035, 1.035)
            ax.set_ylim(-0.035, 1.035)
            ax.set_title(arch + " · " + title, fontsize=10)
            if col == 0:
                ax.set_ylabel("Neural posterior probability")
            if row == 1:
                ax.set_xlabel("Matched MCMC probability")
            if row == 0 and col == 0:
                ax.legend(loc="center left", fontsize=7)
    fig.savefig(OUT / "region_probabilities.png", dpi=175)
    plt.close(fig)
    raw = read("jointuq_*.csv.gz").query("group=='prior' and n==8160")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, field in zip(axs, ("hpd_low", "ellipsoid_rank")):
        for arch, col in COLORS.items():
            for (rep, seed), r in raw[raw.arch == arch].groupby(["rep", "seed"]):
                x = np.sort(r[field])
                y = np.arange(1, len(x) + 1) / len(x)
                ax.plot(
                    x,
                    y,
                    c=col,
                    alpha=0.6,
                    lw=1,
                    label=arch if rep == 1 and seed == SEEDS[0] else None,
                )
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(xlabel=field, ylabel="Empirical CDF", aspect="equal")
        ax.legend()
    fig.savefig(OUT / "joint_calibration.png", dpi=175)
    plt.close(fig)
    s = experiment()
    links = []
    for name in ("NI00", "GI00", "GI01", "NB01", "GB01"):
        f = qualified(name)
        if not f:
            continue
        samples = {"MCMC": physical_samples(s.row, getchain(f).reshape(-1, 9))}
        for arch in COLORS:
            with np.load(OUT / f"post_{arch}_t1_8160_{SEEDS[0]}.npz") as a:
                samples[arch] = physical_samples(s.row, a[name])
        with np.load(OUT / f"{name}.npz") as a:
            truth = physical_samples(s.row, a["v"][None])[0]
        for v in samples.values():
            v[:, 8] *= 100
        truth[8] *= 100
        fig = corner(
            samples,
            truth,
            [0, 1, 2, 4, 8],
            f"{name}  ·  R1  ·  8,160 simulations  ·  first realization",
        )
        panel = fig.axes[2 * 5 + 1]  # r versus b in the five-coordinate grid
        x0, x1 = panel.get_xlim()
        y0, y1 = panel.get_ylim()
        lo, hi = max(x0, 1 - y1), min(x1, 1 - y0)
        if lo < hi:
            panel.plot([lo, hi], [1 - lo, 1 - hi], ls="--", lw=0.9, color="0.45")
        file = f"corner_{name}.png"
        fig.savefig(OUT / file, dpi=155)
        plt.close(fig)
        links.append(link(file, name))
    return " · ".join(links)


def report():
    I = pd.read_csv(OUT / "importance.csv")
    M = pd.read_csv(OUT / "matched.csv")
    R = pd.read_csv(OUT / "references.csv")
    C = pd.read_csv(OUT / "marginal_calibration.csv")
    J = pd.read_csv(OUT / "joint_calibration.csv")
    P = pd.read_csv(OUT / "paired_budget.csv")
    D = pd.read_csv(OUT / "matched_design.csv")
    F = pd.read_csv(OUT / "screening_performance.csv")
    V = pd.read_csv(OUT / "replication_contrasts.csv")
    E = pd.read_csv(OUT / "factorial_contrasts.csv")
    pp = pd.read_csv(OUT / "ppc.csv")
    corners = figures(I, M, P, C)
    missing = [n for n in REFS if n not in set(M.case)]
    eligible = I.raw_sw.notna()
    ir = []
    for case, g in I.groupby("case", sort=False):
        ir.append(
            [
                case,
                f"{g.ess.min():.1f}–{g.ess.max():.1f}",
                f"{g.max_weight.min():.2f}–{g.max_weight.max():.2f}",
                f"{num(g.k.min())}–{num(g.k.max())}",
                num(g.raw_sw.dropna().median()) if g.raw_sw.notna().any() else "—",
                num(g.weighted_sw.dropna().median())
                if g.weighted_sw.notna().any()
                else "—",
                int(g.stable.sum()),
                int((g.diagnosis == "finite proposal undercoverage").sum()),
            ]
        )
    gm = M.groupby(["arch", "n", "group"]).sw.median()
    ridge_rows = []
    for (a, group), x in M[M.n == 8160].groupby(["arch", "group"]):
        shifts = (
            x[["rho_shift", "b_shift", "r_shift", "q2_shift", "sd_shift"]]
            .abs()
            .median()
        )
        ridge_rows.append(
            [
                a,
                group,
                num(x.sw5.median()),
                num(x.floor5.median()),
                *[num(z) for z in shifts],
            ]
        )
    rows = []
    for group in GROUPS:
        sub = M[M.group == group]
        ds = D[D.group == group]
        rows.append(
            [
                group,
                ds.shape[0],
                sub.case.nunique(),
                num(ds.r1_covariance_snr.median(), 0),
                *[
                    f"{num(gm.get((a, 2048, group), np.nan))} → {num(gm.get((a, 8160, group), np.nan))}"
                    for a in COLORS
                ],
                f"{sub[sub.n == 8160].passed.sum()}/{len(sub[sub.n == 8160])}",
            ]
        )
    budgetrows = []
    for a in COLORS:
        for n in (2048, 4096, 8160):
            sel = C[(C.group == "prior") & (C.arch == a) & (C.n == n) & (C.level == 68)]
            p = sel.groupby("param").coverage.mean()
            sj = J[(J.group == "prior") & (J.arch == a) & (J.n == n) & (J.level == 68)]
            js = sj.groupby("metric").coverage.mean()
            budgetrows.append(
                [
                    a,
                    n,
                    *[
                        f"{100 * p[k]:.1f}%"
                        for k in ("rho_kg_m3", "b", "radius_ratio", "q2", "depth_sd")
                    ],
                    f"{100 * js.hpd:.1f}%",
                    f"{100 * js.ellipsoid:.1f}%",
                    num(sj.mean_nll.mean()),
                ]
            )
    contrasts = P.query("param=='depth_sd' and n==8160")
    old_weights = (
        C.query(
            "group=='prior' and param=='depth_sd' and level==68 and n==2048 and seed==17291"
        )
        .groupby("arch")
        .coverage.mean()
    )
    repeated = ", ".join(f"{key} {100 * val:.1f}%" for key, val in old_weights.items())
    deltas = "; ".join(
        f"{r.arch} {100 * r.delta:+.1f} pp [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]"
        for r in contrasts.itertuples()
    )
    snr = D.groupby("block").r1_covariance_snr.agg(lambda v: v.max() / v.min())
    formal = D.groupby("block").formal_snr.agg(lambda v: v.max() / v.min() - 1)
    non = M[(M.n == 8160) & M.group.isin(["NI", "NB"])]
    big = M[M.n == 8160]
    classified = I.diagnosis.value_counts()
    old_grazing = I[I.case == "grazing1"]
    varrows = [
        [
            r.arch,
            r.n,
            num(r.data_nll_contrast),
            num(r.optimizer_nll_contrast),
            num(100 * r.data_coverage_contrast, 1),
            num(100 * r.optimizer_coverage_contrast, 1),
        ]
        for r in V.itertuples()
    ]
    screen = [
        [r.arch, r.criterion, r.TP, r.FN, r.FP, r.TN, num(100 * r.flag_rate64, 1)]
        for r in F.itertuples()
    ]
    contrastrows = []
    for r in E.query("metric=='SW9' and n==8160").itertuples():
        contrastrows.append([r.arch, r.effect, r.n_blocks, num(r.mean), r.individual])
    overhead = sum(
        json.loads(f.read_text())["seconds"] for f in OUT.glob("extra*.json")
    )
    tr = sum(json.loads(f.read_text())["seconds"] for f in OUT.glob("R1_*.json"))
    decision = (
        "NO-GO"
        if (missing or not non.passed.all() or not big.passed.all())
        else "CONDITIONAL GO for additional single-target validation"
    )
    selected = R[R.selected]
    disp = "; ".join(
        f"{r.arch} {100 * r.achieved:.1f}% [{100 * r.achieved_lo:.1f}, {100 * r.achieved_hi:.1f}]"
        for r in contrasts.itertuples()
    )
    refpp = pp[pp.model == "MCMC"]
    support = (
        pd.read_csv(OUT / "support_by_coordinate.csv")
        .query("n==8160")
        .groupby("arch")
        .sum(numeric_only=True)
    )
    uj = read("jointuq_*.csv.gz").query("group=='prior' and n==8160")
    numeric = []
    for arch, x in uj.groupby("arch"):
        numeric.append(
            [
                arch,
                int(x.unresolved_q.sum()),
                int(x.draws.sum()),
                num(100 * (x.hpd_high <= 0.68).mean(), 1),
                num(100 * (x.hpd_low <= 0.68).mean(), 1),
                int(support.loc[arch, "strict"]),
                int(support.loc[arch, "draws"]),
                int(support.loc[arch, "beyond_tolerance"]),
            ]
        )
    paired_sw = M.pivot_table(
        index=["case", "arch"], columns="n", values="sw", aggfunc="median"
    )
    improved = int((paired_sw[8160] < paired_sw[2048]).sum())
    oldbig = M[M.n == 2048]
    first = big[(big.rep == 1) & (big.seed == SEEDS[0])]
    branch = pd.read_csv(OUT / "fit_branches.csv")
    alternative = pd.read_csv(OUT / "fit_limb_sensitivity.csv").set_index("case")
    locality = pd.read_csv(OUT / "training_neighborhoods.csv")
    gi = big[big.case == "GI01"]
    anchor = branch[(branch.case == "GI01") & branch.winning].iloc[0]
    qb = alternative.loc["GI01"]
    broad = branch[branch.winning].set_index("case")
    sensitivity = pd.DataFrame(
        {
            "broad_chi2": broad.chi2,
            "restricted_chi2": alternative.chi2,
            "broad_grazing": broad.grazing,
            "restricted_grazing": alternative.grazing,
        }
    )
    sensitivity["delta"] = sensitivity.broad_chi2 - sensitivity.restricted_chi2
    sensitivity["group"] = sensitivity.index.str[:2]
    sensitivity["combined_grazing"] = np.where(
        sensitivity.delta > 0, sensitivity.restricted_grazing, sensitivity.broad_grazing
    )
    sensitivity["ref_grazing_mass"] = M.groupby("case").ref_grazing_mass.first()
    sensitivity.to_csv(OUT / "fit_sensitivity_comparison.csv")
    gg = gi.groupby("arch").net_grazing_mass.median()
    eg = D[D.case == "GI01"].iloc[0]
    counts = locality.query("case=='GI01' and n==8160").nearby.tolist()
    primary_gate = first.groupby("arch").passed.agg(["sum", "size"])
    correctable = I[(I.weighted_passed == True) & (I.stable == False)]
    txt = f"""# KOI-97.01 · geometry, density bounds and proposal overlap

**{decision}.** At 8,160 training simulations, {big.passed.sum()}/{len(big)} case–network comparisons passed the frozen joint and median gates. The non-grazing subset passed {non.passed.sum()}/{len(non)}. Counting each light curve once, {int(big.groupby("case").passed.any().sum())}/{big.case.nunique()} passed for at least one configuration and {int(big.groupby("case").passed.all().sum())}/{big.case.nunique()} passed for all eight. {len(selected)}/{len(REFS)} fresh stress observations had independently diagnosed exact-R1 references. {classified.get("covered; allocation corrected", 0)} old case–proposal comparisons qualified as stable recovery of probability allocation. The results concern synthetic observations at this star's actual sampling times under the specified event and noise model.

## Exact-likelihood importance diagnostic

We tested both archived architectures, both base and joint transforms, the first training realization and seed 17291 on each of the six earlier failures. Each proposal supplied two separately seeded batches of 1,024. The native coordinates v include apparent log density, standardized eclipse residuals and u=ln s_d. Inside the full physical and computational support the log target in v is log L_R1 − (z_h²+z_k²)/2 + constant. The physical-volume determinant is ln(10) ρ s_d σ_h(z_h) σ_k(z_k), where the component scales use the measured side-specific errors. Dividing the native target by that determinant and subtracting the network log density in the same physical measure yields the log ratio up to a case-specific evidence constant. Neural density includes the entire invertible embedding-dependent Jacobian. Constants cancel on normalization. Direct finite-difference tests in both coordinate systems and both neural transforms verify this cancellation.

The tables use unsmoothed self-normalized weights. ESS = 1/Σw², alongside largest weight, top-1% mass, evidence disagreement between halves and a diagnostic generalized Pareto maximum-likelihood shape fit to the largest min(N/5,3√N) raw ratios. A dash indicates an unavailable metric. The raw tail fit and the threshold are diagnostics; no smoothing or interval inflation entered the reported corrections. Machine-rounded boundary values with undefined density are counted and invalidate a stable-correction claim. [Tail diagnostic background](https://www.jmlr.org/papers/v25/19-556.html).

{table(["Old case", "ESS range / 2,048", "Max weight range", "Pareto k range", "Raw SW median", "Weighted SW median", "Stable / 4", "Undercoverage / 4"], ir)}

Each row spans four proposals. {int(eligible.sum())}/24 had qualified references; grazing2 retains its previous reference limitation. We define a high-target region using the median native log posterior of 512 independent-chain subsamples (128 per chain). Zero proposal hits, or more than 20% of reference ratios exceeding the largest sampled proposal ratio, identifies empirical undercoverage at this draw budget. A concentrated or unstable set of weights alone cannot locate absent probability. Stable recovery also requires full ESS ≥100, each half ESS ≥30, each half maximum weight ≤0.10, k<0.7, resolved density evaluations, and independent half-batch agreement with MCMC. {classified.get("finite proposal undercoverage", 0)} comparisons show finite-budget undercoverage; {classified.get("inconclusive", 0)} are inconclusive, including any lacking a reference. A decrease in a weighted distance has to be interpreted alongside these checks. [Per-proposal ratios, raw and corrected distances and half-batch scores](../results/koi97_factorial/importance.csv).

In grazing1 the four proposals placed {int(old_grazing.core_hits.min())}–{int(old_grazing.core_hits.max())} of 2,048 draws each in the region containing half the reference subsample. For {100 * old_grazing.ref_above_ratio_max.min():.1f}–{100 * old_grazing.ref_above_ratio_max.max():.1f}% of reference draws the posterior-to-proposal ratio exceeded the largest sampled proposal ratio. This diagnoses too little proposal probability in a substantial reference region at this sampling budget. The observations cannot establish a mathematically absent mode.

![Weight stability and corrected distance](../results/koi97_factorial/importance.png)

## Geometry × density boundary

The fixed-period P2 simulator samples log₁₀ρ uniformly on [2.1,3.4] in kg/m³, b on [.02,.98], r on [.025,.18], q₁ and q₂ on [0,1], epoch offset on [−300,300] seconds and ln(s_d) on [−8,−2]. The two native eclipse residuals have standard normal densities and transform with each side's KOI-97 eclipse error. The inherited apparent-density box, standardized-component bounds and detached-orbit geometry truncate this joint measure. Conditioning on the outer event data propagates baseline uncertainty into R1.

Sixteen independent matched quartets share eclipse components, q₁, q₂, epoch, depth dispersion, actual cadence times and measurement uncertainties. Interior log₁₀ρ is uniform on [2.45,3.05]. Boundary cases lie 0.005–0.035 dex inside the original limits [2.1,3.4], alternating lower and upper with block number. Non-grazing b is drawn from [.25,.72]; grazing b=1−αr, α∈[.55,.90]. Radius is solved per observation to match a target signal strength drawn inside the common attainable range. Independent noise is drawn after selection. Every sampler and estimator uses the **full P2 prior**. Evaluation truth and group labels never enter the neural features, prior or likelihood.

Formal noiseless cadence SNR spans {D.formal_snr.min():.0f}–{D.formal_snr.max():.0f}; the largest within-quartet relative mismatch is {formal.max():.2g}. With the full R1 Gaussian covariance, the median and worst within-block max/min SNR ratios are {snr.median():.3f} and {snr.max():.3f}. Radius distributions consequently differ. These contrasts describe SNR-matched transit geometries at fixed observing conditions; a derivative with respect to impact parameter alone would require another design. [Design and realized nuisance-adjusted SNR](../results/koi97_factorial/matched_design.csv) · [Frozen criteria and seeds](../results/koi97_factorial/design.json).

{table(["Group", "Independent light curves", "Qualified MCMC cases", "Median R1 SNR", "MDN SW 2,048 → 8,160", "NSF SW 2,048 → 8,160", "8,160 gate passes"], rows)}

The five-dimensional distance and absolute marginal median shifts at 8,160 are shown below. A unit shift corresponds to one matched-reference 68% half-width. The matched file also records each method's posterior grazing probability and mass within 0.04 dex of each imposed density edge. [Reference recovery on known truths](../results/koi97_factorial/reference_recovery.csv) · [Coverage disagreements on identical MCMC-scored cases](../results/koi97_factorial/matched_coverage.csv).

{table(["Arch", "Group", "SW₅", "Split floor₅", "ρ shift", "b shift", "r shift", "q₂ shift", "s_d shift"], ridge_rows)}

NI/NB are non-grazing interior/boundary; GI/GB are grazing interior/boundary. Distances are medians over cases and four training configurations per architecture. The original first two MCMC quartets realized formal SNRs of 2,848 and 3,069. Before reviewing fresh reference outcomes, we registered two supplemental quartets closest in log SNR to the cohort median, separately for the lower and upper boundary (blocks 6 and 7 at 512 and 894). All thresholds and the original primary test remain fixed. [Supplemental design](../results/koi97_factorial/supplement.json).

{table(["MCMC cohort", "Cases scored", "8,160 gate passes / comparisons", "Median SW₉"], [[key, g.case.nunique(), f"{g.passed.sum()}/{len(g)}", num(g.sw.median())] for key, g in big.groupby("cohort")])}

All reference runs include neural draws when constructing their initial proposals. For truth-stratified grazing cases the sampler also uses an observation-based search over the full impact-parameter range to construct proposal coordinates. Group labels affect sampler efficiency only. The exact likelihood, prior, acceptance target and parameter support are common to all four groups. Chain diagnostics cannot exclude a region that every chain missed.

 Four independent chains must satisfy max rank-normalized split R̂ ≤1.01 and minimum integrated-time ESS ≥400. Worst selected R̂ = {selected.rhat.max():.5f}; minimum ESS = {selected.ess.min():.0f}. Missing references: {", ".join(missing) or "none"}. Only qualified references contribute scores. The case gate is SW₉ ≤ split-reference floor + 0.20 and absolute density and b median offsets ≤0.30 reference 68% half-widths. SW uses a common reference whitening and 64 fixed directions, log density/log dispersion, 512 projected quantiles, 2,048-draw block reference samples. SW₅ uses (ρ,b,r,q₂,s_d) with its own whitening. These settings support exact empirical weighted quantiles alongside unweighted comparisons. Tables retain both distances and all five standardized median shifts. [Matched comparisons](../results/koi97_factorial/matched.csv) · [Chain attempts](../results/koi97_factorial/references.csv).

{table(["Architecture", "Paired SW₉ contrast (8,160)", "Complete blocks", "Mean", "Per-block values"], contrastrows)}

Positive contrasts mean larger discrepancy for the first regime named. There are at most four independent MCMC blocks per contrast: the individual paired values are more informative than the empirical bootstrap limits. The 16-block contrasts for credible-interval hits have a larger observational denominator. Stress-stratified coverage need not be nominal conditional on selected truths. [All paired contrasts](../results/koi97_factorial/factorial_contrasts.csv). Posterior-predictive checks use 24 replicates per model–observation on scored cases; reference fold tail fractions range from {refpp.fold_tail.min():.2f} to {refpp.fold_tail.max():.2f}, event-projection fractions from {refpp.event_tail.min():.2f} to {refpp.event_tail.max():.2f}. These checks have coarse resolution. [Predictive checks](../results/koi97_factorial/ppc.csv) · [Differences by geometry and budget](../results/koi97_factorial/predictive_groups.csv). Corner overlays for selected cases (dashed gray line on the b–r panel marks b+r=1): {corners}.

## Training budget and uncertainty calibration

![Probability assigned to grazing geometry and to either density edge. Each point is one observation; the marker is the median over four training configurations and the vertical line spans them.](../results/koi97_factorial/region_probabilities.png)

![Within-block geometry contrasts. Numbers identify independent observing simulations.](../results/koi97_factorial/paired_geometry.png)

The joint parameterization, safe ±0.34 d R1 operator, 98 SC events, three-start features, 224 network inputs, validation set, early stopping and architecture settings remain fixed. Two independent simulation streams each provide nested training prefixes of 2,048, 4,096 and 8,160. Every prefix is crossed with two optimization seeds. Four previous small checkpoints are reused where applicable (one seed, two datasets and two architectures). Prior-predictive evaluation uses 384 newly generated independent light curves, shared across configurations. No test or real-star outcome enters model selection.

{table(["Arch", "Train", "ρ 68%", "b 68%", "r 68%", "q₂ 68%", "s_d 68%", "9D HPD 68%", "9D ellipsoid 68%", "Physical NLL"], budgetrows)}

Equal-tailed intervals, physical-coordinate highest-density ranks and split-draw Mahalanobis rank regions are checked at 50/68/90/95%. HPD coverage uses conservative ranks if numerical saturation occurs; the accompanying table gives the possible upper coverage too. For the ellipsoid diagnostic, half the draws define a center/covariance and the other half set the radial reference. The latter is a joint calibration probe on the learned distribution. A rank close to uniform for one joint statistic cannot validate every posterior direction. Each individual configuration has observation-level Wilson intervals. [Marginals, ranks and interval widths](../results/koi97_factorial/marginal_calibration.csv) · [Joint coverage, rank distances and numerical exceptions](../results/koi97_factorial/joint_calibration.csv).

The earlier 55.7% was estimated on a different cohort. With the **same archived weights** on these 384 observations, the 2,048-model coverage is {repeated}. On the new paired cohort the 8,160-model s_d hits are {disp} (95% observation-bootstrap intervals). The paired changes from 2,048 are {deltas}. Replicate means average the same four networks per observation. These intervals quantify observation sampling at fixed trained checkpoints. [Paired contrasts](../results/koi97_factorial/paired_budget.csv).

{table(["Arch", "Train", "|Δ NLL| data", "|Δ NLL| optimizer", "|Δ s_d coverage| data (pp)", "|Δ s_d coverage| optimizer (pp)"], varrows).replace("|Δ NLL|", "Δ NLL").replace("|Δ s_d coverage|", "Δ s_d coverage")}

Contrasts are absolute differences at fixed optimizer or fixed simulation set, averaged across the other factor. Two levels per factor give descriptive contrasts with limited precision. [Crossed training contrasts](../results/koi97_factorial/replication_contrasts.csv).

![Geometry and budget comparisons](../results/koi97_factorial/geometry_budget.png)

![Prior-predictive joint rank CDFs](../results/koi97_factorial/joint_calibration.png)

## Can an observation flag a failing result?

Numerical support matters for density-based uncertainty. Some MDN draws round to a continuous support endpoint during inverse transformation. The strict check flags these even when the discrepancy is within floating-point tolerance. At 8,160 the most frequent MDN stress endpoint is q₁ ({support.loc["MDN", "q1"]:.0f} draws); several bounds can coincide. The distances use the returned samples. For physical-density ranks we report the range obtained by assigning all unresolved densities to either side of the truth. For PPCs, {int(pp.rejected.sum())} of {24 * len(pp)} scheduled replicates could not be evaluated by the transit model; the per-case file records the rejection count, the evaluable-draw mean and unconditional bounds on its tail fraction. [Coordinate-level counts on all stress observations](../results/koi97_factorial/support_by_coordinate.csv).

{table(["Arch", "Prior draws with unresolved log q", "Prior draws", "HPD68 lower (%)", "HPD68 upper (%)", "Stress draws outside open support", "Stress draws", "Beyond tolerance"], numeric)}

The frozen observable rules use a preliminary fitted b+r ≥0.98, a 256-draw raw importance ESS<20 or maximum weight>0.20, or their union. Truth and reference MCMC enter only subsequent scoring. Screening is evaluated separately for the two primary 8,160 models (dataset 1 and seed 17291); the rules were fixed before the fresh matched tests. Positive denotes failure of the nine-dimensional and median gate.

{table(["Arch", "Rule", "TP", "FN", "FP", "TN", "Flagged across 64 (%)"], screen)}

The denominators for false positives and false negatives are respectively the number of reference passes and failures. A rule flagging almost everything offers little useful triage. [All 64 observations](../results/koi97_factorial/screening.csv) · [Confusion counts](../results/koi97_factorial/screening_performance.csv).

## Scope and cost

**A · Budget.** Larger training sets reduced the case-level median nine-dimensional distance for {improved}/{len(paired_sw)} paired case–architecture comparisons. The gate pass count changed from {oldbig.passed.sum()}/{len(oldbig)} to {big.passed.sum()}/{len(big)}. Prior-predictive conditional NLL also allows paired comparison at fixed datasets and seeds. Increasing to 8,160 can reduce error substantially in individual observations. The remaining joint miscalibration, paired s_d coverage intervals, and residual failures preclude treating this budget as a general fix. Some grazing-boundary neighborhoods are sparsely sampled even at the larger budget. Exploratory counts use the same density band and geometry, ≤0.08 dex in log density, ≤0.02 in r, and SNR within a factor of two. Counts measure available training examples only. [Training neighborhood counts](../results/koi97_factorial/training_neighborhoods.csv).

**B · Probability on the supported geometry.** The case GI01 illustrates a failure away from either density edge. Its truth is {eg.rho_kg_m3:.1f} kg/m³. Its MCMC grazing probability is {gi.ref_grazing_mass.iloc[0]:.3f}, and the sampled posterior masses at the lower/upper edges are {gi.ref_low_edge_mass.iloc[0]:.3f}/{gi.ref_high_edge_mass.iloc[0]:.3f}. Median neural grazing probabilities at 8,160 are {gg.MDN:.3f} (MDN) and {gg.NSF:.3f} (NSF). All three preliminary fits landed on the same side, with winning b+r={anchor.b + anchor.r:.3f} and q₂={anchor.q2:.3f}; this circular fitting approximation admits q₂ up to 1.18. The full inference prior restricts q₂ to [0,1]. An exploratory replay restricted only the preliminary q₁,q₂ upper bounds to 1. Its winning b+r={qb.b + qb.r:.3f} and χ²={qb.chi2:.1f} (original {anchor.chi2:.1f}). The trained networks, reference and blind scores kept their original features. The two larger datasets have {counts[0]} and {counts[1]} local training examples by the above diagnostic. A mistaken local fit and low probability allocated to the MCMC-supported branch provide a specific failure mechanism to test; the design does not separately identify the causal shares of encoder, transport and training sparsity. Both algorithms condition on identical R1 data, so discarding information when forming R1 cannot explain their disagreement with exact-R1 MCMC. [All starting points](../results/koi97_factorial/fit_branches.csv) · [Exploratory limb-bound sensitivity](../results/koi97_factorial/fit_limb_sensitivity.csv).

**C · Operational scope.** Among the primary-seed 8,160 predictions across scored observations, MDN passed {primary_gate.loc["MDN", "sum"]}/{primary_gate.loc["MDN", "size"]} and NSF {primary_gate.loc["NSF", "sum"]}/{primary_gate.loc["NSF", "size"]}. The flag confusion counts quantify which failures escape screening. A truth-defined grazing class is unavailable at deployment; fits can assign non-grazing geometry to posterior-supported grazing observations. {len(correctable)} old proposals achieved the pooled weighted gate while failing the weight-stability screen. Neither a good reweighted point estimate nor an unflagged preliminary fit supplies a validation certificate.

On {int((sensitivity.delta > 1).sum())}/64 light curves the restricted preliminary fit lowered folded χ² by more than one despite optimizing within a subset of the original box. On GI01, its parameters are feasible for the original objective, directly demonstrating a missed local solution in that objective. The restricted result is a candidate starting point; its folded χ² does not measure posterior mass. This post-hoc replay changed no stored network or blind score. [Case-level optimization comparisons](../results/koi97_factorial/fit_sensitivity_comparison.csv).

**Recommendation.** Keep exact-R1 MCMC as the inference reference. First offer the existing broad fit the physically bounded solution as an additional starting point, then test a proposal retaining both grazing and non-grazing branches when the R1 likelihood supports them. Compare at equal training budgets under the original P2 measure. On a single frozen development case measure probability in the matched-reference branch, stable exact-weight ESS and reversibility near machine-rounded bounds. Freeze any change and repeat on new matched low/high-density and interior blocks before enlarging scope. No interval scale adjustment enters this result.

Training-set extensions and three-start features consumed {overhead:.0f} summed shard-seconds, new training runs {tr:.0f} summed timed fit-seconds and all fresh reference attempts {R.seconds.sum():.0f} summed sampler-seconds. Concurrent CPU jobs shared hardware; these are component costs, with reference proposal construction additional. Exact importance evaluation requires new likelihood evaluations per draw. This comparison only measures a single observing configuration under Gaussian event noise. Independent seismic/Gaia information and the real stellar density were not used for scoring.

[Reproduction script](../scripts/run_koi97_factorial.sh) · [Environment and file hashes](../results/koi97_factorial/provenance.json) · [Numerical tests](../results/koi97_factorial/tests.log) · [All samples, checkpoints, ranks and raw ratios](../results/koi97_factorial/).
"""
    (ROOT / "reports/koi97_geometry_boundary.md").write_text(txt)


if __name__ == "__main__":
    report()
