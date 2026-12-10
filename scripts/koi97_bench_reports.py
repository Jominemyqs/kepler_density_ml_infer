"""Write the four research notes from the frozen benchmark outputs."""

import json
import pandas as pd
from scipy.stats import binomtest
from koi97_projection import OUT, ARCHIVE

REPORT = OUT.parent.parent / "reports"
LINK = "../results/koi97_archbench/"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def info(name):
    return json.loads((OUT / (name + ".json")).read_text())


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "|".join(["---"] * len(head)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def pct(x):
    return f"{100 * x:.1f}%"


def ci68(lo, mid, hi, d=1, scale=1):
    return f"{mid * scale:.{d}f} [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"


def interval(d, key, dec=1, scale=1):
    v = d.loc[key]
    return ci68(v.p16, v["median"], v.p84, dec, scale)


def write(path, body):
    (REPORT / path).write_text(body.strip() + "\n")


def link(label, file):
    return f"[{label}]({LINK}{file})"


def main():
    b = read("benchmark")
    dist = read("joint_distances")
    diag = read("reference_diagnostics")
    intervals = read("posterior_intervals")
    ref = intervals.query('method=="MCMC"').set_index(["case", "rep", "param"])
    sh = read("shoulder_control")
    shinfo = info("shoulder_control")
    cases = info("cases")
    ppc = read("observed_autocorrelation")
    realrows = []
    for rep in ("R0", "R1", "full"):
        d = ref.loc["real", rep, :]
        realrows.append(
            [
                rep,
                interval(d, "rho_kg_m3"),
                interval(d, "depth_sd", 3, 100),
                interval(d, "q1", 3),
                interval(d, "q2", 3),
                interval(d, "k", 4),
            ]
        )
    compression = []
    for _, r in dist.query('comparison=="vs_full"').iterrows():
        compression.append(
            [
                r["case"],
                r.rep,
                "yes" if r.qualified else "no",
                f"{r.rho_shift:+.2f}",
                f"{r.sd_shift:+.2f}",
                f"{r.max_abs_shift:.2f} ({r.largest_param})",
                f"{r.sw:.2f} ± {r.sw_mc_sd:.2f}",
            ]
        )
    write(
        "koi97_representation_comparison.md",
        f"""
# What one depth measurement per transit can preserve

Full-transit projections recover most of the missing event-depth information in the real KOI-97.01 window. The exact-summary median falls from **0.908% to 0.752% of transit depth**. The full-window median is **0.732%**. The projected summary closes about 89% of the central-summary median gap. Its central 68% width is close to the full-window width. The density medians differ by only a few kg/m³ across the three likelihoods.

{table(["Matched MCMC", "Density, kg/m³", "Depth SD, % of depth", "q₁", "q₂", "e sin ω"], realrows)}

![Real-star representation posteriors]({LINK}figures/representation.png)

## Observation and likelihood

All models use 98 retained short-cadence events, the same eight physical parameters plus ln s_d, the archived eclipse prior and analytically integrated event polynomials and depth fluctuations. Both summaries use 47,110 cadences inside ±0.17 d. Outer continuum data beyond ±0.20 d condition each event's polynomial prior. The stored transit model integrates five samples across 58.8488 s at the archived knot grid and interpolates to the measured times. This analysis is conditional on the delivered flags, timestamps and formal uncertainties. [Parent model and priors](koi97_expanded_npe.md)

Let Wₑᵦ be the sum of inverse-variance cadence weights in event e and bin b and Fᵦ the weighted fold. R0 keeps 81 folded bins and 98 central event means. R1 uses a fixed circular template with log₁₀(ρ / [kg m⁻³]) = 2.55, b = 0.50, radius ratio 0.085, q₁ = 0.36, q₂ = 0.32 and zero epoch shift. Its positive bin depths Tᵦ are divided by their maximum. The fixed template is evaluated at the existing cadence-weighted quadrature nodes. T is nonzero in 61 bins covering 36,416 timestamps. Templates and weights are identical across simulation truths, architectures and test observations.

For Dₑ = Σᵦ Wₑᵦ Tᵦ², the event projection is Pₑ = Σᵢ wᵢ Tᵦ₍ᵢ₎ (yᵢ−1)/Dₑ. Its white-noise variance is 1/Dₑ. This is the weighted least-squares amplitude of the fixed depth template with a known continuum. Each encoder receives F and the aligned values F_center + Pₑ − Σᵦ (WₑᵦTᵦ/Dₑ)(Fᵦ−1). The alignment removes deterministic sampling differences and is invertible given F. Uncertainty and observing coverage enter through the actual fixed design, inverse-variance weights, fold errors and event noise scales.

For either linear projection S, the reference uses Sμ and SΣSᵀ. Within an event Σ includes measurement noise and the four potential low-rank baseline/depth loadings. R1's fold–projection covariance includes the shared white-noise term WₑᵦTᵦ/(DₑΣₑWₑᵦ). Events are independent before alignment. The identity ΣₑDₑPₑ = ΣᵦTᵦ(ΣₑWₑᵦ)(Fᵦ−1) makes one folded bin redundant. We undo alignment, drop that central fold entry and factor the remaining 80 fold and 98 event coordinates by a Gaussian Schur complement. The tests directly construct overlapping cadence-level covariance rows and check the joint log density against a dense Gaussian. R0 also agrees with the archived implementation. {link("Tests", "tests.txt")} · [Observation operators](../scripts/koi97_projection.py)

## Where information remains missing

The following shifts are summary minus full posterior medians, divided by the full posterior's central 68% half-width. SW averages the one-dimensional Wasserstein distance across 64 whitened physical directions. The uncertainty is a block-resampling Monte Carlo SD. Each row compares the same realization. Synthetic full windows replay the same baseline coefficients, depth effects and inner cadences as both summaries, and generate the 0.17–0.20 d shoulders conditional on those coefficients. The real comparison uses the archived 122,177-cadence chain. [Full-window likelihood](../scripts/koi97_bench_full.py)

{table(["Observation", "Summary", "Chains pass", "Density shift", "s_d shift", "Largest absolute shift", "SW ± MC SD"], compression)}

Omitting the 8,270 shoulder points while retaining **every unbinned inner cadence** moves the median of every physical parameter by at most {sh.shift_in_full_halfwidth.abs().max():.3f} full-window half-widths on the real star. Reweighting 2,000 full-window draws gave weight ESS {shinfo["weight_ess"]:.0f}. The remaining real q₁ shift of about 0.84 half-widths with R1 therefore comes principally from compression within the transit window. Its sign and magnitude on one star do not establish a repeated-sampling bias. The 81-bin fold includes a relatively wide central bin, and the scalar depth projection discards within-event shape orthogonal to the template. The present comparison cannot apportion the remaining loss between these two effects. {link("Shoulder control", "shoulder_control.csv")} · {link("All nine parameters and 95% intervals", "posterior_intervals.csv")} · {link("Joint comparisons", "joint_distances.csv")}

Retain R1 for estimating s_d on this design. A small follow-up can add one template derivative sensitive to limb shape per event and propagate its covariance with the existing projections. The full-window chain remains the scientific reference.
""",
    )
    validation(b, dist, diag, intervals, cases, ppc)
    benchmark(b, diag, dist)
    decision(b, diag, dist)


def validation(b, dist, diag, intervals, cases, ppc):
    rows = []
    qual = diag.qualified.sum()
    for _, r in b.iterrows():
        sc = pd.read_csv(OUT / f"{r.rep}_{r.method}_independent_strata.csv")
        v = sc.query('stratum=="all" and param=="rho_kg_m3"').iloc[0]
        ci = binomtest(round(512 * v.coverage68), 512).proportion_ci(method="wilson")
        rows.append(
            [
                r.rep,
                r.method,
                *[pct(v["coverage" + str(i)]) for i in (50, 68, 90, 95)],
                f"{pct(ci.low)}–{pct(ci.high)}",
                f"{v.ks:.3f}",
                pct(
                    sc.query('param=="rho_kg_m3" and stratum=="ecc4"')
                    .iloc[0]
                    .coverage68
                ),
            ]
        )
    refrows = []
    for label, case in cases.items():
        ds = diag[diag["case"] == label].set_index("rep")

        def desc(r):
            if r not in ds.index:
                return "—"
            x = ds.loc[r]
            return f"{x.rhat:.4f} / {x.min_ess:.0f}" + ("" if x.qualified else " *")

        rr = dist[(dist["case"] == label) & (dist.rep == "R1")].set_index("comparison")

        def fmt(k):
            x = rr.loc[k]
            return f"{x.sw:.2f} ± {x.sw_mc_sd:.2f} / {x.max_abs_shift:.2f}"

        refrows.append(
            [label, case, desc("R0"), desc("R1"), desc("full"), fmt("MDN"), fmt("NSF")]
        )
    ideal = read("idealized_eclipse_check").query('parameter=="rho_kg_m3"')
    ecc = ideal[ideal.true_e >= ideal.true_e.quantile(0.75)].cover68.mean()
    rr = dist.query('rep=="R1" and qualified and comparison in ["MDN","NSF"]')
    top = rr.loc[rr.max_abs_shift.idxmax()]
    noise = read("paired_transfer")
    nrows = []
    for (rep, arch), a in noise[noise.param == "rho_kg_m3"].groupby(["rep", "arch"]):
        a = a.set_index("donor")
        nrows.append(
            [
                rep,
                arch,
                pct(a.loc["Gaussian", "coverage68"]),
                pct(a.loc["Q6", "coverage68"]),
                pct(a.loc["Q7", "coverage68"]),
                f"{100 * a.loc['Q6', 'delta']:+.1f} ± {100 * a.loc['Q6', 'paired_se']:.1f}",
                f"{100 * a.loc['Q7', 'delta']:+.1f} ± {100 * a.loc['Q7', 'paired_se']:.1f}",
            ]
        )
    write(
        "koi97_posterior_validation.md",
        f"""
# KOI-97.01 posterior reliability

**Average density coverage conceals errors in the joint posterior.** Across 512 new prior-predictive observations, nominal 68% density coverage ranges from 69.5% to 70.9%. On individual matched cases the two approximators place materially different probability along or across a physical degeneracy. The largest qualified R1 marginal displacement is {top.max_abs_shift:.2f} reference half-widths for {top.largest_param} ({top.comparison}, {top["case"]}).

## Independent simulations

Seed 1602 supplies 512 independent parameter and Gaussian-noise realizations. Every network saw the same 8,160 training and 256 validation realizations. Model selection used only validation likelihood. Each test observation has 512 seeded posterior draws. The table reports equal-tailed coverage and Wilson 95% intervals over test observations. SBC uses the truth rank among those draws. The marginal KS statistic measures departure from a uniform rank distribution.

{table(["Rep", "Estimator", "50%", "68%", "90%", "95%", "95% CI on 68%", "Density rank KS", "68% in top true-e quartile"], rows)}

![Calibration and held-quarter transfer]({LINK}figures/calibration.png)

The R1 NSF covers the true radius ratio in about 61% and the true dispersion in 62% of its 68% intervals. Central density coverage alone would miss both effects. Tables stratify all nine parameters by quartiles of true eccentricity, b, theoretical folded SNR, physical density, q₁, q₂ and s_d. Additional slices are b > 0.83, q₁ < 0.03 and ρ < 140 kg/m³. They include median errors, widths at all four levels, rank and predictive diagnostics. The compressed case records retain individual ranks for examining any slice. Four posterior-predictive draws per test observation support grouped checks. The dedicated cases instead have 128 draws. {link("Example stratified table", "R1_MDN_independent_strata.csv")} · {link("Per-observation metrics", "R1_MDN_independent_metrics.csv.gz")}

Selecting on the unobserved true eccentricity can lower Bayesian coverage even with exact inference. In a control fixing apparent density and effective epoch exactly, eclipse-prior integration gives {pct(ideal.cover68.mean())} density coverage overall and {pct(ecc)} in the highest true-e quartile. In two different high-e cases the R1 exact-summary MCMC density truth ranks are about 0.001 and 0.979. Both tails therefore occur in the matched likelihood itself. The first case also has q₁ ≈ 0.029 and a small planet. Its R1 neural radius-ratio displacement demonstrates a separate approximation error against the same data and prior. Two matched tail cases cannot characterize an entire stratum. {link("Same-truth prior control", "idealized_eclipse_check.csv")} · {link("Matched truth ranks", "matched_case_ranks.csv")}

## Why the lower-density boundary fails

The preliminary fit for observation 345 has apparent log density 2.0844 and q₂ = 0.587. For each posterior draw, combine its h,k with that *same well-measured apparent density* and ask whether the implied physical density falls outside [2.1, 3.4] in log units. Only **0.66%** of R1 MCMC draws conflict with that fit, compared with **49.3% for MDN and 61.2% for NSF**. Actual neural samples satisfy the physical box. The inverse coordinate map can accommodate an incompatible orbit by moving the apparent transit parameters, placing excessive probability near the physical-density floor and limb boundary.

Among orbit draws compatible with the preliminary fit, q₂ medians are 0.588 (MCMC), 0.588 (MDN) and 0.585 (NSF). Among incompatible draws the two neural medians are both about 0.998. The NSF's overall q₂ median is 0.815 versus 0.588 for MCMC, a shift of nearly 15 half-widths. The MDN and NSF put 21% and 25% of samples above q₂ = 0.999, respectively, versus zero of the saved chain draws. None of the 45 standardized base features hits the encoder clip for this case. All three estimates condition on the identical R1 observation. This isolates a failure to learn the orbit–support dependence and shows how the shared parameter map amplifies it. It leaves open how much a greater simulation budget or a new transformation would fix. The compatible subset is a diagnostic only. All reported neural posteriors retain every draw. {link("Boundary attribution","boundary_diagnostics.csv")}

![Boundary posterior distributions]({LINK}figures/boundary_posteriors.png)

## Corner plots of the matched R1 posteriors

On the real star, the density–$e\\sin\\omega$ and epoch–$e\\cos\\omega$ panels show both neural estimators following the narrow MCMC ridges. In synthetic case 345 the neural density ridge bends along the lower physical-density bound. The same draws form a branch toward $q_2=1$ that carries negligible MCMC probability. The diagonal panels show how much mass accumulates there. The plus signs and dashed marginal markers indicate the injected truth for the synthetic case.

[Real-star orbital degeneracies]({LINK}figures/corner_R1_real.png) · [Boundary-case density and limb darkening]({LINK}figures/corner_R1_density_edge.png) · [All nine parameters, both observations (PDF)]({LINK}figures/corner_R1_all_parameters.pdf)

Each panel overlays saved draws from the two networks and the exact-summary R1 reference using common physical axes and bins. Solid and dotted curves approximate the 68% and 95% highest-density regions of each pairwise marginal, using a 60-by-60 histogram smoothed by 0.75 bin. Each target mass uses all draws as its denominator. Extreme tails outside the displayed ranges can be omitted. The diagonal histograms show probability density. Use these views alongside the matched distances and held-out coverage below.

## Independent-chain checks

Cases were chosen by design before inspecting the new network results. They include the median-e test draw, two upper-e draws with opposite k, a lower-tail nominal transit SNR, a high b, a density near the lower prior edge, the real star and the archived discrepancy case 0. The low-SNR case still has a stacked SNR near 784. The prior caps b at 0.85 and excludes genuinely grazing planets. These tests cover the supported KOI-97 design.

Four independent Metropolis chains use the exact target. Initial proposal failures triggered refits with discarded pilots. Difficult runs also used local moves and invertible polynomial proposal coordinates. Every move includes its proposal density and Jacobian. A fixed production proposal enters only the numerical sampler. Split rank-normalized/folded R̂ and integrated-autocorrelation ESS are evaluated in physical coordinates. The gate is maximum R̂ ≤ 1.01 and minimum ESS ≥ 400. {qual} of {len(diag)} reported references pass. The table shows **max R̂ / min ESS**. A star denotes a failed gate. The last columns give R1 **SW ± MC SD / largest marginal median shift**, in reference half-widths.

{table(["Case", "ID", "R0 chain", "R1 chain", "Full chain", "R1 MDN", "R1 NSF"], refrows)}

The 64 fixed projections use the full reference covariance of log density, b, radius ratio, q₁, q₂, h, k, epoch and ln s_d. Twenty-four block-bootstrap comparisons with 1,024 draws per side give a finite-sample distance and MC SD. Noise floors from disjoint reference chains and per-chain median spreads are saved. We also compute energy distance, orbital-coordinate KS statistics, probability in the reference ridge quartiles, transverse shifts about a cubic ridge and empirical ellipsoid masses. These empirical ellipsoids describe joint spread. Parameter-wise 68% intervals and correlation coefficients alone can agree even when tail probabilities differ. {link("Distances and ridge diagnostics", "joint_distances.csv")} · {link("Chain stability and provenance", "reference_diagnostics.csv")}

![Matched posterior distances]({LINK}figures/matched_distances.png)

## Held-quarter transfer and real observations

Q6 and Q7 each supply a separate bank of centered 32-cadence out-of-transit noise blocks. Blocks stay within an event and stop at time gaps or flags. Donor residuals enter only this transfer test. All simulations retain the same reference design and conditioning on the observed outer baseline; these are held-out **noise sources**, not independently observed target stars. The first 96 Gaussian cases, Q6 and Q7 use identical parameters and event-level Gaussian nuisances. The differences below are paired percentage points ± one case-level standard error.

{table(["Rep", "Estimator", "Gaussian", "Q6", "Q7", "Q6 minus Gaussian", "Q7 minus Gaussian"], nrows)}

Real-data predictive checks probe different features. For the two R1 neural fits the replicate upper-tail fractions for folded-wing discrepancy are about 0.05–0.08. The corresponding event-projection fractions are about 0.45–0.56. In the raw outer parts of the inner window (|DT| > 0.14 d), observed lag-one correlation after centering each event side is {ppc.observed_lag1.median():.3f}. The 256 full-model predictive replicates give a central 95% range [{ppc.replicate_lag1.quantile(0.025):.3f}, {ppc.replicate_lag1.quantile(0.975):.3f}]. This local check samples different lags and windows from the previously failed out-of-transit checks. Short, previously clipped donor blocks do not establish calibration for longer correlations, upstream selection, or other stars. {link("Raw autocorrelation checks", "observed_autocorrelation.csv")} · {link("All paired noise measures", "paired_transfer.csv")} · [Physical residual study](koi97_model_diagnostics.md)
""",
    )


def benchmark(b, diag, dist):
    rows = []
    for _, r in b.iterrows():
        rows.append(
            [
                r.rep,
                r.method,
                f"{r.n_train:,}",
                ci68(r.rho16, r.density, r.rho84),
                pct(r.rho_frac),
                ci68(r.sd16_percent, r.sd_percent, r.sd84_percent, 2),
                f"{r.physical_nll:.2f} ± {r.physical_nll_se:.2f}",
                f"{r.sw_median:.2f} / {r.sw_max:.2f}",
                pct(r.coverage68),
                f"{r.train_seconds:.1f} / {r.infer1024_seconds:.3f}",
            ]
        )
    timing = info("latency")
    scores = info("paired_scores")
    configs = info("configuration")
    archived = sum(
        json.loads((ARCHIVE / (f + ".json")).read_text())["seconds"]
        for f in configs["train_files"]
    )
    replay = sum(v["seconds"] for v in configs["train_shards"].values())
    mcmc = sum(info(f.stem)["seconds"] for f in OUT.glob("chain*.json"))
    lr = read("learning_curves")
    ls = []
    for (rep, arch), g in lr.groupby(["rep", "arch"]):
        cfg = info(rep + "_" + arch)
        ls.append(
            [
                rep,
                arch,
                (
                    "4 components, width 64"
                    if cfg["variant"]
                    else "2 components, width 48"
                )
                if arch == "MDN"
                else f"3 transforms, width {[48, 64][cfg['variant']]}",
                cfg["params"],
                *[f"{x:.2f}" for x in g.sort_values("n").val_nll],
                f"{cfg['tuning_seconds']:.1f}",
            ]
        )
    r = b.query('rep=="R1" and method=="MDN"').iloc[0]
    setup = (
        timing["paired_simulation_and_fit_64_s"] / 64 * (8160 + 256)
        + r.search_seconds
        + r.feature_seconds
        + r.calibration_seconds
    )
    ref = diag.query('case=="real" and rep=="R1"').iloc[0]
    break_even = setup / (ref.seconds - r.infer1024_seconds)
    write(
        "koi97_architecture_benchmark.md",
        f"""
# Full-covariance mixture network versus spline flow on KOI-97.01

The MDN is competitive on this nine-parameter problem. It gives the better average held-out joint log score at both representations and trains faster. The joint comparisons show meaningful failures for both estimators on individual test cases. Neither run establishes a reliable architecture winner across transit geometries.

{table(["Rep", "Estimator", "Training cases", "Real ρ, kg/m³ [68%]", "ρ half-width / median", "Real s_d, % [68%]", "Test physical NLL ± SE", "Synthetic SW median / max", "ρ coverage at 68%", "Train / 1,024-draw seconds"], rows)}

SW includes the qualified matched synthetic cases, including the legacy discrepancy case. These constitute a purposive stress suite. NLL is in nats per nine-dimensional observation under the stated physical-coordinate measure. More negative values indicate higher probability density at held-out truths. The paired difference MDN minus NSF is **{scores["R0"]["mean"]:.2f} ± {scores["R0"]["paired_se"]:.2f}** on R0 and **{scores["R1"]["mean"]:.2f} ± {scores["R1"]["paired_se"]:.2f}** on R1 (one SE). The R1 difference is modest relative to the sampling error. A different observation operator also changes the conditional target and its entropy, so a cross-representation NLL difference cannot establish information loss by itself. {link("Integrated table", "benchmark.csv")} · {link("Paired score differences", "paired_scores.json")}

## Controlled comparison

All four models share each simulated truth, realization of all 98 nuisance draws, measurement noise, preliminary circular fit, residual channels, physical support and splits. Each receives 224 inputs and the same learned linear residual encoder. The preprocessing uses the estimated transit shape and fit covariance to define local coordinates, with a scatter-based CDF for log dispersion mixed with 2% uniform mass. The exact summary MCMC integrates the full covariance independently of these approximate network features.

Both networks use the same invertible transformations for density, b, radius ratio, limb darkening, eclipse coordinates, effective epoch and s_d. Conditional density and epoch bounds depend on the sampled orbit. We intersect the physical-density and apparent-density support and map each standardized eclipse coordinate through 12 atanh(z/12). The inverse obeys the original finite eclipse bounds. The physical likelihood score includes the determinant through kg/m³, measured h and k, seconds and fractional s_d. Full Cholesky factors give each MDN component its own nine-dimensional covariance. The NSF retains three Zuko spline transforms with six bins. The previous R0 checkpoint remains available for historical reproduction; this comparison refits both heads with the shared coordinates and feature set. No global coverage correction is applied. [Neural implementations](../scripts/koi97_bench_neural.py)

Each architecture gets two candidate configurations, the same AdamW settings, seed 17291, batch size 128, 65-epoch cap and nine-epoch validation patience. For MDN the candidates have 2 or 4 mixture components and hidden widths 48 or 64. For NSF the established width 48 competes with width 64. The conditional log score on the same 256 validation observations selects the checkpoint. Frozen winning configurations were also trained on smaller training prefixes. This tests simulation budget at a fixed architecture; training-seed variability remains unmeasured.

{table(["Rep", "Head", "Selected configuration", "Parameters", "Val NLL, 1,504", "Val NLL, 3,552", "Val NLL, 8,160", "Two-fit seconds"], ls)}

![Physical posterior ridges on the real star and stress cases]({LINK}figures/joint_ridges.png)

For the real R1 observation, density–k correlation is −0.993 in MCMC and both networks. Epoch–h correlation is +0.979 in MCMC, +0.978 in MDN and +0.974 in NSF. In the second high-e case, the NSF still recovers a density–k correlation of −0.993, yet assigns one k quartile 11.9 percentage points more or less probability than its reference 25%. The orientation of both ridges is partly imposed by transit physics. The reference-quartile mass errors, transverse shifts and nine-dimensional distances quantify how accurately the estimators weight different portions of these ridges. See the [matched posterior checks](koi97_posterior_validation.md) and {link("full distance table", "joint_distances.csv")}.

## Compute and amortization

Timing uses the same macOS arm64 host with single-threaded Torch. A repeated sequential latency test includes a fresh transit-fit embedding, feature construction, support checks and 1,024 physical-coordinate-ready internal samples. The measured replay cost for paired training summaries was **{replay:.0f} s**, reusing the archived transit fits. The parent simulation and two-stage fit shards originally took **{archived:.0f} s**. A fresh 64-case timing for the present paired simulator plus shared fit took **{timing["paired_simulation_and_fit_64_s"]:.2f} s**. Held-out calibration and predictive evaluation took {b.calibration_seconds.min():.0f}–{b.calibration_seconds.max():.0f} s per model on the 512 Gaussian tests. Production jobs sometimes ran concurrently, so their summed elapsed times are resource-accounting figures.

Across new reference pilots, failed attempts, refinements and final runs, the sum of elapsed MCMC job times was **{mcmc / 3600:.2f} h**. The real R1 production comparison took {ref.seconds:.1f} s including proposal preparation, after its earlier initialization. Its minimum physical ESS was {ref.min_ess:.0f}. Using the 64-case timing for training and validation generation, plus MDN feature preparation, both tuning fits and the test-calibration cost, gives an illustrative upfront cost of {setup:.0f} s. Dividing by the measured real-reference cost less latency gives **about {break_even:.1f} same-design calls** to recover that compute. The calculation assumes identical designs and machine load, compares different effective sample counts and excludes methodological development, collection, fresh reference validation and transfer to a new star. The hard-case errors prevent treating this estimate as a demonstrated scientific speedup. {link("Warm latency and simulator timing", "latency.json")} · {link("Learning curves", "learning_curves.csv")}

## Reproduction and files

Use the existing Python environment from the repository root. All new artifacts are under results/koi97_archbench. Original observations, checkpoints and published chains are inputs. The command below runs the stages in order. The stage names data, neural, reference and analysis may also be run separately.

~~~sh
sh scripts/run_koi97_benchmark.sh all
~~~

The NPZ simulation shards contain internal truth v, paired y indexed R0 then R1, the common fitted center, Cholesky factor L, context and one scatter CDF per representation. The common fold is deterministic from the observed timestamps and errors. PT files contain architecture state dictionaries with feature normalization. The selected JSON names the variant to load using Neural(Projection("R1"), "MDN") or the corresponding NSF. Its sample method accepts (observation, embedding, count, seed). The log_prob method takes internal-coordinate rows and returns log density with respect to physical coordinates. The archive stores simulation and posterior values in the internal order specified by configuration.json. Convert them with physical_samples(design.row, v) for scientific interpretation.

Chain NPZ arrays have axes chain × step × nine. The archived full real chain additionally stores derived density. Neural case files contain v and posterior predictive diagnostics. Independent-test files store 512 neural samples per case, plus per-case scores and strata. All intervals in these notes use physical density before taking quantiles. Re-running regenerates outputs in the new experiment directory. [Stage commands](../scripts/run_koi97_benchmark.sh) · {link("Configuration and FITS digest", "configuration.json")} · {link("Checkpoint, draws and figures directory", "")} · {link("Test results", "tests.txt")}
""",
    )


def decision(b, diag, dist):
    rr = dist.query('rep=="R1" and comparison in ["MDN","NSF"] and qualified')
    x = rr.loc[rr.max_abs_shift.idxmax()]
    r = dist.query('rep=="R1" and comparison=="vs_full" and case=="real"').iloc[0]
    half = dist.query(
        'rep=="R1" and comparison=="chain_halves" and qualified'
    ).sw.median()
    gates = diag[~diag.qualified]
    caveat = (
        "All reported references passed the chain gate."
        if gates.empty
        else (
            "The following references also remain below the chain-quality gate: "
            + ", ".join(gates["case"] + " " + gates.rep)
            + "."
        )
    )
    write(
        "next_stage_decision.md",
        f"""
# Advancement decision for stellar-density NPE

**NO-GO for the full ten-parameter model or cross-KOI inference.** Continue the existing nine-parameter experiment on KOI-97.01 with R1. This decision follows matched synthetic posterior discrepancies and a remaining loss of limb-shape information in the real light curve. {caveat}

| Question | Finding |
|---|---|
| Does more event information help? | Yes for event-depth dispersion. The real matched median moves from 0.908% to 0.752% of depth, versus 0.732% in the full window. Real density remains near 234–237 kg/m³ with roughly 12% fractional uncertainty. |
| What is lost in compression? | R1 recovers much of the dispersion information. Its largest real median shift against the full-window posterior is {r.max_abs_shift:.2f} full half-widths in {r.largest_param}. The omitted continuum shoulders explain very little of this difference. |
| How accurate is the neural approximation? | The physical ridge orientations are usually recognizable. One qualified R1 case ({x["case"]}, {x.comparison}) shifts {x.largest_param} by {x.max_abs_shift:.2f} matched half-widths. The median R1 split-reference SW noise floor is {half:.2f}. Difficult-case distances exceed that scale. |
| Is the simpler architecture competitive? | Yes. MDN achieves a better mean physical log score on both representations with lower fit and sampling costs. NSF gives smaller joint distances in several cases. Neither estimator dominates calibration, held-case posterior shape and compute simultaneously. |
| Does calibration justify expansion? | Density covers the truth about 70% of the time at nominal 68%. Some other marginals under-cover. Selection on high true eccentricity accounts for a substantial conditional density-coverage deficit in the exact-prior control and in matched chains. It cannot explain a same-summary neural–MCMC discrepancy. |
| Does single-target amortization justify moving across stars? | Inference is fast once trained, but both the simulator and embedding are conditioned on this star's design. Cross-target fidelity and its amortization cost are unmeasured. |

## Smallest next experiment

1. **Test the orbit–density boundary first.** In the lower-density case, 49% of R1 MDN draws and 61% of NSF draws pair an orbit with a preliminary apparent density that would imply an out-of-prior physical density. Exact-summary MCMC gives 0.66%. Keep R1, the simulator, both heads and the 8,160 training cases fixed. Add a feature or bijective orbital preconditioner that integrates eclipse-prior mass against the *uncertainty* in the apparent-density fit and the physical bounds, retaining full support. Use observation 345 for development, then evaluate fresh lower- and upper-boundary cases with independently diagnosed chains. Compare wrong-side orbital mass, q₂ and density ranks, and the joint distance. Repeat with a second seed before increasing the simulation budget. This isolates the effect of the feature or transform.
2. **Test the residual compression loss before enlarging the physical model.** Add one event-wise projection orthogonal to the depth template and sensitive to limb shape. Keep the same folded bins and propagate every covariance term. Compare its exact-summary MCMC with R1 and the unbinned reference on the real star and the existing paired synthetic full-window cases. This isolates representation error without requiring another neural architecture.
3. **Retain a real-noise check.** Use an independently held contiguous donor block or quarter for a predeclared lag/variance statistic. Upstream clipping and selection, long-timescale covariance, genuine grazing geometry and new observing designs remain outside the validated domain.

For the next decision, require a diagnosed reference for each predeclared hard stratum, repeatable improvements in joint distance relative to the split-chain floor and acceptable marginal/ridge mass errors with uncertainty. Check the downstream scientific quantities, particularly q₁, radius ratio and s_d, alongside density. The independent seismic and Gaia densities played no role in training, selection or this decision.

[Representation comparison](koi97_representation_comparison.md) · [Posterior validation](koi97_posterior_validation.md) · [Architecture and cost](koi97_architecture_benchmark.md) · {link("Machine-readable comparison", "benchmark.csv")}
""",
    )


if __name__ == "__main__":
    main()
