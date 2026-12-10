# KOI-97.01 · geometry, density bounds and proposal overlap

**NO-GO.** At 8,160 training simulations, 16/120 case–network comparisons passed the frozen joint and median gates. The non-grazing subset passed 16/64. Counting each light curve once, 4/15 passed for at least one configuration and 1/15 passed for all eight. 15/16 fresh stress observations had independently diagnosed exact-R1 references. 0 old case–proposal comparisons qualified as stable recovery of probability allocation. The results concern synthetic observations at this star's actual sampling times under the specified event and noise model.

## Exact-likelihood importance diagnostic

We tested both archived architectures, both base and joint transforms, the first training realization and seed 17291 on each of the six earlier failures. Each proposal supplied two separately seeded batches of 1,024. The native coordinates v include apparent log density, standardized eclipse residuals and u=ln s_d. Inside the full physical and computational support the log target in v is log L_R1 − (z_h²+z_k²)/2 + constant. The physical-volume determinant is ln(10) ρ s_d σ_h(z_h) σ_k(z_k), where the component scales use the measured side-specific errors. Dividing the native target by that determinant and subtracting the network log density in the same physical measure yields the log ratio up to a case-specific evidence constant. Neural density includes the entire invertible embedding-dependent Jacobian. Constants cancel on normalization. Direct finite-difference tests in both coordinate systems and both neural transforms verify this cancellation.

The tables use unsmoothed self-normalized weights. ESS = 1/Σw², alongside largest weight, top-1% mass, evidence disagreement between halves and a diagnostic generalized Pareto maximum-likelihood shape fit to the largest min(N/5,3√N) raw ratios. A dash indicates an unavailable metric. The raw tail fit and the threshold are diagnostics; no smoothing or interval inflation entered the reported corrections. Machine-rounded boundary values with undefined density are counted and invalidate a stable-correction claim. [Tail diagnostic background](https://www.jmlr.org/papers/v25/19-556.html).

| Old case | ESS range / 2,048 | Max weight range | Pareto k range | Raw SW median | Weighted SW median | Stable / 4 | Undercoverage / 4 |
|---|---|---|---|---|---|---|---|
| grazing1 | 1.3–6.5 | 0.27–0.87 | 3.04–10.35 | 15.73 | 0.71 | 0 | 4 |
| grazing2 | 1.0–16.9 | 0.10–0.98 | 1.26–16.06 | — | — | 0 | 0 |
| lower1 | 28.6–104.2 | 0.05–0.09 | 0.36–1.21 | 1.98 | 0.16 | 0 | 2 |
| near1 | 9.4–29.7 | 0.11–0.24 | 0.81–2.59 | 0.87 | 0.34 | 0 | 4 |
| near2 | 3.5–58.4 | 0.07–0.51 | 0.72–2.10 | 1.25 | 0.40 | 0 | 3 |
| normal1 | 12.0–23.2 | 0.11–0.23 | 1.01–1.95 | 1.42 | 0.28 | 0 | 4 |

Each row spans four proposals. 20/24 had qualified references; grazing2 retains its previous reference limitation. We define a high-target region using the median native log posterior of 512 independent-chain subsamples (128 per chain). Zero proposal hits, or more than 20% of reference ratios exceeding the largest sampled proposal ratio, identifies empirical undercoverage at this draw budget. A concentrated or unstable set of weights alone cannot locate absent probability. Stable recovery also requires full ESS ≥100, each half ESS ≥30, each half maximum weight ≤0.10, k<0.7, resolved density evaluations, and independent half-batch agreement with MCMC. 17 comparisons show finite-budget undercoverage; 7 are inconclusive, including any lacking a reference. A decrease in a weighted distance has to be interpreted alongside these checks. [Per-proposal ratios, raw and corrected distances and half-batch scores](../results/koi97_factorial/importance.csv).

In grazing1 the four proposals placed 0–4 of 2,048 draws each in the region containing half the reference subsample. For 89.5–96.9% of reference draws the posterior-to-proposal ratio exceeded the largest sampled proposal ratio. This diagnoses too little proposal probability in a substantial reference region at this sampling budget. The observations cannot establish a mathematically absent mode.

![Weight stability and corrected distance](../results/koi97_factorial/importance.png)

## Geometry × density boundary

The fixed-period P2 simulator samples log₁₀ρ uniformly on [2.1,3.4] in kg/m³, b on [.02,.98], r on [.025,.18], q₁ and q₂ on [0,1], epoch offset on [−300,300] seconds and ln(s_d) on [−8,−2]. The two native eclipse residuals have standard normal densities and transform with each side's KOI-97 eclipse error. The inherited apparent-density box, standardized-component bounds and detached-orbit geometry truncate this joint measure. Conditioning on the outer event data propagates baseline uncertainty into R1.

Sixteen independent matched quartets share eclipse components, q₁, q₂, epoch, depth dispersion, actual cadence times and measurement uncertainties. Interior log₁₀ρ is uniform on [2.45,3.05]. Boundary cases lie 0.005–0.035 dex inside the original limits [2.1,3.4], alternating lower and upper with block number. Non-grazing b is drawn from [.25,.72]; grazing b=1−αr, α∈[.55,.90]. Radius is solved per observation to match a target signal strength drawn inside the common attainable range. Independent noise is drawn after selection. Every sampler and estimator uses the **full P2 prior**. Evaluation truth and group labels never enter the neural features, prior or likelihood.

Formal noiseless cadence SNR spans 183–3069; the largest within-quartet relative mismatch is 7.7e-11. With the full R1 Gaussian covariance, the median and worst within-block max/min SNR ratios are 1.055 and 1.157. Radius distributions consequently differ. These contrasts describe SNR-matched transit geometries at fixed observing conditions; a derivative with respect to impact parameter alone would require another design. [Design and realized nuisance-adjusted SNR](../results/koi97_factorial/matched_design.csv) · [Frozen criteria and seeds](../results/koi97_factorial/design.json).

| Group | Independent light curves | Qualified MCMC cases | Median R1 SNR | MDN SW 2,048 → 8,160 | NSF SW 2,048 → 8,160 | 8,160 gate passes |
|---|---|---|---|---|---|---|
| NI | 16 | 4 | 392 | 1.97 → 0.30 | 1.31 → 0.40 | 2/32 |
| NB | 16 | 4 | 372 | 1.51 → 0.28 | 1.00 → 0.33 | 14/32 |
| GI | 16 | 4 | 405 | 9.84 → 12.03 | 1.21 → 1.05 | 0/32 |
| GB | 16 | 3 | 398 | 8.12 → 21.63 | 2.77 → 2.16 | 0/24 |

The five-dimensional distance and absolute marginal median shifts at 8,160 are shown below. A unit shift corresponds to one matched-reference 68% half-width. The matched file also records each method's posterior grazing probability and mass within 0.04 dex of each imposed density edge. [Reference recovery on known truths](../results/koi97_factorial/reference_recovery.csv) · [Coverage disagreements on identical MCMC-scored cases](../results/koi97_factorial/matched_coverage.csv).

| Arch | Group | SW₅ | Split floor₅ | ρ shift | b shift | r shift | q₂ shift | s_d shift |
|---|---|---|---|---|---|---|---|---|
| MDN | GB | 9.45 | 0.10 | 0.26 | 0.62 | 0.89 | 0.53 | 0.26 |
| MDN | GI | 7.13 | 0.12 | 0.49 | 0.58 | 1.27 | 0.58 | 0.13 |
| MDN | NB | 0.27 | 0.08 | 0.08 | 0.20 | 0.21 | 0.31 | 0.15 |
| MDN | NI | 0.36 | 0.08 | 0.10 | 0.39 | 0.48 | 0.39 | 0.12 |
| NSF | GB | 1.27 | 0.10 | 0.60 | 0.48 | 0.29 | 0.70 | 0.21 |
| NSF | GI | 0.61 | 0.12 | 0.48 | 0.73 | 0.82 | 0.93 | 0.35 |
| NSF | NB | 0.30 | 0.08 | 0.13 | 0.30 | 0.39 | 0.41 | 0.14 |
| NSF | NI | 0.42 | 0.08 | 0.23 | 0.53 | 0.65 | 0.54 | 0.09 |

NI/NB are non-grazing interior/boundary; GI/GB are grazing interior/boundary. Distances are medians over cases and four training configurations per architecture. The original first two MCMC quartets realized formal SNRs of 2,848 and 3,069. Before reviewing fresh reference outcomes, we registered two supplemental quartets closest in log SNR to the cohort median, separately for the lower and upper boundary (blocks 6 and 7 at 512 and 894). All thresholds and the original primary test remain fixed. [Supplemental design](../results/koi97_factorial/supplement.json).

| MCMC cohort | Cases scored | 8,160 gate passes / comparisons | Median SW₉ |
|---|---|---|---|
| primary | 8 | 6/64 | 0.73 |
| supplement | 7 | 10/56 | 0.48 |

All reference runs include neural draws when constructing their initial proposals. For truth-stratified grazing cases the sampler also uses an observation-based search over the full impact-parameter range to construct proposal coordinates. Group labels affect sampler efficiency only. The exact likelihood, prior, acceptance target and parameter support are common to all four groups. Chain diagnostics cannot exclude a region that every chain missed.

 Four independent chains must satisfy max rank-normalized split R̂ ≤1.01 and minimum integrated-time ESS ≥400. Worst selected R̂ = 1.00935; minimum ESS = 458. Missing references: GB06. Only qualified references contribute scores. The case gate is SW₉ ≤ split-reference floor + 0.20 and absolute density and b median offsets ≤0.30 reference 68% half-widths. SW uses a common reference whitening and 64 fixed directions, log density/log dispersion, 512 projected quantiles, 2,048-draw block reference samples. SW₅ uses (ρ,b,r,q₂,s_d) with its own whitening. These settings support exact empirical weighted quantiles alongside unweighted comparisons. Tables retain both distances and all five standardized median shifts. [Matched comparisons](../results/koi97_factorial/matched.csv) · [Chain attempts](../results/koi97_factorial/references.csv).

| Architecture | Paired SW₉ contrast (8,160) | Complete blocks | Mean | Per-block values |
|---|---|---|---|---|
| MDN | grazing_interior | 4 | 32.93 | 0:22.565;1:101.96;6:0.87315;7:6.3308 |
| MDN | grazing_boundary | 3 | 33.86 | 0:10.007;1:17.936;7:73.639 |
| MDN | boundary_nongrazing | 4 | 0.04 | 0:-0.032023;1:0.59956;6:-0.4818;7:0.077271 |
| MDN | boundary_grazing | 3 | -9.54 | 0:-12.59;1:-83.425;7:67.386 |
| MDN | interaction | 3 | -9.76 | 0:-12.558;1:-84.025;7:67.308 |
| NSF | grazing_interior | 4 | 8.73 | 0:0.35681;1:33.298;6:0.4387;7:0.83681 |
| NSF | grazing_boundary | 3 | 24.06 | 0:0.43466;1:1.9375;7:69.797 |
| NSF | boundary_nongrazing | 4 | -0.07 | 0:-0.10341;1:0.04977;6:-0.22775;7:0.010479 |
| NSF | boundary_grazing | 3 | 12.54 | 0:-0.025565;1:-31.311;7:68.971 |
| NSF | interaction | 3 | 12.56 | 0:0.07785;1:-31.361;7:68.961 |

Positive contrasts mean larger discrepancy for the first regime named. There are at most four independent MCMC blocks per contrast: the individual paired values are more informative than the empirical bootstrap limits. The 16-block contrasts for credible-interval hits have a larger observational denominator. Stress-stratified coverage need not be nominal conditional on selected truths. [All paired contrasts](../results/koi97_factorial/factorial_contrasts.csv). Posterior-predictive checks use 24 replicates per model–observation on scored cases; reference fold tail fractions range from 0.12 to 0.96, event-projection fractions from 0.33 to 0.88. These checks have coarse resolution. [Predictive checks](../results/koi97_factorial/ppc.csv) · [Differences by geometry and budget](../results/koi97_factorial/predictive_groups.csv). Corner overlays for selected cases (dashed gray line on the b–r panel marks b+r=1): [NI00](../results/koi97_factorial/corner_NI00.png) · [GI00](../results/koi97_factorial/corner_GI00.png) · [GI01](../results/koi97_factorial/corner_GI01.png) · [NB01](../results/koi97_factorial/corner_NB01.png) · [GB01](../results/koi97_factorial/corner_GB01.png).

## Training budget and uncertainty calibration

![Probability assigned to grazing geometry and to either density edge. Each point is one observation; the marker is the median over four training configurations and the vertical line spans them.](../results/koi97_factorial/region_probabilities.png)

![Within-block geometry contrasts. Numbers identify independent observing simulations.](../results/koi97_factorial/paired_geometry.png)

The joint parameterization, safe ±0.34 d R1 operator, 98 SC events, three-start features, 224 network inputs, validation set, early stopping and architecture settings remain fixed. Two independent simulation streams each provide nested training prefixes of 2,048, 4,096 and 8,160. Every prefix is crossed with two optimization seeds. Four previous small checkpoints are reused where applicable (one seed, two datasets and two architectures). Prior-predictive evaluation uses 384 newly generated independent light curves, shared across configurations. No test or real-star outcome enters model selection.

| Arch | Train | ρ 68% | b 68% | r 68% | q₂ 68% | s_d 68% | 9D HPD 68% | 9D ellipsoid 68% | Physical NLL |
|---|---|---|---|---|---|---|---|---|---|
| MDN | 2048 | 65.8% | 75.8% | 79.8% | 75.4% | 63.4% | 52.5% | 67.1% | -18.75 |
| MDN | 4096 | 68.6% | 74.7% | 75.6% | 71.9% | 64.3% | 53.4% | 65.2% | -19.75 |
| MDN | 8160 | 67.8% | 72.0% | 71.3% | 71.5% | 64.5% | 56.4% | 67.0% | -20.55 |
| NSF | 2048 | 58.4% | 67.0% | 68.0% | 64.6% | 60.2% | 47.1% | 59.0% | -4.15 |
| NSF | 4096 | 61.3% | 61.7% | 62.4% | 58.8% | 60.0% | 44.0% | 55.9% | -4.79 |
| NSF | 8160 | 63.6% | 59.4% | 59.2% | 59.6% | 61.9% | 43.9% | 53.6% | -5.40 |

Equal-tailed intervals, physical-coordinate highest-density ranks and split-draw Mahalanobis rank regions are checked at 50/68/90/95%. HPD coverage uses conservative ranks if numerical saturation occurs; the accompanying table gives the possible upper coverage too. For the ellipsoid diagnostic, half the draws define a center/covariance and the other half set the radial reference. The latter is a joint calibration probe on the learned distribution. A rank close to uniform for one joint statistic cannot validate every posterior direction. Each individual configuration has observation-level Wilson intervals. [Marginals, ranks and interval widths](../results/koi97_factorial/marginal_calibration.csv) · [Joint coverage, rank distances and numerical exceptions](../results/koi97_factorial/joint_calibration.csv).

The earlier 55.7% was estimated on a different cohort. With the **same archived weights** on these 384 observations, the 2,048-model coverage is MDN 63.8%, NSF 60.5%. On the new paired cohort the 8,160-model s_d hits are MDN 64.5% [59.9, 68.8]; NSF 61.9% [57.7, 66.1] (95% observation-bootstrap intervals). The paired changes from 2,048 are MDN +1.0 pp [-1.2, +3.3]; NSF +1.7 pp [-0.3, +3.6]. Replicate means average the same four networks per observation. These intervals quantify observation sampling at fixed trained checkpoints. [Paired contrasts](../results/koi97_factorial/paired_budget.csv).

| Arch | Train | Δ NLL data | Δ NLL optimizer | Δ s_d coverage data (pp) | Δ s_d coverage optimizer (pp) |
|---|---|---|---|---|---|
| MDN | 2048 | 0.05 | 0.27 | 0.3 | 0.8 |
| MDN | 4096 | 0.05 | 0.12 | 1.7 | 1.7 |
| MDN | 8160 | 0.08 | 0.15 | 0.5 | 0.8 |
| NSF | 2048 | 0.10 | 0.15 | 0.9 | 0.9 |
| NSF | 4096 | 0.08 | 0.08 | 3.8 | 3.8 |
| NSF | 8160 | 0.08 | 0.08 | 2.0 | 1.7 |

Contrasts are absolute differences at fixed optimizer or fixed simulation set, averaged across the other factor. Two levels per factor give descriptive contrasts with limited precision. [Crossed training contrasts](../results/koi97_factorial/replication_contrasts.csv).

![Geometry and budget comparisons](../results/koi97_factorial/geometry_budget.png)

![Prior-predictive joint rank CDFs](../results/koi97_factorial/joint_calibration.png)

## Can an observation flag a failing result?

Numerical support matters for density-based uncertainty. Some MDN draws round to a continuous support endpoint during inverse transformation. The strict check flags these even when the discrepancy is within floating-point tolerance. At 8,160 the most frequent MDN stress endpoint is q₁ (8941 draws); several bounds can coincide. The distances use the returned samples. For physical-density ranks we report the range obtained by assigning all unresolved densities to either side of the truth. For PPCs, 22 of 9000 scheduled replicates could not be evaluated by the transit model; the per-case file records the rejection count, the evaluable-draw mean and unconditional bounds on its tail fraction. [Coordinate-level counts on all stress observations](../results/koi97_factorial/support_by_coordinate.csv).

| Arch | Prior draws with unresolved log q | Prior draws | HPD68 lower (%) | HPD68 upper (%) | Stress draws outside open support | Stress draws | Beyond tolerance |
|---|---|---|---|---|---|---|---|
| MDN | 12505 | 786432 | 56.4 | 58.9 | 15042 | 262144 | 0 |
| NSF | 0 | 786432 | 43.9 | 43.9 | 0 | 262144 | 0 |

The frozen observable rules use a preliminary fitted b+r ≥0.98, a 256-draw raw importance ESS<20 or maximum weight>0.20, or their union. Truth and reference MCMC enter only subsequent scoring. Screening is evaluated separately for the two primary 8,160 models (dataset 1 and seed 17291); the rules were fixed before the fresh matched tests. Positive denotes failure of the nine-dimensional and median gate.

| Arch | Rule | TP | FN | FP | TN | Flagged across 64 (%) |
|---|---|---|---|---|---|---|
| MDN | geometry_flag | 5 | 8 | 0 | 2 | 34.4 |
| MDN | weight_flag | 7 | 6 | 0 | 2 | 67.2 |
| MDN | flag | 7 | 6 | 0 | 2 | 68.8 |
| NSF | geometry_flag | 5 | 9 | 0 | 1 | 34.4 |
| NSF | weight_flag | 7 | 7 | 0 | 1 | 68.8 |
| NSF | flag | 7 | 7 | 0 | 1 | 68.8 |

The denominators for false positives and false negatives are respectively the number of reference passes and failures. A rule flagging almost everything offers little useful triage. [All 64 observations](../results/koi97_factorial/screening.csv) · [Confusion counts](../results/koi97_factorial/screening_performance.csv).

## Scope and cost

**A · Budget.** Larger training sets reduced the case-level median nine-dimensional distance for 23/30 paired case–architecture comparisons. The gate pass count changed from 2/120 to 16/120. Prior-predictive conditional NLL also allows paired comparison at fixed datasets and seeds. Increasing to 8,160 can reduce error substantially in individual observations. The remaining joint miscalibration, paired s_d coverage intervals, and residual failures preclude treating this budget as a general fix. Some grazing-boundary neighborhoods are sparsely sampled even at the larger budget. Exploratory counts use the same density band and geometry, ≤0.08 dex in log density, ≤0.02 in r, and SNR within a factor of two. Counts measure available training examples only. [Training neighborhood counts](../results/koi97_factorial/training_neighborhoods.csv).

**B · Probability on the supported geometry.** The case GI01 illustrates a failure away from either density edge. Its truth is 432.3 kg/m³. Its MCMC grazing probability is 1.000, and the sampled posterior masses at the lower/upper edges are 0.000/0.000. Median neural grazing probabilities at 8,160 are 0.146 (MDN) and 0.000 (NSF). All three preliminary fits landed on the same side, with winning b+r=0.874 and q₂=1.180; this circular fitting approximation admits q₂ up to 1.18. The full inference prior restricts q₂ to [0,1]. An exploratory replay restricted only the preliminary q₁,q₂ upper bounds to 1. Its winning b+r=1.033 and χ²=74.2 (original 454.8). The trained networks, reference and blind scores kept their original features. The two larger datasets have 28 and 38 local training examples by the above diagnostic. A mistaken local fit and low probability allocated to the MCMC-supported branch provide a specific failure mechanism to test; the design does not separately identify the causal shares of encoder, transport and training sparsity. Both algorithms condition on identical R1 data, so discarding information when forming R1 cannot explain their disagreement with exact-R1 MCMC. [All starting points](../results/koi97_factorial/fit_branches.csv) · [Exploratory limb-bound sensitivity](../results/koi97_factorial/fit_limb_sensitivity.csv).

**C · Operational scope.** Among the primary-seed 8,160 predictions across scored observations, MDN passed 2/15 and NSF 1/15. The flag confusion counts quantify which failures escape screening. A truth-defined grazing class is unavailable at deployment; fits can assign non-grazing geometry to posterior-supported grazing observations. 3 old proposals achieved the pooled weighted gate while failing the weight-stability screen. Neither a good reweighted point estimate nor an unflagged preliminary fit supplies a validation certificate.

On 3/64 light curves the restricted preliminary fit lowered folded χ² by more than one despite optimizing within a subset of the original box. On GI01, its parameters are feasible for the original objective, directly demonstrating a missed local solution in that objective. The restricted result is a candidate starting point; its folded χ² does not measure posterior mass. This post-hoc replay changed no stored network or blind score. [Case-level optimization comparisons](../results/koi97_factorial/fit_sensitivity_comparison.csv).

**Recommendation.** Keep exact-R1 MCMC as the inference reference. First offer the existing broad fit the physically bounded solution as an additional starting point, then test a proposal retaining both grazing and non-grazing branches when the R1 likelihood supports them. Compare at equal training budgets under the original P2 measure. On a single frozen development case measure probability in the matched-reference branch, stable exact-weight ESS and reversibility near machine-rounded bounds. Freeze any change and repeat on new matched low/high-density and interior blocks before enlarging scope. No interval scale adjustment enters this result.

Training-set extensions and three-start features consumed 3766 summed shard-seconds, new training runs 251 summed timed fit-seconds and all fresh reference attempts 15507 summed sampler-seconds. Concurrent CPU jobs shared hardware; these are component costs, with reference proposal construction additional. Exact importance evaluation requires new likelihood evaluations per draw. This comparison only measures a single observing configuration under Gaussian event noise. Independent seismic/Gaia information and the real stellar density were not used for scoring.

[Reproduction script](../scripts/run_koi97_factorial.sh) · [Environment and file hashes](../results/koi97_factorial/provenance.json) · [Numerical tests](../results/koi97_factorial/tests.log) · [All samples, checkpoints, ranks and raw ratios](../results/koi97_factorial/).
