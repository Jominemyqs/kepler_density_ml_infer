# KOI-97.01 posterior reliability

**Average density coverage conceals errors in the joint posterior.** Across 512 new prior-predictive observations, nominal 68% density coverage ranges from 69.5% to 70.9%. On individual matched cases the two approximators place materially different probability along or across a physical degeneracy. The largest qualified R1 marginal displacement is 14.96 reference half-widths for q2 (NSF, density_edge).

## Independent simulations

Seed 1602 supplies 512 independent parameter and Gaussian-noise realizations. Every network saw the same 8,160 training and 256 validation realizations. Model selection used only validation likelihood. Each test observation has 512 seeded posterior draws. The table reports equal-tailed coverage and Wilson 95% intervals over test observations. SBC uses the truth rank among those draws. The marginal KS statistic measures departure from a uniform rank distribution.

| Rep | Estimator | 50% | 68% | 90% | 95% | 95% CI on 68% | Density rank KS | 68% in top true-e quartile |
|---|---|---|---|---|---|---|---|---|
| R0 | MDN | 51.4% | 70.1% | 89.6% | 95.1% | 66.0%–73.9% | 0.030 | 15.6% |
| R0 | NSF | 49.2% | 69.5% | 88.1% | 94.3% | 65.4%–73.4% | 0.043 | 21.9% |
| R1 | MDN | 51.8% | 70.9% | 88.7% | 94.7% | 66.8%–74.7% | 0.036 | 18.8% |
| R1 | NSF | 51.8% | 69.5% | 90.4% | 95.3% | 65.4%–73.4% | 0.053 | 19.5% |

![Calibration and held-quarter transfer](../results/koi97_archbench/figures/calibration.png)

The R1 NSF covers the true radius ratio in about 61% and the true dispersion in 62% of its 68% intervals. Central density coverage alone would miss both effects. Tables stratify all nine parameters by quartiles of true eccentricity, b, theoretical folded SNR, physical density, q₁, q₂ and s_d. Additional slices are b > 0.83, q₁ < 0.03 and ρ < 140 kg/m³. They include median errors, widths at all four levels, rank and predictive diagnostics. The compressed case records retain individual ranks for examining any slice. Four posterior-predictive draws per test observation support grouped checks. The dedicated cases instead have 128 draws. [Example stratified table](../results/koi97_archbench/R1_MDN_independent_strata.csv) · [Per-observation metrics](../results/koi97_archbench/R1_MDN_independent_metrics.csv.gz)

Selecting on the unobserved true eccentricity can lower Bayesian coverage even with exact inference. In a control fixing apparent density and effective epoch exactly, eclipse-prior integration gives 71.3% density coverage overall and 17.2% in the highest true-e quartile. In two different high-e cases the R1 exact-summary MCMC density truth ranks are about 0.001 and 0.979. Both tails therefore occur in the matched likelihood itself. The first case also has q₁ ≈ 0.029 and a small planet. Its R1 neural radius-ratio displacement demonstrates a separate approximation error against the same data and prior. Two matched tail cases cannot characterize an entire stratum. [Same-truth prior control](../results/koi97_archbench/idealized_eclipse_check.csv) · [Matched truth ranks](../results/koi97_archbench/matched_case_ranks.csv)

## Why the lower-density boundary fails

The preliminary fit for observation 345 has apparent log density 2.0844 and q₂ = 0.587. For each posterior draw, combine its h,k with that *same well-measured apparent density* and ask whether the implied physical density falls outside [2.1, 3.4] in log units. Only **0.66%** of R1 MCMC draws conflict with that fit, compared with **49.3% for MDN and 61.2% for NSF**. Actual neural samples satisfy the physical box. The inverse coordinate map can accommodate an incompatible orbit by moving the apparent transit parameters, placing excessive probability near the physical-density floor and limb boundary.

Among orbit draws compatible with the preliminary fit, q₂ medians are 0.588 (MCMC), 0.588 (MDN) and 0.585 (NSF). Among incompatible draws the two neural medians are both about 0.998. The NSF's overall q₂ median is 0.815 versus 0.588 for MCMC, a shift of nearly 15 half-widths. The MDN and NSF put 21% and 25% of samples above q₂ = 0.999, respectively, versus zero of the saved chain draws. None of the 45 standardized base features hits the encoder clip for this case. All three estimates condition on the identical R1 observation. This isolates a failure to learn the orbit–support dependence and shows how the shared parameter map amplifies it. It leaves open how much a greater simulation budget or a new transformation would fix. The compatible subset is a diagnostic only. All reported neural posteriors retain every draw. [Boundary attribution](../results/koi97_archbench/boundary_diagnostics.csv)

![Boundary posterior distributions](../results/koi97_archbench/figures/boundary_posteriors.png)

## Corner plots of the matched R1 posteriors

On the real star, the density–$e\sin\omega$ and epoch–$e\cos\omega$ panels show both neural estimators following the narrow MCMC ridges. In synthetic case 345 the neural density ridge bends along the lower physical-density bound. The same draws form a branch toward $q_2=1$ that carries negligible MCMC probability. The diagonal panels show how much mass accumulates there. The plus signs and dashed marginal markers indicate the injected truth for the synthetic case.

[Real-star orbital degeneracies](../results/koi97_archbench/figures/corner_R1_real.png) · [Boundary-case density and limb darkening](../results/koi97_archbench/figures/corner_R1_density_edge.png) · [All nine parameters, both observations (PDF)](../results/koi97_archbench/figures/corner_R1_all_parameters.pdf)

Each panel overlays saved draws from the two networks and the exact-summary R1 reference using common physical axes and bins. Solid and dotted curves approximate the 68% and 95% highest-density regions of each pairwise marginal, using a 60-by-60 histogram smoothed by 0.75 bin. Each target mass uses all draws as its denominator. Extreme tails outside the displayed ranges can be omitted. The diagonal histograms show probability density. Use these views alongside the matched distances and held-out coverage below.

## Independent-chain checks

Cases were chosen by design before inspecting the new network results. They include the median-e test draw, two upper-e draws with opposite k, a lower-tail nominal transit SNR, a high b, a density near the lower prior edge, the real star and the archived discrepancy case 0. The low-SNR case still has a stacked SNR near 784. The prior caps b at 0.85 and excludes genuinely grazing planets. These tests cover the supported KOI-97 design.

Four independent Metropolis chains use the exact target. Initial proposal failures triggered refits with discarded pilots. Difficult runs also used local moves and invertible polynomial proposal coordinates. Every move includes its proposal density and Jacobian. A fixed production proposal enters only the numerical sampler. Split rank-normalized/folded R̂ and integrated-autocorrelation ESS are evaluated in physical coordinates. The gate is maximum R̂ ≤ 1.01 and minimum ESS ≥ 400. 20 of 20 reported references pass. The table shows **max R̂ / min ESS**. A star denotes a failed gate. The last columns give R1 **SW ± MC SD / largest marginal median shift**, in reference half-widths.

| Case | ID | R0 chain | R1 chain | Full chain | R1 MDN | R1 NSF |
|---|---|---|---|---|---|---|
| real | real | 1.0033 / 1012 | 1.0016 / 1485 | 1.0033 / 1178 | 0.48 ± 0.04 / 0.15 | 0.28 ± 0.03 / 0.12 |
| legacy | legacy | 1.0049 / 791 | 1.0048 / 833 | 1.0099 / 496 | 0.57 ± 0.06 / 0.16 | 0.25 ± 0.02 / 0.41 |
| typical | 366 | 1.0019 / 2452 | 1.0068 / 1119 | 1.0078 / 992 | 0.41 ± 0.03 / 0.37 | 0.28 ± 0.03 / 0.44 |
| high_e1 | 310 | 1.0054 / 1184 | 1.0082 / 666 | 1.0052 / 868 | 1.13 ± 0.04 / 1.55 | 0.60 ± 0.04 / 0.78 |
| high_e2 | 119 | 1.0043 / 1793 | 1.0046 / 1056 | — | 0.30 ± 0.04 / 0.45 | 0.23 ± 0.03 / 0.41 |
| low_snr | 385 | 1.0041 / 1277 | 1.0091 / 899 | — | 1.72 ± 0.12 / 0.96 | 0.76 ± 0.05 / 0.75 |
| high_b | 170 | 1.0024 / 3941 | 1.0010 / 5274 | — | 15.59 ± 0.68 / 2.06 | 8.75 ± 0.65 / 1.27 |
| density_edge | 345 | 1.0067 / 1494 | 1.0024 / 1718 | — | 9.80 ± 0.40 / 2.61 | 15.10 ± 0.79 / 14.96 |

The 64 fixed projections use the full reference covariance of log density, b, radius ratio, q₁, q₂, h, k, epoch and ln s_d. Twenty-four block-bootstrap comparisons with 1,024 draws per side give a finite-sample distance and MC SD. Noise floors from disjoint reference chains and per-chain median spreads are saved. We also compute energy distance, orbital-coordinate KS statistics, probability in the reference ridge quartiles, transverse shifts about a cubic ridge and empirical ellipsoid masses. These empirical ellipsoids describe joint spread. Parameter-wise 68% intervals and correlation coefficients alone can agree even when tail probabilities differ. [Distances and ridge diagnostics](../results/koi97_archbench/joint_distances.csv) · [Chain stability and provenance](../results/koi97_archbench/reference_diagnostics.csv)

![Matched posterior distances](../results/koi97_archbench/figures/matched_distances.png)

## Held-quarter transfer and real observations

Q6 and Q7 each supply a separate bank of centered 32-cadence out-of-transit noise blocks. Blocks stay within an event and stop at time gaps or flags. Donor residuals enter only this transfer test. All simulations retain the same reference design and conditioning on the observed outer baseline; these are held-out **noise sources**, not independently observed target stars. The first 96 Gaussian cases, Q6 and Q7 use identical parameters and event-level Gaussian nuisances. The differences below are paired percentage points ± one case-level standard error.

| Rep | Estimator | Gaussian | Q6 | Q7 | Q6 minus Gaussian | Q7 minus Gaussian |
|---|---|---|---|---|---|---|
| R0 | MDN | 66.7% | 70.8% | 63.5% | +4.2 ± 2.9 | -3.1 ± 2.8 |
| R0 | NSF | 66.7% | 68.8% | 68.8% | +2.1 ± 3.6 | +2.1 ± 3.3 |
| R1 | MDN | 66.7% | 69.8% | 66.7% | +3.1 ± 2.3 | +0.0 ± 2.6 |
| R1 | NSF | 63.5% | 71.9% | 66.7% | +8.3 ± 3.5 | +3.1 ± 4.3 |

Real-data predictive checks probe different features. For the two R1 neural fits the replicate upper-tail fractions for folded-wing discrepancy are about 0.05–0.08. The corresponding event-projection fractions are about 0.45–0.56. In the raw outer parts of the inner window (|DT| > 0.14 d), observed lag-one correlation after centering each event side is -0.008. The 256 full-model predictive replicates give a central 95% range [-0.044, -0.003]. This local check samples different lags and windows from the previously failed out-of-transit checks. Short, previously clipped donor blocks do not establish calibration for longer correlations, upstream selection, or other stars. [Raw autocorrelation checks](../results/koi97_archbench/observed_autocorrelation.csv) · [All paired noise measures](../results/koi97_archbench/paired_transfer.csv) · [Physical residual study](koi97_model_diagnostics.md)
