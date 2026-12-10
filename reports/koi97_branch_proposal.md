# KOI-97.01 · Testing competing transit geometries

**NO-GO.** At the predeclared budget of 2,048 proposal draws, the importance-corrected branch mixture passed all reliability checks in 5/14 scored case–architecture comparisons. 7/8 blind observations had qualified matched references. Two independent SNR-matched quartets are too small for a population failure-rate estimate.

## Single development case

The old GI01 folded fit has χ² 454.80 and places b+r at 0.874. Restarting the same broad optimizer from the physically bounded limb fit yields χ² 74.21 with b+r=1.033. The separately constrained non-grazing solution has χ² 140.52. At the development observation all matched MCMC samples are grazing. Each row uses the same training realization and optimizer seed, so baseline branch probabilities can differ from the previous four-checkpoint median.

| arch | method | raw_grazing | ess | raw_sw | is_sw | unresolved | validated |
|---|---|---|---|---|---|---|---|
| MDN | legacy | 0.0757 | 1 | 94.4 | 9.71 | 345 | False |
| MDN | winner | 0.966 | 10.5 | 5.23 | 0.377 | 38 | False |
| MDN | mixture | 0.85 | 6.73 | 19.6 | 0.422 | 102 | False |
| NSF | legacy | 0 | 1 | 33.3 | 24.3 | 0 | False |
| NSF | winner | 1 | 57.3 | 0.597 | 0.327 | 0 | False |
| NSF | mixture | 0.875 | 50.3 | 4.59 | 0.316 | 0 | False |

For this synthetic case, the physical density illustrates the remaining within-branch error. Even when the single-anchor NSF assigns almost every draw to grazing geometry, its density median is displaced from the reference. Intervals below are equal-tailed and measured in kg/m³; the weighted mixture failed the predeclared stability checks.

| estimator | method | p16 | median | p84 |
|---|---|---|---|---|
| MCMC | reference | 398 | 453 | 519 |
| NSF | legacy | 506 | 574 | 636 |
| NSF | winner | 457 | 518 | 576 |
| NSF | mixture_IS | 428 | 479 | 547 |

## Blind test

We froze the training-dataset-1, seed-17291 MDN and NSF checkpoints from 8,160 simulations. The P2 prior, nine-parameter physical model, 98-event short-cadence R1 Gaussian likelihood, ±0.34-day windows and all neural weights are shared across all proposals. The two new blocks use unused indices 20 and 21 of the archived generator. Both contain non-grazing and grazing interior observations and the corresponding density boundary (lower in 20, upper in 21). Formal matched-filter SNRs are 844 and 635. Geometry and density truth labels enter only evaluation. The independent reference sampler uses the archived geometry-specific coordinate chart for proposal efficiency; every chain targets the same full P2 and R1 posterior. Reference selection requires maximum split R̂ ≤1.01 and minimum ESS ≥400. Unqualified cases: GB21.

| arch | method | cases | branch_error | raw_SW | IS_SW | ESS | raw_pass | stable_match |
|---|---|---|---|---|---|---|---|---|
| MDN | legacy | 7 | 0.000977 | 1.32 | 0.181 | 48.8 | 0 | 2 |
| MDN | winner | 7 | 0.041 | 2.45 | 0.137 | 116 | 0 | 2 |
| MDN | mixture | 7 | 0.0337 | 2.32 | 0.142 | 99.3 | 0 | 2 |
| NSF | legacy | 7 | 0 | 0.747 | 0.605 | 131 | 1 | 2 |
| NSF | winner | 7 | 0 | 0.533 | 0.344 | 116 | 1 | 3 |
| NSF | mixture | 7 | 0 | 0.55 | 0.35 | 109 | 1 | 3 |

These medians are over qualified observations; the two architectures share cases. Across 14 matched case–architecture comparisons, the new single best anchor decreased raw joint distance in 9 and the mixture decreased it in 9. The mixture decreased absolute raw grazing-probability error in 4. Equalities count as ties. The full per-case table distinguishes raw proposal probability, normalized importance-weight probability and effective sample count. SW is the reference-whitened sliced Wasserstein distance in nine dimensions; each observation has its own split-chain sampling floor. [Paired comparisons](../results/koi97_branch_proposal/paired.csv) · [Density, impact, radius, q₂ and depth-dispersion median errors](../results/koi97_branch_proposal/comparison.csv).

| case | arch | ref_grazing | raw_grazing | is_grazing | ess | raw_sw | is_sw | stable | validated |
|---|---|---|---|---|---|---|---|---|---|
| NI20 | MDN | 0 | 0 | 0 | 636 | 0.871 | 0.0778 | True | True |
| NI20 | NSF | 0 | 0 | 0 | 607 | 0.297 | 0.0866 | True | True |
| NB20 | MDN | 0 | 0 | 0 | 509 | 0.349 | 0.102 | True | True |
| NB20 | NSF | 0 | 0 | 0 | 274 | 0.316 | 0.114 | True | True |
| GI20 | MDN | 0.682 | 0.51 | 0.926 | 1.37 | 2.89 | 0.953 | False | False |
| GI20 | NSF | 0.682 | 0.466 | 0.263 | 84.9 | 0.55 | 0.459 | False | False |
| GB20 | MDN | 1 | 0.944 | 1 | 2.74 | 4.3 | 0.677 | False | False |
| GB20 | NSF | 1 | 0.995 | 1 | 36.4 | 1.22 | 0.38 | False | False |
| NI21 | MDN | 0 | 0.0337 | 0 | 109 | 2.32 | 0.142 | False | False |
| NI21 | NSF | 0 | 0 | 0 | 173 | 0.957 | 0.097 | True | True |
| NB21 | MDN | 0 | 0.0103 | 0 | 99.3 | 1.65 | 0.142 | False | False |
| NB21 | NSF | 0 | 0 | 0 | 109 | 0.489 | 0.35 | False | False |
| GI21 | MDN | 0.994 | 0.568 | 0.957 | 12.5 | 8.74 | 0.563 | False | False |
| GI21 | NSF | 0.994 | 0.752 | 0.98 | 19.6 | 2.29 | 0.49 | False | False |

The likelihood scan retained both fitted geometries in 3/8 observations (GB21, GI20, GI21). On GI21, the opposite-side physical fits differed by 0.44 native log-target units on the scan. The matched MCMC grazing probability was 0.994, compared with 0.752 for the raw NSF mixture. A branch probability integrates over the volume around the fit.

| truth_geometry | method | observations | comparisons | pure_neural_pass | stable_corrected_pass |
|---|---|---|---|---|---|
| non-grazing | legacy | 4 | 8 | 1 | 4 |
| non-grazing | winner | 4 | 8 | 1 | 5 |
| non-grazing | mixture | 4 | 8 | 1 | 5 |
| grazing | legacy | 3 | 6 | 0 | 0 |
| grazing | winner | 3 | 6 | 0 | 0 |
| grazing | mixture | 3 | 6 | 0 | 0 |

The subgroup labels refer to simulated geometry. They are available when scoring these experiments. Applying this split to a new observed system would require a separately validated observational criterion.

The largest between-chain range in grazing probability on a scored blind observation was 0.041. Within the mixture the largest difference between independent importance half-batches was 0.145. A sampled mass of zero or one records which side the finite chains visited. [Individual chain and half-batch probabilities](../results/koi97_branch_proposal/grazing_probability_diagnostics.csv).

### Frozen checkpoint sensitivity

The networks were trained with the original winning-fit features. Evaluating a frozen network at another fit changes both the input features and the physical-coordinate map. Its raw output is therefore a candidate proposal for this experiment. The numerical comparison measures the effect of that substitution; it does not establish how an estimator trained on branch-conditioned examples would perform.

Before any fresh matched-reference outcome was available, we added a secondary raw-proposal check with the other three existing 8,160-simulation checkpoints per architecture. The two independent training datasets and two optimizer seeds share the blind observations, the three proposal definitions and the posterior sampling seeds. Each range below spans four paired checkpoints. The exact-weight acceptance decision uses the original designated checkpoint only. [Secondary configuration](../results/koi97_branch_proposal/seed_sensitivity.json) · [Per-case replicate results](../results/koi97_branch_proposal/seed_sensitivity.csv).

| arch | method | checkpoints | min_cases_passed | max_cases_passed | min_median_SW | max_median_SW |
|---|---|---|---|---|---|---|
| MDN | legacy | 4 | 0 | 0 | 1.32 | 2.49 |
| MDN | mixture | 4 | 0 | 0 | 1.76 | 2.32 |
| MDN | winner | 4 | 0 | 0 | 1.75 | 2.45 |
| NSF | legacy | 4 | 0 | 1 | 0.694 | 0.749 |
| NSF | mixture | 4 | 0 | 1 | 0.55 | 0.634 |
| NSF | winner | 4 | 0 | 1 | 0.533 | 0.623 |

![Matched blind comparisons. Orange circles indicate grazing truths, blue squares non-grazing. Dashed lines mark density boundaries.](../results/koi97_branch_proposal/branch_blind.png)

## How the proposals and checks work

1. **Original.** Replay the existing three-start broad folded fit, including its original feature vector and inverse map.
2. **Best anchor.** Add the best of three physically bounded limb fits, restart the broad optimizer from that solution, and fit each side of b+r=1 with valid b, radius and quadratic limb coefficients. Map the fit Jacobian into the original coordinates before computing the same local Fisher preconditioner. Rank anchors by the best of five exact native R1 log-target evaluations scanning standardized eclipse k, with h fixed at its measurement and depth dispersion fixed to its event-proxy median. This finite scan can miss high-mass regions. Its score supplies a proposal center, not integrated branch evidence.
3. **Branch mixture.** Keep the best candidate on each side within 12.5 log-target units of the best. Allocate 1/8 of draws to the original neural proposal and divide the other 7/8 equally among retained sides. When the scan has no feasible anchor, the fallback is the original proposal. Each component can generate points on both sides. The fractions govern sampling efficiency and do not impose any branch probability on the physical posterior.
4. **Exact-likelihood correction.** In each independent half, draw fixed integer counts from the mixture. The sampling density in the denominator sums **all** component densities at each draw, using the full physical-coordinate Jacobians. Evaluate the numerator under the original P2 measure and exact R1 likelihood. Unsmoothed relative weights, two independent halves, raw tail fits and unresolved density counts are saved. A zero or tiny sample weight cannot establish a missing mode's true mass.
5. **Acceptance.** Raw and weighted joint checks require SW ≤ the split-chain floor +0.20, and stellar-density and b median errors ≤0.30 reference 68% half-widths. Corrected validation additionally requires both halves to pass; ≥100 pooled and ≥30 per-half importance ESS; each half's largest weight ≤0.10; raw Pareto k<0.7; resolved densities; and grazing mass within 0.10 of MCMC. IS_SW values for unstable rows are diagnostic estimates only.

## Within-branch shape and numerical limits

The chart scan considers up to 25 exact target evaluations per observation and is shared between architectures. The importance diagnostic requires a further 2,048 exact target evaluations per case, architecture and distinct proposal, with identical proposals cached. This cost is additional to neural sampling. Reference sampler times for every attempt are recorded separately in the chain ledger.

The next table compares the distribution *conditional on the majority MCMC branch*. Both samples are restricted to that side, a new whitening is estimated there, and the same nine-dimensional distance is computed. Each chain must supply ≥128 reference draws and the proposal ≥32 branch draws. The conditional distribution can disagree even when its total branch probability agrees. These descriptive tests were calculated after freezing the decision criteria. [All branch-conditional distances and effective sizes](../results/koi97_branch_proposal/conditional.csv).

| arch | method | scored | conditional_SW | conditional_ESS |
|---|---|---|---|---|
| MDN | legacy | 7 | 1.31 | 48.8 |
| MDN | winner | 7 | 1.43 | 116 |
| MDN | mixture | 7 | 1.39 | 99.3 |
| NSF | legacy | 7 | 1.13 | 131 |
| NSF | winner | 7 | 0.852 | 116 |
| NSF | mixture | 7 | 0.872 | 109 |

Median absolute raw-posterior median errors across scored blind cases, in units of each case's reference 68% half-width:

| arch | method | rho | b | r | q2 | sd |
|---|---|---|---|---|---|---|
| MDN | legacy | 0.25 | 0.408 | 0.489 | 0.371 | 0.145 |
| MDN | mixture | 0.0756 | 0.233 | 0.334 | 0.354 | 0.178 |
| MDN | winner | 0.109 | 0.408 | 0.317 | 0.325 | 0.184 |
| NSF | legacy | 0.391 | 0.882 | 0.8 | 0.599 | 0.198 |
| NSF | mixture | 0.201 | 0.412 | 0.546 | 0.622 | 0.153 |
| NSF | winner | 0.24 | 0.412 | 0.507 | 0.611 | 0.238 |

[Physical-coordinate 68% and 95% intervals for all nine parameters](../results/koi97_branch_proposal/physical_intervals.csv) include the reference, raw and diagnostic weighted distributions. The fractional density half-width is (ρ₈₄−ρ₁₆)/(2ρ₅₀) in physical units. Read each weighted interval together with its stability result.

For each draw of the mixture we replayed the exact RNG stream, decoded its latent coordinates, and attempted to encode them again. A discrepancy above 1e−5 denotes a maximum absolute latent difference divided by (1+absolute input coordinate) exceeding that threshold. The last column counts only finite round trips. The proposal scores retain all returned draws; a rounding-induced undefined density disqualifies a stable-weight claim. The following counts cover all eight blind observations.

| arch | n | open_support | finite_roundtrip | above_1e_5 |
|---|---|---|---|---|
| MDN | 16384 | 15518 | 15496 | 101 |
| NSF | 16384 | 16384 | 16384 | 0 |

Corner overlays show the actual **unweighted proposals** and MCMC; the weighted estimates and their stability appear in the tables. [GI01 MDN](../results/koi97_branch_proposal/corner_GI01_MDN.png) · [GI01 NSF](../results/koi97_branch_proposal/corner_GI01_NSF.png) · [GI20 MDN](../results/koi97_branch_proposal/corner_GI20_MDN.png) · [GI20 NSF](../results/koi97_branch_proposal/corner_GI20_NSF.png) · [GI21 MDN](../results/koi97_branch_proposal/corner_GI21_MDN.png) · [GI21 NSF](../results/koi97_branch_proposal/corner_GI21_NSF.png).

## Interpretation and next experiment

The development case demonstrates that supplying a better fit can move most draws onto the MCMC-supported side of contact. A successful change in grazing probability can coexist with substantial error along the within-branch posterior ridge or concentration of the exact weights. The 1/8 defensive component also spends draws on the old solution when it fits poorly. The blind comparison against the single new anchor isolates the cost or benefit of that choice. The design does not estimate population calibration, robustness to real correlated noise, or cross-target performance. No new real-star density is estimated.

Keep matched R1 MCMC as the reference. Use GI20 to estimate each geometry’s integrated likelihood times its original P2 prior mass, with independent repeats and an uncertainty on the resulting branch odds. Use GI01 to test within-grazing recovery of physical density at fixed branch membership. Keep the single best anchor as the control and audit inverse-transform failures separately. Freeze the two changes before applying the same half-batch and joint tests to new light curves.

[Freeze and checkpoint hashes](../results/koi97_branch_proposal/freeze.json) · [Observations](../results/koi97_branch_proposal/observations.csv) · [Anchor allocations](../results/koi97_branch_proposal/anchors_used.csv) · [MCMC attempts](../results/koi97_branch_proposal/reference_attempts.csv) · [Numerical round trips](../results/koi97_branch_proposal/roundtrip.csv) · [Reproduce](../scripts/run_koi97_branch_proposal.sh) · [Tests](../results/koi97_branch_proposal/tests.log).
