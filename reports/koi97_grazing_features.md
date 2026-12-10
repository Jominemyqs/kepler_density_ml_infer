# KOI-97.01 geometry features and blinded posterior recovery

**Best-of-three fitting locates a better geometric solution, but does not recover the full grazing posterior.** On the new grazing case, the seed-17291 NSF density median moves from 611 to 349 kg/m³ versus MCMC at 323 kg/m³. Its q₂ median still sits at 0.992 versus 0.669 for MCMC. The joint error remains large under both training realizations. The four matched chains assign zero sampled mass nearer the distant alternative fit in b on both the grazing and near-grazing cases; this observation does not rule out all forms of multimodality. Retaining a second fit and its score offers no consistent advantage. [Grazing corner plot](../results/koi97_robust/corner_grazing.png) · [Near-grazing corner plot](../results/koi97_robust/corner_near.png) · [Lower-bound corner plot](../results/koi97_robust/corner_lower.png).

All comparisons use P2, the original 81-bin plus 98-event R1 model, shape-first coordinates, the same simulation labels and the same width-64 MDN or NSF. The primary paired design uses 2,048 shared training and 192 validation simulations, seeds 17291 and 52093, and an independent unselected test of 192. The 8,160-simulation P0 baseline answers a different prior question. The independent-data check redraws 2,048 P2 simulations with the validation set and training seed 17291 fixed and reruns both architectures with the best-fit features.

The single start uses b=0.52. The other two starts are 0.15 and 0.95. Each fit uses the same 90-evaluation limit and objective. Best uses the lowest fold chi-square. Branches adds an indicator, log(1+Δχ²) and six scaled coordinate differences for the best alternative differing by more than 0.03 in b. A missing alternative is encoded by zeros. The scores are inputs, with no interpretation as posterior basin probabilities. All features use the observed R1 and the fixed observing design. Both networks get exactly the same inputs for a given comparison. The branch encoder has eight extra inputs. All three use the same nine-dimensional output coordinates.

The archived grazing development case moves from b=0.735 to 0.960; its best χ² changes from 94.3 to 57.6. Distinct alternatives were found in 21/192 unselected blind cases. These are optimization results; matched sampling determines posterior reliability.

| Estimator | Features | Development SW | Blind median SW | Blind gates passed (case × seed) | ρ coverage % (seed range) | q₂ coverage % |
|---|---|---|---|---|---|---|
| MDN | best | 4.36 | 1.16 | 1/14 | 68.2–69.8 | 71.9–72.9 |
| MDN | branches | 7.28 | 1.09 | 0/14 | 65.6–66.1 | 70.8–73.4 |
| MDN | single | 35.78 | 1.10 | 1/14 | 65.6–67.2 | 70.3–70.8 |
| NSF | best | 3.99 | 0.40 | 0/14 | 62.0–62.5 | 71.9–74.0 |
| NSF | branches | 2.84 | 0.40 | 0/14 | 61.5–63.5 | 69.3–71.4 |
| NSF | single | 42.25 | 0.44 | 1/14 | 54.7–55.2 | 64.6–68.8 |

| Blind case | Single SW | Best SW | Branches SW | Reference split floor |
|---|---|---|---|---|
| grazing | 14.69 | 13.64 | 14.34 | 0.23 |
| interior | 0.53 | 0.51 | 0.51 | 0.10 |
| lower | 1.08 | 1.11 | 1.07 | 0.14 |
| near | 30.20 | 6.91 | 6.38 | 0.13 |
| normal | 0.30 | 0.32 | 0.38 | 0.10 |
| shallow | 0.68 | 0.59 | 0.72 | 0.11 |
| upper | 0.56 | 0.58 | 0.71 | 0.11 |

SW values in the second table are medians across both networks and seeds. Each case uses its own reference whitening. Acceptance requires SW ≤ reference split floor + 0.20 and both physical density and b median errors ≤0.30 MCMC 68% half-width. A secondary mode inferred from a fit score alone would require additional evidence. Metropolis chains use the exact parameter-dependent R1 covariance and independent production chains. Unqualified comparisons are excluded from scores. Missing qualified references: none. Density–eccentricity and timing–eccentricity ridge statistics, joint energy distances, MC uncertainty, pointwise ranks and equal-tail intervals are retained in the machine-readable results. The independent training realization's median blind SW (both architectures pooled) is 0.98. Alternative-fit mass is also tabulated by the nearest preliminary b value, with per-chain ranges. This is a distance-based diagnostic rather than a fitted mixture probability. [Basin occupancy](../results/koi97_robust/basin_mass.csv). No support failures have been silently clipped; observed out-of-support draws across unselected tests (counted once per configuration) total 0.

![Blind geometry and coverage](../results/koi97_robust/geometry_validation.png)

[Joint metrics](../results/koi97_robust/joint.csv) · [Matched-case physical intervals](../results/koi97_robust/cases_intervals.csv) · [Reference diagnostics](../results/koi97_robust/references.csv) · [Coverage and SBC](../results/koi97_robust/calibration.csv) · [Paired posterior predictive checks](../results/koi97_robust/predictive.csv). Predictive checks compare observed and replicated standardized squared residuals separately for the fold and the event projections, averaging 24 posterior draws per primary method and case. Their Monte Carlo resolution is limited. Raw samples, seeds and checkpoints are in the same directory.

| Features | Network | Training s, seed 1 | Training s, seed 2 |
|---|---|---|---|
| single | MDN | 0.7 | 2.8 |
| single | NSF | 2.1 | 7.3 |
| best | MDN | 2.8 | 3.1 |
| best | NSF | 6.9 | 6.0 |
| branches | MDN | 2.7 | 2.8 |
| branches | NSF | 7.2 | 6.6 |

Feature generation for the archived training observations took 721.4 s for three starts and both input designs. Timings are wall clock on the shared machine with concurrent jobs; the legacy control checkpoint's original timing predates this run. The density prior and training count are identical in the primary feature comparisons.
