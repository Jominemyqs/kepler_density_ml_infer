# KOI-97.01 uncertainty follow-up and model decision

**NO-GO for the full ten-parameter model or cross-target inference.** The window certificate applies to KOI-97.01 and the specified P1 prior. Grazing geometry, the lower-density ridge, depth dispersion and limb darkening need independent calibration on the intended design. The two ablations intentionally isolate P1 windowing and P2 feature extraction. They do not validate a combined prior or a cross-KOI network.

## Event-depth dispersion and limb darkening

The interior1 development comparison reuses the original prior, R1 and frozen 8,160-simulation Workstream A networks. For each draw of the other eight coordinates we can recompute the conditional posterior of u=ln(s_d) using the R1 mean and complete covariance B+exp(2u)D. A generalized symmetric eigendecomposition of (D,B) evaluates the log likelihood across 241 equally spaced u values. We integrate with trapezoidal weights and mix the resulting CDFs over the neural draws (96 draws in development; 32 on each of the first 48 fresh blind cases). Only the conditional for s_d changes; errors in the mixing distribution for the other parameters propagate. This diagnostic adds an exact-likelihood evaluation step and is not a pure neural speed benchmark.

| Estimator | Seed | interior1 s_d upper 97.5%, original → update | s_d 68% hits, neural | s_d 68% hits, update | q₂ 68% coverage [Wilson 95%], 192 fresh |
|---|---|---|---|---|---|
| MDN | 17291 | 6.4% → 5.0% | 32/48 | 36/48 | 70.3% [63.5, 76.3] |
| MDN | 52093 | 11.5% → 6.0% | 35/48 | 33/48 | 71.4% [64.6, 77.3] |
| NSF | 17291 | 3.4% → 4.7% | 33/48 | 34/48 | 71.9% [65.1, 77.8] |
| NSF | 52093 | 3.9% → 5.1% | 32/48 | 34/48 | 71.9% [65.1, 77.8] |

As a check, applying the same dispersion update to the other coordinates from matched MCMC recovers its upper quantiles in each chain. [Conditional-kernel closure](../results/koi97_robust/sd_reference_closure.csv). The development MCMC 97.5th percentile is 3.1% of transit depth. The paired 48-case evaluation uses identical truths for both dispersion estimates, within a larger independent unselected set of 192 for marginal calibration. The two network seeds see the same blind cases. The same frozen q₂ estimators gave 59.0–62.5% on the earlier independent 256-case cohort and 70.3–71.9% here. Pooling the independent observations separately for each estimator/seed gives 64.5–66.3% over 448. There was no algorithmic change for q₂; cohort differences alone cannot demonstrate repair. [Cohort comparison](../results/koi97_robust/q2_cohorts.csv). Full tail intervals, coverage and rank distances with each seed are saved. Fresh P0 lower-edge case: whitened SW 1.41–2.51 across the two estimators and two seeds, versus the reference split 0.13. [P0 marginal diagnostics](../results/koi97_robust/uq_calibration.csv) · [P2 joint comparisons](../results/koi97_robust/joint.csv)

![Upper-tail and SBC checks](../results/koi97_robust/uq_validation.png)

## Generalization limits

Across qualified P2 blind references, 3/84 primary case–architecture–feature–seed combinations pass the joint and two median-error checks. These combinations share cases; this is a stress-test count, not an independent success rate. Replicated-noise discrepancies reveal model/approximation tension in specific observations; posterior predictive tail fractions based on 24 draws have limited precision. The reference predictive fractions ranged from 0.04–0.92 (fold) and 0.25–0.88 (event projections). Selected difficult tests and uncontrolled Kepler temporal covariance remain distinct from unselected simulator calibration.

## Smallest follow-up experiment

Keep the single-target, nine-dimensional model and best-of-three features. On the development grazing case, examine the joint distribution of b, q₂, Rp/Rstar and ln(s_d) at fixed ingress/egress shapes, with the exact R1 likelihood as a check. The second fit has negligible measured alternate-b mass; prioritize learning probability along the supported ridge. Then freeze the change and test several new grazing/lightly grazing observations and a lower-density case, with two equal-budget training realizations. Compare the same matched-reference distances, dispersion tails and prior-predictive ranks. For long events keep the certified continuum and compare safe-window neural calibration on a larger independent cohort before deployment. A 67-KOI network would additionally require target-specific window certificates, observation operators and host-level holdouts.

## Release boundary

The collaborator's primary release contains **67 KOIs around 58 hosts**. KOI-2925.01 and KOI-7430.01 were visually flagged by the researchers and reserved for separate analysis. The four seismic KOIs are an overlapping external validation subset. The Berger 2023 Gaia DR3 file indexes 69 KOIs, with finite iso_rho for 63; checking availability is separate from establishing independence for any particular comparison. New and old KOI-97 photometry and per-event tables agree column-by-column. The metadata comparison flags three TARGETS fields; their release-specific contents are in the verification file. The prior-box audit counts 42/67 published medians outside at least one pilot interval (34/58 hosts). The 69-target audit and its source FITS remain available separately. [Primary/reserved/external manifest](../data/catalog/release67/manifest.csv) · [Checksums and metadata changes](../data/catalog/release67/release.json) · [Prior coverage](../data/catalog/release67/prior_coverage.csv)

[Reproduction script](../scripts/run_koi97_robust.sh) · [Frozen design](../results/koi97_robust/frozen.json) · [Convergence ledger](../results/koi97_robust/chain_attempts.csv) · [Tests](../results/koi97_robust/tests.txt)
