# KOI-97.01 duration-aware window validation

A fixed guard of **±0.34 d** covers the P1 prior, including the global timing range and half a short-cadence exposure. All 11 previously contaminated cases have zero model deficit at the revised continuum boundary. This is a statement about the assumed isolated-transit model and this archive.

## Geometric certificate

Set u to absolute true longitude from inferior conjunction. On each side, orbital separation in stellar radii is a(1−e²)/D, with D=1+k cos(u)±h sin(u). The sky separation is at least a(1−e²)sin(u)/D, including nonzero inclination. We retain every angular interval that could overlap the star (z≤1+r_max), then integrate an upper bound on dt/du=P(1−e²)^(3/2)/(2πD²) to the furthest possible contact. The rectangular enclosure uses 40 bins on each Shabram component over its full numerical support and 900 intervals in u per side. Both the physical and apparent density floors constrain a. The bound is **0.336872 d** after including the full epoch allowance and conservative exposure padding. Window selection uses no hidden injection parameters, fitted contact times or empirical quantile cutoffs. For different periods or priors the certificate must be recomputed.

The data extend to approximately ±0.445 d. There are 93,833 usable measurements inside the safe R1 summary versus 47,110 originally. Both use 81 folded bins, one projection per event, actual measurement weights, the SC-integrated transit and the full fold–event covariance. Extending the bins trades some ingress resolution for longer coverage. The template is recomputed on the corresponding bin design. The old analysis uses ±0.17 d and continuum beyond ±0.20 d. The new one uses all observed points inside ±0.34 d for the summary and actual points outside it for continuum; the transit interpolation grid covers the new window. There is no flux padding beyond measured event timestamps.

## Continuum and paired experiment

The 98 events retain their recorded polynomial orders (58 constant, 37 linear, 3 quadratic), coefficient prior scale 0.05 and Gaussian conditional coefficient covariance. Each has at least 134 clean continuum samples and full polynomial rank. 4 events have continuum on one side only. Their polynomial uncertainty is propagated; a slope inferred on one side is a model assumption. On real outer observations we also held out contiguous 12-cadence blocks (one in four), refit each polynomial on the rest and propagated coefficient uncertainty. Median held-out χ² per point was 0.984 in the legacy continuum and 0.982 in the safe continuum. This supports retaining the orders for the controlled comparison; four one-sided events and temporal covariance still warrant scrutiny. [Held-block checks](../results/koi97_robust/continuum_holdout.csv). Selected orders and upstream flags came from the collaborator's original processing. These injections test that model and do not establish the polynomial law or noise covariance for real stars.

Each new raw realization conditions on the actual safe outer observations. Within the guard we draw the event baseline, depth scatter and independent formal-error noise. Both procedures receive identical underlying measurements; the legacy baseline is refitted to its own continuum in each realization. The revised likelihood matches the generator. Calling the legacy likelihood on long events deliberately measures the consequence of its contaminated-continuum assumption. The counterfactual comparisons jointly change continuum selection and the phase-bin grid.

| Experiment | Procedure | 68% hits [Wilson 95%] | Median absolute density error | Median physical fractional 68% half-width | Median evaluation seconds |
|---|---|---|---|---|---|
| prior predictive | legacy | 49/72 [57, 78]% | 0.066% | 0.086% | 8.50 |
| prior predictive | safe | 48/72 [55, 76]% | 0.055% | 0.085% | 14.94 |
| long stress | legacy | 5/24 [9, 40]% | 0.895% | 0.207% | 9.05 |
| long stress | safe | 16/24 [47, 82]% | 0.027% | 0.052% | 16.03 |

These coverage experiments integrate one physical log-density coordinate, fixing the other eight at injection values to isolate window bias. Density is integrated on the supported prior using a global scan, bounded refinement and nonuniform local quadrature. Wall times include this repeated likelihood evaluation under concurrent CPU load. The long-event stress sample selects old-edge deficit >1 ppm and has a different coverage population.

## Fully marginalized density references

| Raw case / procedure | Injected kg/m³ | MCMC median [16%,84%] kg/m³ | Maximum R̂ | Minimum ESS |
|---|---|---|---|---|
| window0_legacy | 357.40 | 341.62 [306.54, 387.77] | 1.0062 | 1301 |
| window0_safe | 357.40 | 332.52 [296.30, 376.65] | 1.0060 | 1346 |
| window1_legacy | 40.08 | 42.59 [34.68, 53.19] | 1.0071 | 602 |
| window1_safe | 40.08 | 38.78 [34.99, 43.54] | 1.0059 | 675 |

### Nine-parameter neural coverage on the paired raw events

| Test set | Window | Network | Density 68% hits [Wilson 95%] | Median absolute fractional error |
|---|---|---|---|---|
| unselected | legacy | MDN | 41/72 [45, 68]% | 10.43% |
| unselected | legacy | NSF | 34/72 [36, 59]% | 11.74% |
| unselected | safe | MDN | 41/72 [45, 68]% | 12.27% |
| unselected | safe | NSF | 38/72 [41, 64]% | 10.87% |
| long | legacy | MDN | 19/24 [60, 91]% | 10.43% |
| long | legacy | NSF | 13/24 [35, 72]% | 12.33% |
| long | safe | MDN | 13/24 [35, 72]% | 8.37% |
| long | safe | NSF | 11/24 [28, 65]% | 7.57% |

The new continuum removes the modeled contamination and cuts conditional median absolute density error on the long injections from 0.895% to 0.027%. The neural results give a different answer about full uncertainty: long-event absolute density errors decrease, but safe-window 68% coverage is only 13/24 for MDN and 11/24 for NSF. On the unselected sample it is 41/72 and 38/72. Close nine-parameter density medians on individual MCMC cases coexist with joint SW of 3.06–4.11 for the safe models, against split floors of 0.11–0.13. The fixed window remedy therefore does not by itself validate either amortized posterior.

Both estimators use the prior-aware transform and one fixed seed, 2,048 P1 training labels and 192 validation labels. The safe networks use newly simulated safe summaries; the legacy control uses the frozen prior-audit weights. Safe continuum conditioning is identical in training and evaluation. The old networks learned the archived nuisance design; refitting each injected continuum also slightly changes their effective measurement weights and baseline covariance. Legacy results therefore include transfer across those observation conditions and the intentional continuum mismatch. This secondary neural evaluation was added after the one-coordinate experiment with architectures, priors, splits and settings held fixed. [Neural intervals and ranks](../results/koi97_robust/window_neural_ranks.csv) · [Matched-window nine-dimensional distances](../results/koi97_robust/window_neural_joint.csv)

The 101-node global scan and 321-node local integration check on both paired MCMC cases changed the conditional density medians by at most 0.0001 original 68% half-widths. [Quadrature refinement](../results/koi97_robust/window_quadrature_check.csv)

The MCMC chains free all nine coordinates. Only chains meeting R̂≤1.01 and ESS≥400 contribute intervals. Two paired examples do not estimate nine-dimensional coverage. [Reference attempts](../results/koi97_robust/chain_attempts.csv) · [Paired injection results](../results/koi97_robust/window_pairs.csv) · [Event coverage](../results/koi97_robust/window_events.csv) · [Original 192-case check](../results/koi97_robust/window_legacy192.csv)

![Window comparisons](../results/koi97_robust/window_validation.png)
