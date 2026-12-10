# KOI-97.01: what the egress residual measures

**Fixing limb darkening caused most of the observed mean-shape error. Fixing eccentricity caused most of the apparent precision in stellar density.** A third effect, excess variation in depth among individual events, survives a good fit to the folded mean. These conclusions come from different tests on the same 98 short-cadence transits of Kepler-7 b.

Our working Bayesian reference gives **236.7 [210.6, 267.5] kg/m³** (central 68%) and **[189.5, 297.9] kg/m³** (95%). It integrates over event baselines and depth fluctuations, fits the quadratic limb profile and epoch, and propagates the external eclipse constraints. Its fractional 68% half-width, (P84 − P16)/(2 P50), is **12.0%**, compared with 0.84% in our rerun of the restricted MCMC. The overall transit shape and event depths pass targeted predictive checks. The out-of-transit temporal statistics still fail. This is a reference for a specified likelihood with measured limitations. [Reference draws](../results/koi97_model_diagnostics/event_noise_chain.npz) · [Predictive curve, density dependence and chains](../results/koi97_model_diagnostics/event_noise_reference.png)

## Evidence from the events

At +1.97 h, 73 of 97 covered events have negative residuals under the fixed-limb model. The stack is −133 ± 21 ppm using whole-event resampling. All six quarters share the sign and removing any single epoch leaves at least a 128 ppm deficit. The formal single-cadence noise is close to the measured OOT scatter. Near the feature, sampling, delivered masks, the choice of a particular event, and linear timing drift each explain little. See the [dedicated residual report](koi97_residual_diagnostics.md) for the epoch heatmap, regional comparisons, timing analysis, objective exclusion sensitivity, quality provenance and noise estimates.

## Controlled comparisons

Every row uses real observations. The intervals are central posterior quantiles in **physical kg/m³**. F uses the archived 60-bin design and its formal diagonal errors. U uses 122,177 individual measurements. P uses the same measurements before one-time detrending and profiles the selected per-event polynomials. M integrates over linear nuisance coefficients with explicit priors. The phase amplitude is the maximum absolute mean residual on the original 60-bin scale, in ppm. A2's comparator is D1. The χ² column for the scale experiments retains the original formal errors to show what happened to the mean. The tabulated χ² is the photometric contribution at the fitted parameters; external eclipse penalties are recorded separately through the fitted coordinates. Likelihood and χ² comparisons in the text use matching representations.

| Experiment | Data | Density median [68%] | 95% interval | Data χ² | Phase amplitude |
|---|---|---:|---:|---:|---:|
| A0 / B0 / C0 / D0, restricted | F | 250.8 [248.7, 252.9] | 246.7–254.9 | 267.0 | 133 |
| A1, free epoch | F | 250.9 [248.8, 253.0] | 246.7–254.9 | 265.6 | 131 |
| A2, free epoch and period | U | 248.8 [246.8, 250.7] | 244.9–252.8 | 121931.9 | 132 |
| B1, free quadratic limb | F | 231.8 [229.6, 234.0] | 227.5–236.2 | 69.3 | 47 |
| B2, free Sing three-coefficient limb | F | 233.2 [230.8, 235.7] | 228.7–238.1 | 69.0 | 48 |
| C1, eclipse-constrained eccentricity | F | 273.4 [243.3, 308.9] | 219.1–346.1 | 264.8 | 131 |
| D1, fixed detrending | U | 248.9 [246.9, 250.8] | 244.9–252.8 | 121932.9 | 134 |
| D2, profile each polynomial | P | 248.9 [247.0, 250.9] | 245.2–252.8 | 121794.6 | 134 |
| E1, restricted shape and unknown noise scale | F | 250.8 [246.1, 255.7] | 241.9–260.7 | 267.0 | 133 |
| B1 with unknown noise scale | F | 231.9 [229.3, 234.4] | 226.8–236.9 | 69.3 | 47 |
| Free quadratic limb + eclipse | F | 235.7 [210.7, 267.4] | 188.2–302.5 | 68.0 | 43 |
| Same, free epoch | F | 233.5 [208.8, 265.2] | 187.9–301.3 | 68.0 | 43 |
| Free quadratic limb + eclipse | P | 236.4 [210.0, 269.3] | 186.5–304.1 | 121582.7 | 42 |
| Working reference, free epoch + event-depth variance | M | **236.7 [210.6, 267.5]** | **189.5–297.9** | integrated¹ | 43 |

¹ The reference uses the full covariance normalization as well as a Mahalanobis quadratic of 121357.7 at the posterior mode. Its raw population-mean residual RMS is 471.0 ppm. Inserting a fitted covariance into χ²/57 would have no meaningful interpretation. The [machine-readable table](../results/koi97_model_diagnostics/ablations.csv) includes observation counts, best parameters, width, RMS, feature amplitude, ESS, split R̂ and elapsed times. The individual JSON files contain all posterior quantiles and correlation matrices. [Interval comparison](../results/koi97_model_diagnostics/density_intervals.png)

### Timing, limb darkening and eccentricity

**Timing.** A1 gives +2.35 [0.39, 4.40] s at the fixed period. A2 gives +1.56 [−4.01, 7.09] s at the catalog reference epoch and ΔP = +0.0049 [−0.0571, 0.0681] s/orbit. Its χ² falls only 0.97 relative to D1. Neither adjustment changes the density appreciably. A3's individual template shifts show no compelling drift. Once eccentricity is free, epoch and e cos ω are strongly correlated (r ≈ +0.98 in the reference). Conditioning on the catalog epoch narrows e cos ω considerably. Allowing one global offset costs little and avoids overstating information on that eclipse component.

**Limb darkening.** The fixed coefficients are (0.3589, 0.2891). The best free quadratic coefficients are (0.3856, 0.1704). This change reduces χ² by 197.7 on exactly the same folded data, brings the original egress bin to −22.7 ppm, and improves prediction in every left-out quarter. The sums of the six held-out 60-bin squared standardized errors are 667.8 for A0, 474.1 for B1 and 475.1 for B2. These are paired predictive scores; the fold fits overlap. Q5 and Q8 retain large held-out scores even with free limb darkening. In the circular B1 posterior, physical density correlates with b at −0.98 and with q₁ and q₂ at +0.53 and −0.44. The shift in density from 250.8 to 231.8 is much larger than the change in its conditional width. [Held-out scores](../results/koi97_model_diagnostics/heldout_quarters.csv)

Switching integration laws while preserving the *same intensity profile* gives a maximum difference of 0.096 ppm: the quadratic law embeds exactly at (c₂,c₃,c₄) = (u₁+2u₂, 0, −u₂). This is a numerical control, on the boundary of the Sing curl condition. B2 instead samples the physical three-dimensional family. Its extra flexibility buys only 0.30 in same-data χ² over B1 and no held-out gain. Halving its batman radial step changes the best-fit folded flux by at most 0.25 ppm. The data support fitting the limb profile; they supply little predictive reason for a third free coefficient here. [Kipping three-parameter law](https://doi.org/10.1093/mnras/stv2379)

**Eccentricity.** C1 leaves the fixed-limb egress deficit essentially intact while increasing the 68% density half-width from 2.1 to 32.8 kg/m³. With free limbs the corresponding folded half-widths are 2.2 and 28.3 kg/m³. In the working reference the physical density correlation with the standardized e sin ω coordinate is −0.991, while its correlation with b is +0.019. The transit duration tightly constrains a combination of density and orbital speed. Interpreting that combination as physical density under e = 0 explains most of the narrow original interval.

### Binning, polynomial trends and noise

**D0–D2.** Unbinning shifts the restricted median down 2.0 kg/m³, roughly one restricted standard error. Refitting the event baselines then moves it by only 0.08 kg/m³. The structured residual stays near 134 ppm throughout. With free limbs and eccentricity the folded and profiled medians differ by 0.7 kg/m³. D0 compresses 39,030 inner-window points, whereas D1 also includes continuum points from the outer window. At the fitted shapes those outer points carry no transit signal under fixed detrending. They do constrain the baselines in D2.

The retained OOT orders are 58 constant, 37 linear and three quadratic, totaling 141 coefficients. For every trial transit m, D2 solves for β minimizing Σ[(FLUX − m Xβ)/FLUX_ERR]² over **all** clean points in each raw median-normalized window. The columns of X are powers of DT/T_OOT. Independent least-squares and normal-equation residuals agree within 4.2 × 10⁻¹² formal σ; synthetic tests distinguish this objective from OOT-only fitting. Interpolation of the integrated model on a six-second grid introduces at most 0.08 ppm at the combined optimum. A separate integral with independent Gaussian coefficient priors (SD 0.05 around [1,0,…]) changed relative weights across 800 sampled states by less than 0.05% from largest to smallest. The effect of integrating coefficient uncertainty is small for these windows and this prior. Polynomial order and retained-event selection remain conditioned upon. The window boundaries, masking and SC-only selection differ from the published procedure. [Numerical checks](../results/koi97_model_diagnostics/sensitivity.json) · [Sandford & Kipping, §§2.3–2.4](https://arxiv.org/abs/1710.07293)

**Noise.** A global noise multiplier with prior p(s) ∝ 1/s integrates to a likelihood proportional to (Σz²)⁻ᴺ⁄² for N folded bins. Its median is 2.19 [1.99, 2.39] with fixed limbs and 1.13 [1.04, 1.25] with free limbs. The former leaves the mean-shape deficit intact. A 500-draw whole-event bootstrap of the circular free-limb fit gives density 231.8 [229.3, 234.2], close to the free-limb noise-scale sensitivity. The bootstrap preserves each event's residuals at the observed phases and adjusts bin precision with event multiplicities. It is a repeated-sampling uncertainty check.

**Variation in depth.** After profiling the free-limb eccentric model, the dispersion of the per-event depth projections is 1.82 formal units. The 95% replicated range under white noise is 0.87–1.14. A fixed depth offset for each quarter did not generalize across alternating events within that quarter: summed held-out scores worsened from 861.4 to 897.9. We instead tested a single population variance in the depth direction. In raw median-normalized flux its model is

$$
y_{ij}=m_{ij}X_{ij}\beta_j + a_j(m_{ij}-1)+\epsilon_{ij},\quad
a_j\sim N(0,s_d^2),\qquad \epsilon_{ij}\sim N(0,\sigma_{ij}^2).
$$

The zero-mean term represents correlated residuals with a transit-depth shape. Possible sources include normalization, dilution and stellar variability; the data analyzed here do not identify which is responsible. The reference jointly integrates the Gaussian event coefficients and aⱼ, with the determinant term retained, and samples log s_d uniformly on [−8,−2] (natural log). The inferred s_d is **0.732% [0.661%, 0.806%] of transit depth**, about 55 ppm at a 7,458 ppm transit depth. In a separate leave-one-quarter-out check, we fitted the shared circular free-limb shape and variance on five quarters and predicted the individual depth projections in the sixth. The summed gain in log predictive density against zero excess variance is **+58.1**, positive in five quarters; Q7 favors zero excess variance by 5.1. [Quarter offsets](../results/koi97_model_diagnostics/quarter_depth_test.csv) · [Event-variance holdouts](../results/koi97_model_diagnostics/depth_variance_holdout.csv)

## Statistical specification and chain checks

* The inherited uniform bounds are log₁₀(ρ/kg m⁻³) ∈ [2.1,3.4], b ∈ [0.15,0.85], and Rp/R★ ∈ [0.055,0.12]. We use Kepler's third law with negligible planet mass, the total impact parameter at conjunction, and five equally weighted mid-exposure substeps per SC cadence. The priors condition on transiting geometry. All reference parameters are target-specific. P and T₀ take the values in the residual report unless freed. A1 and A2 use exploratory uniform offsets of ±300 s in epoch and ±2 s/orbit in period. These comfortably cover the catalog formal errors (3.91 s and 0.023 s/orbit). Those estimates reuse Kepler photometry and were not multiplied into the likelihood.
* B1 samples independent uniform quadratic q₁,q₂ on the unit square with u₁ = 2√q₁ q₂ and u₂ = √q₁(1−2q₂). B2 uses Kipping's uniform alpha cube, equation 76, conditioned on an admissible limb profile (positive intensity, monotonicity and limb curl). The angular coordinate is periodic. The first independence proposal in alpha space mixed poorly (maximum R̂ 1.47); its output was replaced. Sampling the same uniform-volume cone in c coordinates, testing membership by the inverse transform, restored mixing. The forward/inverse relation and constant absolute Jacobian are tested. [Kipping's transformation and validity criteria](https://github.com/davidkipping/LDC3)
* For C1 and the combined models, the retained eclipse components are h = e cos ω = −0.00353 (+0.02024/−0.02003), k = e sin ω = −0.00336 (+0.03877/−0.04284). Each is the measured center plus a standard-normal variate times its signed-side error magnitude. This gives equal probability on each side. We assume independent components because measurement covariance is unavailable. The prior is defined in dh dk (its density in de dω includes a factor e). Sampling in the generating normal coordinates supplies the side-scale Jacobian automatically. We impose e < 1, detached geometry and generous numerical bounds of ±12 normal deviations. The orbital model uses batman at the physical density. Using logρ_app = logρ + 3 log₁₀[(1+k)/√(1−e²)] as a sampling coordinate has unit Jacobian in log density at fixed h,k. No circular-duration approximation enters the light curve. Neither published chains nor stellar reference densities enter any prior. [Shabram et al., Table 1](https://doi.org/10.3847/0004-637X/820/2/93)
* We optimized the shape first, then ran four independent Metropolis chains per model. A discarded importance pilot builds a two-component Student-t proposal. Its exact mixture density enters the Metropolis ratio; the production kernel is fixed. The first sixth of each chain is discarded. The working reference retains 4 × 1,292 draws. Acceptance is 47.0–52.1%, maximum rank-normalized split/folded R̂ is 1.0033, minimum autocorrelation-based ESS is 1,178 and density ESS is 1,466. Individual chain density medians span 235.7–238.2 kg/m³. The optimizer took 1.85 s and sampling plus the event-dispersion check took 95 s on this machine. Timings exclude file access and development. Parameter quantiles, correlation matrices and chain medians for every comparison are available alongside the draws. [Reference diagnostics](../results/koi97_model_diagnostics/event_noise.json)

## What the reference can support

The reference predicts the folded shape and its largest residual: the observed maximum is 2.64 formal bin errors and the central 95% predictive range is 1.88–3.48. The standardized event-depth dispersion is 1.00, inside the replicated interval 0.86–1.14. However, the observed OOT lag-one correlation is +0.0168, outside the replicated range −0.0050 to +0.0079. OOT scatter of 0.987 formal units is also below the replicated interval 0.996–1.005. Replicates condition on the delivered observing design and masks; they do not replay upstream clipping. There is evidence for the mean transit and event-depth model, with unresolved temporal covariance and selection effects. Agreement of the chains establishes computational stability under these assumptions. [Predictive statistics](../results/koi97_model_diagnostics/event_noise_predictive.json)

Sandford & Kipping reported approximately **263 [234, 316] kg/m³**. Their ten-parameter model, cadence mix, limb and eclipse priors, data windows and masks differ. The independent asteroseismic estimate is **245 ± 15 kg/m³**; the Gaia-based stellar estimate is **249.8 (+25.4/−23.9) kg/m³**. Both lie inside our 68% interval. Model choices above follow residual and held-out tests. The DR25 transit fit is not an independent reference. [Original paper](https://arxiv.org/abs/1710.07293) · [External density provenance](data_provenance.md)

**Smallest defensible next NPE experiment.** Use one target, the free quadratic limb law, the two measured eclipse components, fixed period and a global epoch offset. Simulate raw event windows with their supplied polynomial orders, the inferred class of event-depth fluctuations and formal SC errors. Marginalize nuisance quantities in both estimators. Because event-depth variance is invisible to a single folded mean, include individual-event depth projections or an event-by-phase representation and match the MCMC likelihood to exactly the information given to the network. First demonstrate recovery and coverage for independent simulations, including the ρ–e sin ω and epoch–e cos ω degeneracies. Then test transfer to held-out, time-contiguous Kepler noise and the upstream masks. A new physical density precision claim should wait for those tests. No NPE was retrained in this iteration.

## Reproduce

From the existing repository root, install requirements.lock in the project environment. The commands below use the archived folded design, the collaborator FITS and the local quarterly metadata. They only write new analysis results under results/koi97_model_diagnostics. Set MPLCONFIGDIR to a writable temporary directory if required.

```sh
python -B scripts/koi97_events.py
python -B scripts/koi97_ablate.py A0 A1 B1 E1 B1_scale C1 combined --steps 2400
python -B scripts/koi97_ablate.py B2 combined_timed --steps 3600 --cross-validate
python -B scripts/koi97_ablate.py D1 A2 D2 combined_profile --steps 1350
python -B scripts/koi97_sensitivity.py
python -B scripts/koi97_predictive.py
python -B scripts/koi97_event_noise.py
python -B scripts/koi97_summary.py
python -B -m unittest discover -s tests -v
```

All 15 tests passed. Six new tests check baseline parity, nonlinear limb coordinates and volume, eclipse and physical-density transforms, the multiplicative profile objective, agreement of the analytically marginalized noise likelihood with a dense Gaussian covariance, and epoch-dependent timing at actual timestamps. [Test results](../results/koi97_model_diagnostics/tests.txt)

