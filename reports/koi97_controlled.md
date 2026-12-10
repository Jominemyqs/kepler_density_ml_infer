# KOI-97.01 controlled experiment

**The neural estimator reproduced the restricted MCMC posterior. The restricted likelihood leaves large structured residuals on Kepler-7 b.** The density agreement with asteroseismology is encouraging, but the narrow conditional interval cannot be adopted as a total measurement error.

## C1 model and observation

Use the collaborator's 98 retained SC events. In the padded transit window, 39,030 unflagged points enter 60 equal-width bins in DT from −0.140765 to +0.140765 days. Use inverse formal variance, carry each bin error and represent its phase distribution by eight weighted centroids. The median formal bin error is 18.47 ppm. The fixed reference ephemeris is P = 4.885488596 days, t₀ = 134.2768785 BKJD. Fix e = 0, ω = 90°, and quadratic Kepler-band coefficients (0.3589, 0.2891) from the cached NEA KOI table. Assume negligible companion mass, no dilution or TTVs. The C1 likelihood conditions on the real mask and one-time normalization and assumes independent Gaussian bin errors.

Independently uniform parameters are log₁₀(ρ in kg/m³) ∈ [2.1,3.4], b ∈ [0.15,0.85], and r = Rp/Rstar ∈ [0.055,0.12]. This deliberately reuses the previous pilot's non-grazing giant-planet box. Both estimators use exactly the same forward means, bins, priors and likelihood. The segment simulator separately operates on actual DT for every input row, using (a/Rstar)³ = Gρ(86400P)²/(3π), cos i = b(1+e sinω)/[(a/Rstar)(1−e²)], periastron clearance, and uniform midpoint quadrature over a cadence-wide boxcar. 5 SC nodes and 25 LC nodes differed from 101 nodes by at most 0.11 and 0.45 ppm, respectively, at a test truth on the actual KOI-97.01 and 929.01 timestamps. For the same truth the combined C1 bin and integration approximation was at most 0.035 bin standard errors against the actual-time high-resolution fold. These checks cover the tested geometry.

## Restricted posterior comparison

Train a fresh 32-hidden-unit conditional autoregressive truncated-normal estimator. Its embedding fits a three-parameter transit and incorporates standardized residuals; its transformed coordinates use duration, limb intensity and local Jacobian whitening. The measured cost includes this fit for each new observation. Use normalized conditional NLL, splits of 1,600/240/160 simulated curves (seeds 731/732/733), training seed 730, and the lowest validation loss over 50 epochs. The held-out simulations have 1,000 NPE draws each. emcee uses 24 walkers, 2,800 steps in each comparison, 400 burn-in and storage thinning by four. Estimated τ spans approximately 34–38 steps; this checks local mixing under the restricted prior.

| Data | Injected ρ | Matched MCMC ρ [16th, 84th] | NPE ρ [16th, 84th] |
|---|---:|---:|---:|
| Held-out 0 | 146.5 | 146.28 [145.53, 147.06] | 146.33 [145.56, 147.12] |
| Held-out 1 | 852.6 | 843.71 [832.79, 854.73] | 844.53 [833.29, 855.25] |
| Real shared data | — | 250.83 [248.69, 252.90] | 250.92 [248.70, 253.19] |

Density is kg/m³ throughout. On the real data, MCMC gives b = 0.5148 [0.5108,0.5190] and r = 0.081413 [0.081358,0.081468]. NPE gives 0.5147 [0.5102,0.5190] and 0.081409 [0.081351,0.081467]. Pairwise correlations for (logρ,b), (logρ,r), (b,r) are (−0.996, −0.932, +0.945) for MCMC and (−0.996, −0.942, +0.954) for NPE. All numerical posterior triples, chains, samples, timings, simulation splits and checkpoint are under results/shared97.

The NPE physical fractional half-width (ρ84−ρ16)/(2ρ50) is **0.89%**, conditional on the C1 assumptions. The independent Huber estimate is **245 ± 15 kg/m³**, and the Berger estimate is 249.8 (+25.4/−23.9) kg/m³. The rounded published transit quantiles give **263 [234,316] kg/m³**. Its 10 parameters, eccentricity constraints, cadence combination and likelihood-level baseline profiling change the target distribution.

| Nominal interval | Density coverage | b coverage | Radius-ratio coverage |
|---|---:|---:|---:|
| 50% | 44.4% | 48.1% | 52.5% |
| 68% | 70.0% | 71.9% | 70.6% |
| 90% | 88.1% | 89.4% | 91.9% |
| 95% | 93.1% | 93.8% | 95.0% |

The mean marginal SBC rank fractions are 0.512, 0.489 and 0.499. With 160 independent test observations, sampling error at 68% is about 3.7 percentage points. Two matched-chain checks and marginal coverage give limited evidence about joint tails or conditional calibration. [Loss and SBC ranks](../results/shared97/learning_calibration.png) · [Synthetic comparison 0](../results/shared97/synthetic_0.png) · [Synthetic comparison 1](../results/shared97/synthetic_1.png) · [Real joint draws and predictive bands](../results/shared97/real.png)

The observed best fit gives χ² = 267.0 for 57 nominal degrees of freedom and a maximum absolute bin residual of 7.15 formal σ. Restoring all 72 upward-flagged points, with bin weights and mean functions recomputed, gives 261.5 and changes the density optimum by only 0.07 kg/m³. Upward clipping alone is insufficient to explain the shape error. Out-of-transit scatter close to the formal error does not guarantee a correct transit shape or diagonal bin covariance. [Observed residuals](../results/shared97/observed_residuals.png)

Simulation took 0.23 s; extracting training/validation embeddings took 18.33 s and neural training 0.59 s. One new observation plus 1,000 NPE draws averaged 0.0099 s. Real-data MCMC took 8.80 s. A simple CPU-time break-even is about three same-configuration observations using these budgets. This excludes development, validation and I/O, compares different draw counts, and does not establish a cross-star speedup.

## Segment simulator and transfer checks

The separate segment-level experiment starts with the actual retained-window observation times. For each window, draw an entire fitted trend uniformly with replacement from that target's retained windows, interpolate to the destination DT, hold endpoint values beyond donor support, and normalize at zero phase. Multiply by the physical transit and add noise on the normalized SAP scale **before** replaying process_segment. This empirical nuisance distribution conditions on the observed target, including its selection. It omits uncertainty in the estimated donor curves and in the missing windows. The white option uses each original FLUX_ERR. The empirical option resamples centered, standardized clean OOT residuals in contiguous blocks of up to 16 samples, breaking at gaps and flagged points, then scales by the destination FLUX_ERR. It captures limited within-window correlations and cannot reconstruct long-timescale stellar variability. Raw injected flux, true model, baseline, epoch, DT, time, in-transit mask, flags, trend, errors and detrended flux are available for an example; rejected segments carry the supplied rejection reason.

At fixed independent truth (2.48,0.45,0.082), 12 repetitions each produced folded RMS errors of about 18.5 ppm (white, flat), 18.5 ppm (white, sampled trends) and 19.1 ppm (empirical, sampled trends). This checks one nuisance distribution; it does not integrate all plausible baseline uncertainties. With 80 further prior draws paired across noise prescriptions, the **frozen** C1 estimator's 68% density/b/r coverage was 70.0/67.5/66.3% for Gaussian reprocessing and 62.5/60.0/61.3% for empirical reprocessing. Median inferred/true density ratios were 1.0003 and 0.9987. All 98 windows survived these draws. The empirical estimates use one donor bank and have about five percentage points of binomial sampling error before bank uncertainty. This is transfer testing, not a matched MCMC validation of a correlated-noise model.

## Reproduce

From the repository root, in the existing environment specified by requirements.lock:

```sh
python -B scripts/shared_audit.py
python -B scripts/shared_segments.py
python -B scripts/check_shared.py
python -B scripts/shared_residuals.py
python -B scripts/shared_transfer.py
python -B -m unittest discover -s tests -v
```

The runs write under results/shared97. inventory.csv and eccentricity.csv are the full-sample diagnostics. simulations.npz contains one frozen train/validation/test split for future model comparisons. folded.npz is the observing design used with checkpoint.pt. Four physical configurations (controlled, sampled orbital/limb parameters, flat or sampled baselines, and empirical residuals) can be exercised separately with the actual-time simulator. Nine tests passed, including both original-target regressions and new identity, mask, geometry and nonlinear-law checks.

## Next experiment

1. Diagnose the real residual pattern by epoch or quarter, then vary the fixed limb law and ephemeris one at a time on the same SC observations. Compare against an unbinned, per-event profiled likelihood using the stored pre-detrend FLUX and errors. Use MCMC as a reference for each changed likelihood; retain the original eclipse-component constraints.
2. Once the physical model passes predictive checks, train the expanded NPE and validate it with new injections and matched chains. Assess noise sensitivity with donor windows withheld by time, plus validation on another star. KOI-7430.01 needs its own noise and host-identification study.
3. For an architecture benchmark, use the saved splits and an identical physical parameter transform. Both MLP–MDN and CNN–spline-flow adapters should expose conditional log-probability and seeded posterior sampling; report held-out NLL, coverage, joint structure, predictive discrepancies and total amortization cost. These alternatives were deferred for this A/B/C1 iteration.
