# KOI-929.01 sensitivity experiments

Run from the repository root with the pinned environment. Run `python scripts/followup.py` followed by `python scripts/stress_calibration.py`. The original strict extraction and frozen NPE checkpoint are inputs. Outputs are in `results/followup`.

## Event selection

For the same 198 predicted centers, identical duration and coverage rules give 185 usable events on finite positive-error SAP, 176 after excluding all flagged cadences, 159 with only the companion mask, 152 with both masks, and 152 after clipping. Quality and companion effects interact. The paper gives a count of 183 with no epoch-by-epoch accept list. An agreement of counts under some threshold would not identify the authors' events. The diagnostic file records the rejected conditions for each epoch and each ablation. Thirteen centers fail even before masks. Of the final 46 rejections, 20 fail solely on distance to adjacent baseline. Removing every quality bit cut or ignoring Kepler-730 c merely to increase the count would change the experiment.

The sensitivity extraction still excludes companion cadences. Only when that mask itself removes a valid point immediately outside transit on one side do we allow that side's nearest remaining baseline point to lie within six cadences of the transit mask edge instead of two. All other checks remain in force. This recovers nine events, for 161 events and 6,998 measurements. This experimental rule should be checked against per-event baseline extrapolation on injections.

## Likelihood comparisons

| Treatment | Strict 152, best-fit density (kg/m³) | Relaxed adjacency 161 |
|---|---:|---:|
| 60 folded bins, fixed baseline |449.4|448.4|
| Individual cadences in same ±0.18-day window, fixed baseline |461.0|459.1|
| Full segments, fixed baseline |461.0|459.1|
| Full segments, per-event polynomial profile |468.6|466.4|

Fixed-baseline residuals use SAP and uncertainties divided by the out-of-transit trend. Profiling works in raw SAP units. At each physical parameter evaluation the code multiplies each event's polynomial design by its exposure-integrated transit model and solves weighted least squares for its coefficients. Degree comes from the original out-of-transit BIC choice. The strict fit profiles 231 coefficients. Profile likelihood optimizes these nuisance parameters without integrating over them. The entries are likelihood optima. The reported local log-density errors in likelihood.csv use the residual Jacobian. Raw χ² across folded and unbinned representations has different dimension and cannot rank their quality. Adding nine events changes the profiled estimate by 0.5%; the baseline treatment changes it by 1.6% on the strict sample. Individual measurements in the folded window already account for almost the entire folded-to-unbinned shift.

## Physical sensitivity

The 5D and 7D emcee checks both use the original 152-event folded data. The first adds h = e cos ω and k = e sin ω with independent Gaussians centered on the measured eclipse components and symmetrized widths 0.03379 and 0.046575. Priors are densities in (h,k); an implied eccentricity prior follows from this choice. The inclination relation includes (1+k)/(1−e²), and periastron must clear the stellar surface. The 7D fit also draws uniform quadratic-law q1 and q2 on (0,1). The period, epoch, and photometric preprocessing remain fixed. The paper's three-coefficient nonlinear limb law and floating ephemeris are future extensions. Published chains do not enter training or fitting.

| Folded posterior | Density median [16th, 84th], kg/m³ | Diagnostic |
|---|---:|---|
| Existing 3D, circular and fixed limb |455 [424, 489]|Matched pilot MCMC|
| 5D, free eclipse components |461 [393, 537]|Longest estimated autocorrelation time 67 steps|
| 7D, also free quadratic limb |527 [432, 642]|Longest estimated autocorrelation time 204 steps|

The short exploratory ensembles used 32 walkers and 2,500 steps with 600 discarded. The 7D retained length is only about nine estimated autocorrelation times per walker. Its median's proximity to the published 521 kg/m³ is insufficient evidence of recovery. Before expanding to eight parameters, run dispersed independent ensembles and compare mixing and prior sensitivity. The 5D/7D samples are physical MCMC sensitivity references; the existing NPE remains three-dimensional.

## Calibration under misspecification

The frozen 3D network receives 100 paired injections per scenario. For the empirical-noise case we select 180 off-transit windows halfway between primary transits, mask the companion and flagged cadences, divide each window by an outer-wing linear baseline, and bootstrap 152 windows per synthetic observation. Each block contributes weighted residuals at its original relative phases before folding. Adding these empirical binned perturbations to simulated transits preserves some short-timescale correlations. This is a folded-noise stress test; full multiplicative raw-flux injection with event reselection and trend fitting remains outstanding. Reusing one star and one bank limits independence. The half/double-SNR experiments scale those perturbations while the network keeps the original formal error model.

| Scenario | 68% density coverage | b coverage | Radius ratio coverage | Median inferred/true density |
|---|---:|---:|---:|---:|
| Matched Gaussian |69%|69%|74%|1.00|
| Empirical Kepler |60%|63%|64%|1.00|
| Half S/N |43%|46%|48%|0.99|
| Double S/N |91%|90%|86%|1.00|
| Shifted limb law |6%|0%|4%|0.62|
| Grazing |0%|0%|0%|2.66|

The limb-shift scenario uses quadratic coefficients (0.65, 0.15) with matched white noise. Grazing injections set b = 1 − 0.5 Rp/Rstar, deliberately outside the training support (b ≤ 0.85). This last row tests extrapolation; zero b coverage is guaranteed by support. At 100 injections a nominal 68% rate has about 4.7 percentage points of binomial standard error, before uncertainty in the empirical noise distribution. Continue with raw-SAP injection, noise-conditioned inference and train/test splits by quarter and star before interpreting coverage on other targets.
