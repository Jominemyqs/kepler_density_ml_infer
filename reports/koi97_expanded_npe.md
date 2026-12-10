# Expanded neural posterior estimation for Kepler-7 b

**The event-aware neural estimator recovers the density scale and both dominant orbital degeneracies on KOI-97.01. Its real-data density is 238.5 [213.3, 272.2] kg/m³. MCMC on the identical event summaries gives 233.8 [207.4, 264.0] kg/m³.** The two 68% intervals have widths within 4.2%. The full-window Bayesian reference gives 236.7 [210.6, 267.5] kg/m³. Across prior-predictive simulations, the neural intervals have uneven coverage. Individual event depths add substantial information about the depth dispersion. The evidence for accurate *conditional* uncertainty across targets remains limited. [Matched comparisons](../results/koi97_expanded_npe/matched_comparisons.csv) · [All physical quantiles](../results/koi97_expanded_npe/posterior_intervals.csv)

## Observation and generative model

The experiment conditions on KIC 5780885's 98 retained SC events, timestamps, clean masks, errors and selected polynomial degrees. The input is the collaborator's pre-detrend, median-normalized SAP flux. We reused the previous batman orbit, five-point mid-exposure integration over 58.8488 s, and the six-second interpolating grid. The fixed period is 4.885488596 days and the reference epoch is 134.2768785 BKJD. Of 9,440 prior draws checked, one had a residual model deficit at the inherited ±0.17-day grid edge (11.3 ppm). Both simulator and MCMC share this truncation. Extending the grid would matter for a broader population of long-duration transits. [Input digest, units and software](../results/koi97_expanded_npe/configuration.json) · [Dataset provenance](dataset_integration.md) · [Previous physical diagnostics](koi97_model_diagnostics.md)

| Quantity | Prior or treatment |
|---|---|
| Physical log₁₀ density, impact parameter, radius ratio | Independent uniforms on [2.1, 3.4] in log₁₀(kg/m³), [0.15, 0.85], [0.055, 0.12] |
| Quadratic limb | Independent q₁,q₂ uniform on (0,1), u₁ = 2√q₁ q₂, u₂ = √q₁(1−2q₂) |
| h = e cos ω | −0.00353 (+0.02024/−0.02003) |
| k = e sin ω | −0.00336 (+0.03877/−0.04284) |
| Global epoch offset | Uniform from −300 to +300 seconds |
| Relative depth dispersion | Stage A fixes s_d = 0.007, a rounded scale informed by the preceding event study. Stage B samples ln s_d uniformly on [−8,−2]. |
| Event nuisances | Polynomial coefficients independently Gaussian around [1,0,…], SD 0.05 in powers of DT/T_OOT. One independent zero-mean Gaussian relative-depth coefficient per event has SD s_d. Measurement errors use delivered FLUX_ERR. |

Each eclipse component is generated from an independent standard normal variate with the quoted side-specific scale. This preserves equal probability on each side of the reported center in dh dk. The source covariance is unavailable. We retain the reference's finite numerical bounds, e < 1, and detached transiting geometry. The sampling coordinate logρ_app = logρ + 3 log₁₀[(1+k)/√(1−e²)] has unit Jacobian in log density for a given orbit. batman evaluates the eccentric transit using the recovered physical density. The paper's posterior and external stellar densities supplied no training labels. [Shabram et al., Table 1](https://doi.org/10.3847/0004-637X/820/2/93) · [Sandford & Kipping, §§2.3–2.4](https://arxiv.org/abs/1710.07293)

**Conditioning on actual continuum data makes the nuisance simulation tractable.** For event j the reference mean is m Xβⱼ + aⱼ(m−1), where m is the transit and X is the stored-order polynomial basis. The 66,797 clean points at |DT| > 0.20 d have m = 1 under the reference model. Their likelihood for βⱼ is Gaussian and independent of the target parameters. We update the original coefficient prior analytically on those points, draw a baseline from that conditional Gaussian, add the independent depth fluctuation and formal photometric noise, then divide by the fixed conditional mean baseline. This division is a known linear rescaling of each inner observation. The simulator evaluates 47,110 actual timestamps inside ±0.17 d. The continuum between 0.17 and 0.20 d is omitted by the summaries and retained by the full reference.

This construction reproduces the conditional Gaussian event likelihood for the selected measurements. It does not replay the collaborator's selection, clipping or one-time polynomial division. Reapplying those operations would define another observation model. A separate sensitivity check substitutes the delivered once-detrended flux. The unchanged FITS digest matches the previous audit. [Simulator and observation operator](../scripts/koi97_expanded.py) · [Original event likelihood](../scripts/koi97_event_noise.py)

## What each estimator receives

* **Folded** uses 81 inverse-variance weighted fluxes across ±0.17 d. The central bin is ±0.015 d. Formal bin errors, counts and event weights are fixed metadata for this observing design. They enter the feature calculations and likelihood. The effective covariance also depends on the orbit, baselines and depth dispersion.
* **Event-aware** uses that same fold plus 98 central-bin event fluxes, one per transit, with 32–45 points each. These measure relative depth in a common time window. The stacked central flux is exactly reconstructible from the event values. Reference MCMC drops the redundant coordinate, evaluates the 98 independent central Gaussian marginals and the **conditional** Gaussian wing-bin likelihood, including its determinant. This preserves the shared baseline/depth covariance across bins. The 178 independent summaries and the 179 displayed values contain identical information.
* The final NSF receives the whole corresponding summary. A small learned projection processes all fold residuals and, where applicable, all event residuals. It also receives the circular fit, local scale estimates, and approximate depth-variance likelihood features. The center and standardized residual channels together reconstruct the observed flux summaries on this fixed design. Comparing NPE with summary MCMC measures error of the entire neural estimator, including its encoder. Comparing summary MCMC with full-data MCMC measures information lost by the observing summary on this realization. [Observing design and real inputs](../results/koi97_expanded_npe/observing_design.npz)

## Training and calibration

We used one Zuko conditional neural spline flow with three transforms, six spline bins and two 48-unit hidden layers. A preliminary circular transit fit and its regularized Fisher covariance express the narrow shape posterior in local coordinates. Impact parameter squared, a duration-related combination, log radius, √q₁, q₂ and apparent mid-time reduce curvature in those coordinates. A first-order shift from conjunction to minimum projected separation helps represent the h–epoch dependence. This shift only changes network coordinates; the likelihood always uses the eccentric batman light curve. The event-aware s_d coordinate uses a one-dimensional approximate central-scatter CDF, mixed with 2% uniform mass to keep the transform invertible. Conditional negative log likelihood trains the flow on simulator truths. The target-coordinate Jacobian is independent of the network weights.

The first 480 paired simulations established the training path. In a 3,552-case intermediate run, rejection sampling could not produce a full validation batch near a prior boundary. We retained that checkpoint for reproducibility and implemented a smooth invertible transformation into the allowed geometric, limb and epoch ranges. All attempted physical draws for the final 256 test observations passed the support check. We also supply the original residual channels to the final encoder so that its conditioning data match those of the summary chains.

The released estimator uses **8,160 independent training parameter draws on the KOI-97.01 design**, each simulated once under fixed and once under variable dispersion using common random numbers. The two representations share the same simulated observations. **256 separate simulations** select the training epoch. A further **768 independent simulations** estimate one global Gaussian mean and covariance in flow-base space per network. The resulting affine calibration is frozen before the **256-case test**. Training uses seed 8120. The simulations use independent split seeds and one reproducible generator per observation. The affine step corrected some rank bias and widened some intervals excessively. For example, event-aware 68% density coverage was 71.5% before and 75.0% after that step. [Training code](../scripts/koi97_expanded_flow.py) · [Calibration implementation](../scripts/koi97_expanded_calibrate.py) · [Training curves, coverage and SBC ranks](../results/koi97_expanded_npe/figures/calibration.png)

## Real observation

All intervals below are central credible intervals. Density is in kg/m³; dispersion is a percentage of transit depth. The fixed-dispersion MCMC was run under exactly s_d = 0.007. The archived full-data chain appears as an evaluation reference in the variable-dispersion comparison. It also preconditions the proposals for the new full-data fixed-dispersion MCMC; it supplies no neural features or labels.

| Stage and observations | NPE density [68%] | Matched summary MCMC [68%] | Full-window MCMC [68%] |
|---|---:|---:|---:|
| A, folded | 239.6 [211.3, 271.2] | 233.3 [207.7, 264.9] | 237.2 [211.6, 269.0] |
| B, folded | 236.2 [211.0, 263.0] | 233.7 [211.5, 264.9] | 236.7 [210.6, 267.5] |
| B, event-aware | **238.5 [213.3, 272.2]** | **233.8 [207.4, 264.0]** | **236.7 [210.6, 267.5]** |

For B event-aware, NPE's 95% density interval is **[192.5, 310.8]**, compared with **[187.9, 300.3]** for summary MCMC and **[189.5, 297.9]** for full MCMC. The respective physical 68% fractional half-widths are 12.4%, 12.1% and 12.0%. The external seismic estimate of 245 ± 15 and Gaia-based estimate of 249.8 (+25.4/−23.9) kg/m³ overlap these intervals. Sandford & Kipping reported approximately 263 [234, 316] kg/m³ with a different cadence mix, ten-parameter fit and limb and nuisance treatment. Both the external measurements and the published transit fit enter only as scientific comparisons. [Stellar reference provenance](data_provenance.md)

**Individual depths change what we can infer about s_d.** The folded-only NPE gives 0.78% [0.09%, 5.32%], close to the breadth of the prior. Event-aware NPE gives **0.89% [0.72%, 1.05%]** and matched MCMC gives **0.93% [0.78%, 1.08%]**. The full data give **0.73% [0.66%, 0.81%]**. The central-bin depth summary loses information from the rest of each transit. Much of its discrepancy with the full-data estimate persists under exact summary MCMC. [Effect of retaining event depths](../results/koi97_expanded_npe/figures/event_information.png)

On the real event-aware observation, corr(ρ,k) is **−0.993** for both algorithms. Corr(Δt₀,h) is **+0.981** for NPE and **+0.980** for MCMC. Replicated maximum folded residuals exceed their observed counterparts in 37% of NPE trials and 34% of MCMC trials. The corresponding exceedance fractions for central-event scatter are 39% and 51%, from 140 replications per estimator. These checks cover the retained summaries. The full-data reference still fails its OOT lag-one check. [Joint posterior draws](../results/koi97_expanded_npe/figures/joint.png) · [Real-data predictive figure](../results/koi97_expanded_npe/figures/real_predictive.png)

## Synthetic recovery and remaining failures

We compared the first two test observations under both stages. Every reported chain targets an explicitly evaluated Gaussian likelihood. The reference runs used four independent Metropolis chains, a fixed production proposal, discarded initialization, rank-normalized split/folded R̂ and autocorrelation ESS. Cross-checks used a frozen early neural proposal with the exact Metropolis correction and the parameter-transform Jacobian. Some initial proposals mixed poorly. Mixtures fitted to discarded pilot draws supplied independent production chains in those cases. Across the ten reported same-summary comparisons, maximum R̂ is 1.010 and minimum ESS is 485. The separate full-window Stage A chain has maximum R̂ 1.0027 and minimum ESS 1,320. Previously observed or published posterior samples never entered simulation-based training. [Chain implementation](../scripts/koi97_expanded_reference.py) · [Proposal correction](../scripts/koi97_expanded_mh.py) · [Reference refinement](../scripts/koi97_expanded_refine.py)

For held-out event-aware case 0, NPE gives **170.7 [149.6, 187.8]** versus **160.1 [143.4, 180.6]** for MCMC. The largest median displacement is in k, **0.58 MCMC half-widths**. Both algorithms recover the orientation of the density–eccentricity ridge, but their probability along it differs. Across 48 fixed random projections of whitened sampling coordinates, the largest two-sample KS distance is 0.29. In case 1 the densities are **891.6 [786.3, 1015.1]** and **904.2 [801.5, 1028.2]**, and the maximum projected distance is 0.086. Its weaker epoch–h correlation is +0.766 for NPE versus +0.786 for MCMC. The apparent-density and apparent-time coordinates explicitly encode part of this geometry; agreement tests the resulting posterior rather than demonstrating that a network discovers the geometry unaided. Marginal medians and correlation coefficients alone would miss the first failure. [Per-case intervals](../results/koi97_expanded_npe/posterior_intervals.csv) · [Predictive checks on synthetic and real observations](../results/koi97_expanded_npe/predictive_checks.csv)

| Quantity | A folded coverage 68% / 95% | B folded | B event-aware |
|---|---:|---:|---:|
| Physical density | 73.8 / 94.1% | 73.4 / 93.8% | 75.0 / 93.4% |
| Epoch offset | 64.5 / 94.9% | 64.5 / 93.4% | 63.7 / 93.8% |
| Apparent log density | 68.8 / 91.8% | 63.3 / 93.4% | 64.8 / 92.6% |
| Depth dispersion | fixed | 69.9 / 94.9% | 72.3 / 96.5% |

On these same truths, the median 68% width for s_d is **0.0519** with the fold and **0.00334** with the event values, a factor of **15.5**. This gain is in informativeness. Average coverage does not improve uniformly. For example, the event-aware impact and h intervals cover 65.2% and 62.9% at nominal 68%. Binomial sampling error is about 2.9 percentage points at 68% for the full test. The SBC files include ranks for all parameters and the two derived combinations, with 640 draws per independent truth. [Calibration by parameter and subgroup](../results/koi97_expanded_npe/calibrated_test_coverage.csv) · [Individual ranks and intervals](../results/koi97_expanded_npe/calibrated_test_ranks.csv)

For event-aware density, 68% coverage is 70.0% at b > 0.7 (60 tests), 71.9% in the lowest quartile of central-depth SNR (64), and 67.9% near the physical-density prior edges (53). It drops to **26.6% (17/64)** in the upper quartile of *true* eccentricity (e ≥ 0.0483). Epoch coverage there is 53.1%. This is poor recovery for that population. It also selects extremes of a weakly observed latent variable. Even exact marginal Bayesian intervals can have uneven coverage under that selection. As a control, we treated apparent density, impact parameter and effective epoch as exactly measured and propagated the original eclipse components, truncating on the physical-density and epoch priors. In this idealized experiment the same 256 truths give **76.6%** density coverage overall and **23.4%** in the high-e stratum. This demonstrates how the weak eclipse constraint and selection on true e can produce this pattern even without neural estimation error. It does not establish accuracy of the conditional posterior in the actual noisy transit problem. [Idealized selection check](../results/koi97_expanded_npe/idealized_eclipse_check.csv)

We then ran a third event-aware matched case, the **first test observation meeting that upper-quartile rule** (index 2). Its true density is 234.6 kg/m³. NPE gives **282.3 [253.6, 319.5]** and exact-summary MCMC gives **276.7 [247.0, 313.0]**. Both miss the truth at 68% and cover it at 95%. The longer reference has density ESS 3,114 and density R̂ 1.002. This case confirms that an eccentric-tail miss can persist under MCMC. It cannot determine the neural share of the failures in all 64 cases. [Stratified reference diagnostics](../results/koi97_expanded_npe/refined_2_Bevent.json)

## Empirical-noise and design sensitivity

In 96 fresh paired simulations, we substituted standardized, centered OOT noise from **Q8 alone**, using contiguous 32-cadence blocks split at flags and gaps. The 2,772 overlapping donor blocks had no role in training. Nominal 68% event-aware density coverage was 63.5% with Gaussian noise and 66.7% with Q8 blocks. Epoch coverage fell from 77.1% to 70.8%, and b coverage from 65.6% to 61.5%. Dispersion coverage was 68.8% under both. Binomial error is around five percentage points and the donor bank is a single quarter. This is a limited transfer test on already-clipped noise.

Omitting all 13 Q8 events, recomputing the design and filling their missing learned event-residual channels at the zero-residual value gave 66.7% density coverage. The network had only seen the complete design in training. Substituting the delivered once-detrended real flux into the same frozen summary estimator shifted the density median by 0.19 kg/m³ and s_d by about 0.017 percentage points. That substitution changes the preprocessing without retraining its likelihood. Neither test reconstructs upstream rejected cadences, clipping or red noise on longer timescales. [Stress results](../results/koi97_expanded_npe/stress_coverage.csv) · [Preprocessing and donor details](../results/koi97_expanded_npe/stress.json)

## Cost and next experiment

Summed elapsed times across training simulation shards were **529 s** for paired A/B simulation plus both transit-fit embeddings. Validation and independent base calibration data added **58 s**. Final flow optimization took **7–8 s per model**. Some shards ran concurrently, so the sum differs from end-to-end wall time. Generating 1,024 real event-aware draws with a fresh fit takes about **0.08 s**, compared with **70 s** for the real matched four-chain reference. Allocating the entire paired simulation budget to this one estimator gives an illustrative break-even near **nine** identical-design inferences. That estimate excludes development, failed pilots, test runs and additional MCMC checks, compares different effective sample sizes and does not transfer to new stars without accounting for their training costs. [Timings](../results/koi97_expanded_npe/inference_timing.json)

**Recommendation.** Keep the event-aware NSF as the single-target benchmark. Next, test a depth projection spanning each entire transit against the same full-window reference, and run matched MCMC on a stratified set of eclipse-prior tails and low-SNR cases. These experiments can distinguish misplaced probability along the orbital ridge from information discarded at ingress and egress. Extend noise testing to multiple held-out quarters with independently estimated correlation structure. Proceed to a shared architecture and cross-KOI comparison after those checks establish acceptable conditional coverage. For the subsequent MLP–MDN versus NSF comparison, freeze the simulator, summaries, splits and physical-coordinate scoring, and report matched joint discrepancies and total costs at equal simulation budgets. Cross-target transfer remains untested.

## Reproduction and stored arrays

Use the project Python 3.12 environment with requirements.lock. The collaborator FITS, preprocessing module, pilot checkpoints and previous physical chains are read-only inputs. The new artifacts live under results/koi97_expanded_npe. The split NPZ files contain reference-coordinate truth v, summary y indexed by stage, and deterministic fit embeddings. The truth's last column stores the Stage B ln s_d; Stage A always overrides it with ln(0.007). The first eight columns follow configuration.json. Saved chain files append physical density to internal coordinates. The interval CSV uses physical h, k and density. Held-out neural files store 640 internal draws per observation. The three calibrated PT files contain the flow, feature normalization, representation identity and frozen base calibration. [Model checkpoints and simulations](../results/koi97_expanded_npe) · [Environment lock](../requirements.lock)

To load the released event-aware estimator with the scripts directory on the Python import path, use the following. The returned columns are physical density, b, radius ratio, q₁, q₂, h, k, epoch offset in seconds and s_d as a fractional depth.

~~~python
from koi97_expanded import Experiment, physical_samples
from koi97_expanded_flow import Posterior

experiment = Experiment()
inference = Posterior(experiment, "Bevent", "calibrated")
observation = experiment.real
internal, acceptance = inference.sample(experiment.embed(observation), 4096, 6740, observation)
physical_draws = physical_samples(experiment.row, internal)
~~~

The commands below regenerate the analysis from the original inputs.

```sh
python -B scripts/koi97_expanded.py pilot 441 480
python -B scripts/koi97_expanded.py validation 442 256
python -B scripts/koi97_expanded.py test 443 256
for i in 1 2 3 4 5 6; do
    n=1024
    if [ "$i" -ge 4 ]; then n=1536; fi
    python -B scripts/koi97_expanded.py "train$i" "$((444+i))" "$n"
done
python -B scripts/koi97_expanded.py calibration 451 768
python -B scripts/koi97_expanded.py configuration
python -B scripts/koi97_expanded_flow.py expanded pilot train1 train2 train3
python -B scripts/koi97_expanded_flow.py matched pilot train1 train2 train3 train4 train5 train6
python -B scripts/koi97_expanded_calibrate.py
python -B scripts/koi97_expanded_evaluate.py test --label calibrated --draws 640
python -B scripts/koi97_expanded_stress.py calibrated
python -B scripts/koi97_expanded_selection.py
python -B scripts/koi97_expanded_reference.py real Afull Afold Bfold Bevent
python -B scripts/koi97_expanded_reference.py 0 Afold Bfold Bevent
python -B scripts/koi97_expanded_reference.py 1 Afold Bevent
python -B scripts/koi97_expanded_reference.py 2 Bevent --steps 1600
for case in real 0 1; do
    python -B scripts/koi97_expanded_mh.py "$case" Bevent Bfold Afold --steps 1500
done
python -B scripts/koi97_expanded_mh.py 2 Bevent --steps 1600
python -B scripts/koi97_expanded_refine.py 0 Bevent
python -B scripts/koi97_expanded_refine.py 0 Bfold
python -B scripts/koi97_expanded_refine.py real Bfold
python -B scripts/koi97_expanded_refine.py 2 Bevent --steps 6000
python -B scripts/koi97_expanded_compare.py
python -B -m unittest discover -s tests -v
```

All 21 tests passed. The six new tests check the physical/eccentricity prior transform, SC exposure and observation projection, simulated depth variance and dense Gaussian likelihood parity, conditional versus full-window likelihood ratios, paired fixed-dispersion simulation, and the bounded parameter-coordinate round trip. [Executed tests](../results/koi97_expanded_npe/tests.txt)

