# Full-covariance mixture network versus spline flow on KOI-97.01

The MDN is competitive on this nine-parameter problem. It gives the better average held-out joint log score at both representations and trains faster. The joint comparisons show meaningful failures for both estimators on individual test cases. Neither run establishes a reliable architecture winner across transit geometries.

| Rep | Estimator | Training cases | Real ρ, kg/m³ [68%] | ρ half-width / median | Real s_d, % [68%] | Test physical NLL ± SE | Synthetic SW median / max | ρ coverage at 68% | Train / 1,024-draw seconds |
|---|---|---|---|---|---|---|---|---|---|
| R0 | MDN | 8,160 | 236.9 [212.6, 266.2] | 11.3% | 0.91 [0.76, 1.06] | -24.22 ± 0.18 | 1.07 / 14.10 | 70.1% | 1.6 / 0.012 |
| R0 | NSF | 8,160 | 245.0 [219.3, 272.6] | 10.9% | 0.89 [0.76, 1.05] | -23.82 ± 0.22 | 0.77 / 8.73 | 69.5% | 6.3 / 0.072 |
| R1 | MDN | 8,160 | 237.4 [213.5, 265.8] | 11.0% | 0.74 [0.67, 0.81] | -23.97 ± 0.20 | 1.13 / 15.59 | 70.9% | 2.1 / 0.012 |
| R1 | NSF | 8,160 | 232.9 [211.2, 263.5] | 11.2% | 0.75 [0.66, 0.84] | -23.80 ± 0.23 | 0.60 / 15.10 | 69.5% | 7.2 / 0.072 |

SW includes the qualified matched synthetic cases, including the legacy discrepancy case. These constitute a purposive stress suite. NLL is in nats per nine-dimensional observation under the stated physical-coordinate measure. More negative values indicate higher probability density at held-out truths. The paired difference MDN minus NSF is **-0.40 ± 0.11** on R0 and **-0.17 ± 0.11** on R1 (one SE). The R1 difference is modest relative to the sampling error. A different observation operator also changes the conditional target and its entropy, so a cross-representation NLL difference cannot establish information loss by itself. [Integrated table](../results/koi97_archbench/benchmark.csv) · [Paired score differences](../results/koi97_archbench/paired_scores.json)

## Controlled comparison

All four models share each simulated truth, realization of all 98 nuisance draws, measurement noise, preliminary circular fit, residual channels, physical support and splits. Each receives 224 inputs and the same learned linear residual encoder. The preprocessing uses the estimated transit shape and fit covariance to define local coordinates, with a scatter-based CDF for log dispersion mixed with 2% uniform mass. The exact summary MCMC integrates the full covariance independently of these approximate network features.

Both networks use the same invertible transformations for density, b, radius ratio, limb darkening, eclipse coordinates, effective epoch and s_d. Conditional density and epoch bounds depend on the sampled orbit. We intersect the physical-density and apparent-density support and map each standardized eclipse coordinate through 12 atanh(z/12). The inverse obeys the original finite eclipse bounds. The physical likelihood score includes the determinant through kg/m³, measured h and k, seconds and fractional s_d. Full Cholesky factors give each MDN component its own nine-dimensional covariance. The NSF retains three Zuko spline transforms with six bins. The previous R0 checkpoint remains available for historical reproduction; this comparison refits both heads with the shared coordinates and feature set. No global coverage correction is applied. [Neural implementations](../scripts/koi97_bench_neural.py)

Each architecture gets two candidate configurations, the same AdamW settings, seed 17291, batch size 128, 65-epoch cap and nine-epoch validation patience. For MDN the candidates have 2 or 4 mixture components and hidden widths 48 or 64. For NSF the established width 48 competes with width 64. The conditional log score on the same 256 validation observations selects the checkpoint. Frozen winning configurations were also trained on smaller training prefixes. This tests simulation budget at a fixed architecture; training-seed variability remains unmeasured.

| Rep | Head | Selected configuration | Parameters | Val NLL, 1,504 | Val NLL, 3,552 | Val NLL, 8,160 | Two-fit seconds |
|---|---|---|---|---|---|---|---|
| R0 | MDN | 4 components, width 64 | 23356 | -23.68 | -23.86 | -24.06 | 3.6 |
| R0 | NSF | 3 transforms, width 48 | 40059 | -22.89 | -23.23 | -23.57 | 11.4 |
| R1 | MDN | 4 components, width 64 | 23356 | -22.76 | -23.36 | -23.76 | 4.4 |
| R1 | NSF | 3 transforms, width 64 | 55851 | -22.73 | -23.18 | -23.54 | 13.4 |

![Physical posterior ridges on the real star and stress cases](../results/koi97_archbench/figures/joint_ridges.png)

For the real R1 observation, density–k correlation is −0.993 in MCMC and both networks. Epoch–h correlation is +0.979 in MCMC, +0.978 in MDN and +0.974 in NSF. In the second high-e case, the NSF still recovers a density–k correlation of −0.993, yet assigns one k quartile 11.9 percentage points more or less probability than its reference 25%. The orientation of both ridges is partly imposed by transit physics. The reference-quartile mass errors, transverse shifts and nine-dimensional distances quantify how accurately the estimators weight different portions of these ridges. See the [matched posterior checks](koi97_posterior_validation.md) and [full distance table](../results/koi97_archbench/joint_distances.csv).

## Compute and amortization

Timing uses the same macOS arm64 host with single-threaded Torch. A repeated sequential latency test includes a fresh transit-fit embedding, feature construction, support checks and 1,024 physical-coordinate-ready internal samples. The measured replay cost for paired training summaries was **86 s**, reusing the archived transit fits. The parent simulation and two-stage fit shards originally took **529 s**. A fresh 64-case timing for the present paired simulator plus shared fit took **1.29 s**. Held-out calibration and predictive evaluation took 35–73 s per model on the 512 Gaussian tests. Production jobs sometimes ran concurrently, so their summed elapsed times are resource-accounting figures.

Across new reference pilots, failed attempts, refinements and final runs, the sum of elapsed MCMC job times was **1.74 h**. The real R1 production comparison took 90.8 s including proposal preparation, after its earlier initialization. Its minimum physical ESS was 1485. Using the 64-case timing for training and validation generation, plus MDN feature preparation, both tuning fits and the test-calibration cost, gives an illustrative upfront cost of 210 s. Dividing by the measured real-reference cost less latency gives **about 2.3 same-design calls** to recover that compute. The calculation assumes identical designs and machine load, compares different effective sample counts and excludes methodological development, collection, fresh reference validation and transfer to a new star. The hard-case errors prevent treating this estimate as a demonstrated scientific speedup. [Warm latency and simulator timing](../results/koi97_archbench/latency.json) · [Learning curves](../results/koi97_archbench/learning_curves.csv)

## Reproduction and files

Use the existing Python environment from the repository root. All new artifacts are under results/koi97_archbench. Original observations, checkpoints and published chains are inputs. The command below runs the stages in order. The stage names data, neural, reference and analysis may also be run separately.

~~~sh
sh scripts/run_koi97_benchmark.sh all
~~~

The NPZ simulation shards contain internal truth v, paired y indexed R0 then R1, the common fitted center, Cholesky factor L, context and one scatter CDF per representation. The common fold is deterministic from the observed timestamps and errors. PT files contain architecture state dictionaries with feature normalization. The selected JSON names the variant to load using Neural(Projection("R1"), "MDN") or the corresponding NSF. Its sample method accepts (observation, embedding, count, seed). The log_prob method takes internal-coordinate rows and returns log density with respect to physical coordinates. The archive stores simulation and posterior values in the internal order specified by configuration.json. Convert them with physical_samples(design.row, v) for scientific interpretation.

Chain NPZ arrays have axes chain × step × nine. The archived full real chain additionally stores derived density. Neural case files contain v and posterior predictive diagnostics. Independent-test files store 512 neural samples per case, plus per-case scores and strata. All intervals in these notes use physical density before taking quantiles. Re-running regenerates outputs in the new experiment directory. [Stage commands](../scripts/run_koi97_benchmark.sh) · [Configuration and FITS digest](../results/koi97_archbench/configuration.json) · [Checkpoint, draws and figures directory](../results/koi97_archbench/) · [Test results](../results/koi97_archbench/tests.txt)
