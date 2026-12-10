# Final Stage B validation products

All intervals refer to physical density in kg/m³. The fitted posterior uses the middle chronological block. The external stellar catalogs are read after inference.

| Files | Unit of a row or record | Interpretation |
|---|---|---|
| `selection.csv`, `blind_hosts.csv`, `blind_provenance.csv` | Host KIC | Full selection denominator, scientific release decision for seven new hosts, and post-fit external-reference eligibility |
| `blind_blocks.csv`, `blind_design.csv` | KOI and block, or KOI | Retained event counts, common host cut times in BKJD, fit/test route, calibrated OOT RMS and cadence-lag correlation |
| `blind_models.csv` | KIC and model | Chain, numerical, OOT and predictive gates; diagnostic quantiles include failed fits. Use the release-qualified columns in `blind_hosts.csv` for scientific densities |
| `blind_sensitivity.csv`, `blind_external.csv` | Paired scenarios, or externally eligible converged scenario | Density shifts and width ratios, and Gaussian measurement-convolved external log density (natural logs on kg/m³) and CRPS (kg/m³). Inspect release flags before interpretation |
| `compression.csv`, `empirical_compression.csv` | Anchor and representation/sampler | Paired fits under event random effects and empirical covariance, respectively. `ensemble` and `delayed` denote alternative samplers for the same folded targets. Quantile suffix 025 or 975 denotes the 2.5th or 97.5th percentile |
| `compression_correlations.csv`, `depth_conditional.csv`, `depth_profiles.csv` | Parameter pair, or fixed draw and depth setting | Pearson correlations; log likelihood of relative event-depth scatter s_d at matched physical parameters. s_d is dimensionless. `ln_sd` is its natural logarithm |
| `covariance_bridge.csv`, `conditional_holdout.csv`, `raw_to_fold_check.csv` | Anchor and test condition | Same-draw predictive comparisons, OOT-conditioned inner-window checks and simulated pushforward verification |
| `multi*.csv`, `duration_validation.csv` | Planet, parameter, geometry partition, or independent host repeat | Original-coordinate diagnostics, shared-exposure checks and second-planet duration-coordinate results |
| `observations/`, `config/` | KOI windows or host | Single-star unbinned records include zero-based FITS HDU row indices, dense event indices, source epochs, polynomial orders, measured errors and fold bins |
| `chains/*.npz`, `chains/*.json` | Named fit | `x` is sampler-specific; `physical` is [chain, draw, parameter]. Physical order is density, q1, q2, primary flux fraction, then per-planet b, radius ratio, h, k and epoch offset (seconds); the full event-effects family appends relative depth SD. Intermediate ensemble archives store coupled walkers, not independent chains |
| `frozen_hashes.txt`, `blind_protocol.md`, `blind_jobs.json`, `verification.json`, `tests.log` | Run and environment | Immutable selection/gate versions, exit status, denominator checks, package versions and repository test result |

The log predictive density is a posterior average of the *joint* probability of the held-out block, computed with log-sum-exp. Values can be compared across fits only for the same observations, representation, conditioning and units. Score MCSE estimates variation across four posterior groups; it excludes temporal and host-sampling uncertainty. Predictive tails are posterior averages of conditional upper-tail probabilities. They do not measure density-interval coverage.

From the repository root, use `sh scripts/run_population_final.sh`. The Python environment, archived pilot inputs, original release ZIP and existing C window helper are required. The script verifies frozen sources and the pilot likelihood manifest. New inference outputs are under this directory. See the [decision report](../../reports/population_stage_c_decision.md) for the scientific interpretation.

