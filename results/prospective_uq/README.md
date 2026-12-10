# Prospective UQ result files

The unit of selection is the KIC host. `host` gives the integer part of the selected .01 KOI. All intervals use equal-tailed quantiles in physical kg/m³. Time is in days unless named otherwise. Scores use natural logs and normalized relative flux.

| File | Contents |
|---|---|
| protocol.md, freeze.sha256, supplement.md, supplement.sha256 | Primary protocol, immutable implementation fingerprint and secondary interval check frozen before new-host scoring |
| selection.csv, design.csv, config/ | All 58 candidate statuses, the four selected hosts, actual chronological counts and fitted settings |
| observations/ | Per-host phase design and original-release row indices, epochs, unbinned pre-detrend normalized flux, uncertainties, event order, and fit/test windows |
| chains/ | Sampler metadata/diagnostics and four separate chains per fit. Init is proposal development, repeat is the permitted fit-only rescue. Use the chain name in host_models.csv, including the repeat suffix. Supplementary fit-only sensitivity chains use direct in the filename. |
| host_models.csv, hosts.csv | Computational status, integration overlap, posterior quantiles, predictive checks, source vs circular sensitivity, primary release status and source-specific input limits. An available interval can still fail predictive checks. |
| development.csv, simulation_check.csv | Anchor-host observed checks and Gaussian predictive interval tests at the anchor designs |
| event_scores.csv, paired_chronology.csv | Log densities for individual supported events on the common inner exposures. Paired gains compare the same event with and without its OOT information, grouped into four chronologically ordered blocks. |
| event_interval_coverage.csv | Mixture predictive CDF and 68%/95% interval indicators for the held-out event's weighted mean inner flux; repeated events share stellar parameters. |
| fit_sensitivity.csv, direct_sensitivity.csv | Original fit-block likelihood ratios and estimates only where overlap qualifies; direct supplementary MCMC for every low-overlap contrast in the primary source-orbit models, with independent computation and quadrature gates |
| external.csv | External eligibility and reasons per scenario. All four new hosts were ineligible under the existing Gaia screen. |
| hebrard195_rv.csv, orbit195_design.csv, velocity_checks.json, orbit195.csv, orbit195_comparison.csv | KOI-195 literature velocity measurements, adopted timing/selection, RV integration cross-check, new orbital scenarios and comparison with the two historical fits |
| predictive_checks.png, orbit195.png | Host-level predictive tails and KOI-195 orbital-scenario posterior intervals |
| tests.log, jobs.csv, repeat_jobs.csv | Test suite and primary fit process completion records. Scientific gates are evaluated separately. |

The numeric `fine_shift` is the signed median displacement in units of the coarse-integration 68% half-width. `fine_ess` is the relative importance-weight ESS. `rhat` and `ess` are the maximum and minimum respectively across monitored parameters. `sd` is a fractional change in transit depth. In each predictive task `raw_tail`, `fold_tail`, and `depth_tail` use the same inner exposures; `whole_raw_tail` uses the entire unconditional window. The whole-block mixture log density and the sum of event-wise mixture log densities are separate quantities. The primary conditional gate does not include the unconditional test. `gaia_eligible` and `qualified` are separate flags.

Run `sh scripts/run_prospective_uq.sh` from the repository root. To run only the supplemental sensitivity sampling use `PYTHONPATH=scripts ../.venv/bin/python -B scripts/prospective_sensitivity_refit.py` with BLAS thread counts set to one. To repeat the full test suite use `PYTHONPATH=scripts ../.venv/bin/python -B -m unittest discover -s tests -v`. New-host selection, exposure arrays and test definitions are kept in the files above so that denominators and failed cases can be reconstructed.

