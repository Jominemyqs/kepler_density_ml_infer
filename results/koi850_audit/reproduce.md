# Reproducing the KOI-850 audit

Run from kepler_density_ml_infer with the project virtual environment. The archived single-host inputs, source proposal and likelihood library are already present in this repository. The hashes in freeze.sha256 identify the fit arrays. No population job or neural checkpoint is required.

```sh
export PYTHONPATH=scripts OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/k850mpl
py=../.venv/bin/python
shasum -a 256 -c results/koi850_audit/freeze.sha256
shasum -a 256 -c results/koi850_audit/occultation_freeze.sha256
shasum -a 256 -c results/koi850_audit/rv_freeze.sha256
for scenario in circular weak blend95 limb; do "$py" -B scripts/koi850_fit.py "$scenario"; done
"$py" -B scripts/koi850_occultation.py
"$py" -B scripts/koi850_rv.py
"$py" -B scripts/koi850_assess.py
"$py" -B scripts/koi850_field_stress.py
"$py" -B scripts/koi850_field_plot.py
"$py" -B -m unittest discover -s tests
```

These steps use cached observations and catalogues. The sampling wrapper resumes an existing completed scenario. To reproduce from scratch in a clean checkout, provision the existing hierarchical-events project inputs and window_stats.so and use a fresh output directory or backed-up checkout. The source scenario is read from results/hierarchical_events and the historical source chain remains the common control. The dispersed proposal subsample uses 128 draws per original chain. Seed numbers, trajectory lengths, convergence histories and adaptation are saved with each chain.

Optional public data refresh, in this order:

```sh
"$py" -B scripts/koi850_evidence.py
"$py" -B scripts/koi850_aperture.py
"$py" -B scripts/koi850_spectra.py
"$py" -B scripts/koi850_visits.py
"$py" -B scripts/koi850_field.py
"$py" -B scripts/koi850_scene.py
"$py" -B scripts/koi850_gaia_products.py
```

The evidence bundle includes VizieR/NEA/Gaia query URLs, row-level identifiers, dates, release numbers and checksums. The SDSS SQL endpoint failed TLS verification during discovery; the complete DR17 visit table used in the likelihood was obtained from the official published catalogue distributed by CDS. V1 GKTH target rows are included with the source archive URLs and original full-table checksums in results/stellar_validation/gaia_provenance.json. A target-specific default-column query can omit errors; the final stellar uncertainty comes from all columns of the explicit published table 3. Q13–17 secondary-phase SAP data are cached independently of the full-window primary dataset. Per-quarter mask projection of the UKIRT catalogue verifies the original LC file hashes. No collaborative input files are rewritten.

## Output fields

- physical.csv covers six orbital/photometric scenarios crossed with M0, M1, M2. rho025 through rho975 are weighted equal-tailed physical densities in kg/m³. Physical parameter columns give equivalent quantiles. rhat and ess describe the four-chain proposal; weight_ess, chain masses and fine-grid checks describe the *specific* reweighted model. rho_mcse_4group is the between-chain standard error of the median on the dispersed subset. whole, inner and conditional are natural-log predictive scores of the identical held-out block, with corresponding four-group Monte Carlo errors. raw/fold/depth are conditional predictive upper tails; noise_ok is the early OOT decision.
- external.csv reports each Gaia release separately. percentile is in percent. log_density is the natural log predictive density per kg/m³; smaller CRPS is better. Group errors measure numerical uncertainty only. The same latent physical draws and hyperparameter weights underpin each comparison.
- bridge_*.npz has native draws x, physical coordinates [density, q1, q2, host fraction, b, radius ratio, h, k, epoch offset (s), relative event depth SD], and fit / fine fit / whole / inner / conditional log density arrays. weights_*.npz contains normalized joint weights across physical draws and discrete noise/baseline settings. Sum over the second axis for physical marginals. For rv the extra reference channel is an importance denominator only; the first 30 channels remain photometric. rv_result.json includes the RV-only model and plate/SNR/amplitude-prior sensitivity. rv_visits.csv contains all 25 rows including excluded visits.
- field_proxy.csv and field_proxy_posterior.npz cover the later UKIRT stress test, using a dedicated four-chain proposal. Its weights have six M1 hyperparameter columns. The binary centroid rule and J-to-Kp colour assumption are exploratory. secondary.csv reports signed depth in ppm and event-cluster uncertainty. Neither test supplied a measured Kepler-band companion flux.
