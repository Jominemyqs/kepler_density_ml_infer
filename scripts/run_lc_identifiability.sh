#!/bin/sh
# From kepler_density_ml_infer with its archived population inputs and compiled window_stats library.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=scripts
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lc_identifiability_mpl"
PY="${PYTHON:-../.venv/bin/python}"
D=results/lc_identifiability
mkdir -p "$D/chains" "$D/observations" "$D/config"
shasum -a 256 -c "$D/freeze.sha256"
"$PY" -B scripts/population_manifest.py
"$PY" -B scripts/lc_design.py dev
"$PY" -B scripts/lc_recovery.py
"$PY" -B scripts/lc_rebin.py
"$PY" -B scripts/lc_development_baselines.py
"$PY" -B scripts/lc_noise_stress.py
"$PY" -B scripts/lc_design.py fresh
"$PY" -B scripts/lc_exposure_figure.py
"$PY" -B scripts/lc_validate.py prepare
"$PY" -B scripts/lc_validate.py batch
"$PY" -B scripts/lc_validate.py score
"$PY" -B scripts/lc_summary.py
"$PY" -B scripts/lc_posterior_diagnostics.py
"$PY" -B scripts/lc_mixing.py
"$PY" -B scripts/lc_verify.py
"$PY" -B -m unittest discover -s tests -v > "$D/tests.log" 2>&1

