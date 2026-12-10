#!/bin/sh
# Execute from the kepler_density_ml_infer repository root.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=scripts
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kepler_prospective_mpl"
PY="${PYTHON:-../.venv/bin/python}"
DEST=results/prospective_uq
mkdir -p "$DEST/config" "$DEST/observations" "$DEST/chains"
shasum -a 256 -c "$DEST/freeze.sha256"
"$PY" -B scripts/population_manifest.py
"$PY" -B scripts/prospective_develop.py
"$PY" -B scripts/prospective_simcheck.py
"$PY" -B scripts/prospective_fit.py prepare
"$PY" -B scripts/prospective_fit.py batch
"$PY" -B scripts/prospective_refit.py
"$PY" -B scripts/prospective_score.py
shasum -a 256 -c "$DEST/supplement.sha256"
"$PY" -B scripts/prospective_event_pit.py
"$PY" -B scripts/prospective_sensitivity_refit.py
"$PY" -B scripts/prospective_sensitivity_table.py
"$PY" -B scripts/prospective_orbit.py
"$PY" -B scripts/prospective_orbit_table.py
"$PY" -B scripts/prospective_summary.py
"$PY" -B -m unittest discover -s tests -v > "$DEST/tests.log" 2>&1

