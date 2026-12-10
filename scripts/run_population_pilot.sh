#!/bin/sh
# From the kepler_density_ml_infer project root. Override PYTHON or KEPLER_CURATED_ZIP as needed.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=scripts
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kepler_population_mpl"
PY="${PYTHON:-../.venv/bin/python}"
"$PY" -B scripts/population_data.py
"$PY" -B scripts/population_manifest.py
"$PY" -B scripts/population_batch.py
"$PY" -B scripts/population_batch.py --refine
"$PY" -B scripts/population_score.py
"$PY" -B scripts/population_times.py
"$PY" -B scripts/population_geometry.py
"$PY" -B -m unittest discover -s tests -p test_population_pilot.py -v
if [ "${RUN_ARCHIVED_HYBRID:-0}" = 1 ]; then
    "$PY" -B scripts/population_hybrid.py
fi
