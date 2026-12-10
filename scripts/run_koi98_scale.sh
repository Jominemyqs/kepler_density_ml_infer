#!/usr/bin/env bash
# Run from the project root with the completed fixed-scale analyses available.
set -euo pipefail
py=${KEPLER_PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/kepler98mpl}
out=results/koi98_noise_scale
mkdir -p "$out"
test -f results/koi98_correlated_noise/run_manifest.json
"$py" -B -m unittest discover -s tests > "$out/tests.log" 2>&1
for k in 1 2; do
    "$py" -B scripts/koi98_scale_oot.py "$k"
    "$py" -B scripts/koi98_scale_global.py "$k"
    "$py" -B scripts/koi98_scale_sim.py "$k"
    "$py" -B scripts/koi98_scale_sim.py "$k" --fine
done
for tag in 98_all 98_nodil 98_omit1 98_omit2 98_omit3; do
    "$py" -B scripts/koi98_scale.py "$tag" 0
    for k in 1 2; do
        "$py" -B scripts/koi98_scale.py "$tag" "$k"
        "$py" -B scripts/koi98_scale.py "$tag" "$k" --shift
    done
done
for k in 1 2; do
    "$py" -B scripts/koi98_scale.py 98_all "$k" --image
    "$py" -B scripts/koi98_scale.py 98_all "$k" --image --shift
done
"$py" -B scripts/koi98_scale_check.py
"$py" -B scripts/koi98_scale_check.py --image
for block in 1 2 3; do
    for k in 0 1 2; do
        "$py" -B scripts/koi98_scale_predict.py "$block" "$k"
    done
done
"$py" -B scripts/koi98_scale_results.py

