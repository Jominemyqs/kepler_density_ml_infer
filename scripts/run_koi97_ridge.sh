#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/keplermpl"
py="${KEPLER_PYTHON:-../.venv/bin/python}"
run() { "$py" -B "scripts/$1.py" "${@:2}"; }
run koi97_ridge_development
run koi97_ridge freeze
run koi97_ridge prepare cases 0 6
run koi97_ridge prepare validation 0 192
run koi97_ridge prepare blind 0 192
for ds in train1 train2; do
    run koi97_ridge prepare "$ds" 0 1024
    run koi97_ridge prepare "$ds" 1024 2048
    run koi97_ridge train "$ds"
    run koi97_ridge_evaluate infer "$ds"
done
for target_case in grazing1 grazing2 near1 near2 lower1 normal1; do
    run koi97_ridge_reference "$target_case"
    run koi97_ridge_reference "$target_case" --local-recovery
    run koi97_ridge_reference "$target_case" --final-transport
done
run koi97_ridge_evaluate evaluate
run koi97_ridge_report
"$py" -B -m unittest discover -s tests -v 2>&1 | tee results/koi97_ridge/tests.txt
