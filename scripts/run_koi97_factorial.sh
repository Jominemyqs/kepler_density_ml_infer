#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/keplermpl"
py="${KEPLER_PYTHON:-../.venv/bin/python}"
run() { "$py" -B "scripts/$1.py" "${@:2}"; }
run koi97_factorial freeze
run koi97_factorial geometry
run koi97_factorial_designcheck
run koi97_factorial_branches
run koi97_factorial shard blind 0 384
for case_id in grazing1 grazing2 near1 near2 lower1 normal1; do
    run koi97_factorial_importance "$case_id"
done
for rep in 1 2; do
    run koi97_factorial shard "extra$rep" 0 2038
    run koi97_factorial shard "extra$rep" 2038 4076
    run koi97_factorial shard "extra$rep" 4076 6112
    run koi97_factorial train "$rep"
    for arch in MDN NSF; do run koi97_factorial_evaluate calibrate "$arch" "$rep"; done
done
for arch in MDN NSF; do run koi97_factorial_evaluate flags "$arch"; done
run koi97_factorial_support
run koi97_factorial_neighborhood
for case_id in NI00 NB00 GI00 GB00 NI01 NB01 GI01 GB01 NI06 NB06 GI06 GB06 NI07 NB07 GI07 GB07; do
    run koi97_factorial_reference "$case_id"
    run koi97_factorial_evaluate compare "$case_id"
done
run koi97_factorial_summary
run koi97_factorial_report
"$py" -B -m unittest discover -s tests -v 2>&1 | tee results/koi97_factorial/tests.log
