#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/keplermpl"
py="${KEPLER_PYTHON:-../.venv/bin/python}"
run() { "$py" -B "scripts/$1.py" "${@:2}"; }
run koi97_branch_proposal dev
run koi97_branch_roundtrip GI01
run koi97_branch_proposal freeze
run koi97_branch_proposal generate
run koi97_branch_seeds generate
for id in NI20 NB20 GI20 GB20 NI21 NB21 GI21 GB21; do
    run koi97_branch_proposal proposal "$id"
    run koi97_branch_roundtrip "$id"
    run koi97_branch_proposal reference "$id"
    run koi97_branch_proposal score "$id"
done
run koi97_branch_report
"$py" -B -m unittest discover -s tests -v 2>&1 | tee results/koi97_branch_proposal/tests.log
