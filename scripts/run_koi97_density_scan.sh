#!/bin/sh
# Run from the project directory. Completed references and inputs are cached.
set -eu
PYTHON=${PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/keplermpl}
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run() { mod=$1; shift; "$PYTHON" -B "scripts/$mod.py" "$@"; }
run koi97_density_scan prepare
run koi97_density_scan batch
run koi97_density_scan batch lower1a upper1a lower1b upper1b lower3a upper3a --family old --steps 2400
run koi97_density_metrics repair
run koi97_density_real_tails
for family in tilt-30 tilt-60 tilt-90 tilt-120 tilt30; do
    for steps in 2000 4000 8000; do
        run koi97_density_scan batch real --family "$family" --steps "$steps"
        if "$PYTHON" -B -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "results/koi97_density_scan/real_${family}_${steps}.json"; then break; fi
    done
done
run koi97_density_bridge
run koi97_density_metrics evaluate
run koi97_density_report
"$PYTHON" -B -m unittest discover -s tests -v >results/koi97_density_scan/tests.txt 2>&1
