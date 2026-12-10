#!/bin/sh
# Run from kepler_density_ml_infer. Earlier archives are read-only inputs.
set -eu
PYTHON=${PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/keplermpl}
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run() { module=$1; shift; "$PYTHON" -B "scripts/$module.py" "$@"; }
for stage in MDN NSF dev freeze blind; do run koi97_workstream_a "$stage"; done
run koi97_workstream_calibration
for name in lower1 lower2 lower3 upper1 upper2 upper3 interior1 interior2 interior3; do
    for steps in 2400 6400 16000; do
        file="results/koi97_workstream_a/${name}_delayed${steps}.json"
        if [ ! -f "$file" ]; then run koi97_workstream_delayed "$name" --steps "$steps"; fi
        if "$PYTHON" -B -c 'import sys,json;sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$file"; then break; fi
    done
done
run koi97_workstream_evaluate metrics
run koi97_workstream_evaluate plots
run koi97_workstream_report
"$PYTHON" -B -m unittest discover -s tests -v >results/koi97_workstream_a/tests.txt 2>&1

