#!/bin/sh
# Run from kepler_density_ml_infer using the existing project environment.
set -eu
PYTHON=${PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/keplermpl}
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for setting in P0 P1 P2 P3tight P3weak; do
    "$PYTHON" -B scripts/koi97_prior_audit.py "$setting" prepare
done
"$PYTHON" -B scripts/koi97_prior_evaluate.py calibrate
"$PYTHON" -B scripts/koi97_prior_chains.py
root=results/koi97_prior_audit
for n in 4800 9600; do
    if [ ! -f "$root/P1/lower_transport$n.json" ]; then
        "$PYTHON" -B scripts/koi97_prior_transport.py P1 lower --steps "$n"
    fi
done
if [ ! -f "$root/P2/grazing_transport4800.json" ]; then
    "$PYTHON" -B scripts/koi97_prior_transport.py P2 grazing --steps 4800
fi
for n in 2400 4800; do
    if [ ! -f "$root/P2/grazing_profile$n.json" ]; then
        "$PYTHON" -B scripts/koi97_prior_grazing.py --steps "$n"
    fi
done
if [ ! -f "$root/P1/lower_profile4000.json" ]; then
    "$PYTHON" -B scripts/koi97_prior_grazing.py --setting P1 --steps 4000
fi
if [ ! -f "$root/P1/lower_transport12000.json" ]; then
    "$PYTHON" -B scripts/koi97_prior_transport.py P1 lower --steps 12000
fi
"$PYTHON" -B scripts/koi97_prior_evaluate.py joint
"$PYTHON" -B scripts/koi97_prior_report.py
"$PYTHON" -B -m unittest discover -s tests -v > results/koi97_prior_audit/tests.txt 2>&1
