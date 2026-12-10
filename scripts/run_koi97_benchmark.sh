#!/bin/sh
# Run from the project root. Earlier experiment archives are read-only inputs.
set -eu
PYTHON=${PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/kepler-benchmark-mpl}
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run() { module=$1; shift; "$PYTHON" -B "scripts/$module.py" "$@"; }
stage=${1:-all}
if [ "$stage" = data ] || [ "$stage" = all ]; then
    run koi97_projection smoke --seed 1601 --n 12
    for split in pilot train1 train2 train3 train4 train5 train6 validation; do
        run koi97_projection "$split"
    done
    run koi97_projection independent --seed 1602 --n 512
    run koi97_projection empirical --seed 1602 --n 96
    run koi97_projection empirical_q6 --seed 1602 --n 96
    run koi97_projection test --n 3
fi
if [ "$stage" = neural ] || [ "$stage" = all ]; then
    for rep in R0 R1; do
        run koi97_bench_neural "$rep"
        run koi97_bench_neural "$rep" --learning
        run koi97_bench_evaluate "$rep"
        run koi97_bench_evaluate "$rep" --file empirical_q6
    done
    "$PYTHON" -B -c 'from koi97_expanded_selection import main; from koi97_projection import OUT; main(OUT/"independent.npz",OUT)'
fi
if [ "$stage" = reference ] || [ "$stage" = all ]; then
    for rep in R0 R1; do run koi97_bench_reference "$rep"; done
    run koi97_bench_reference full typical high_e1 legacy --steps 1400
    run koi97_bench_refine R0 typical legacy
    run koi97_bench_refine R1 typical real legacy
    run koi97_bench_refine full typical high_e1 legacy
    for rep in R0 R1; do
        run koi97_bench_refine "$rep" high_e1 high_e2 low_snr high_b density_edge --steps 1700
    done
    run koi97_bench_refine full typical high_e1 --steps 3100
    run koi97_bench_refine R1 typical --steps 3100
    for rep in R0 R1; do
        run koi97_bench_refine "$rep" low_snr high_b density_edge --steps 3600 --intensity
        run koi97_bench_mixed "$rep" low_snr high_b density_edge
        run koi97_bench_transport "$rep" low_snr high_b density_edge
        run koi97_bench_transport "$rep" high_b --steps 15000
    done
fi
if [ "$stage" = analysis ] || [ "$stage" = all ]; then
    run koi97_bench_cost
    run koi97_bench_observed
    run koi97_bench_compare
    run koi97_bench_boundaries
    run koi97_bench_results
    run koi97_bench_corners
    run koi97_bench_reports
    "$PYTHON" -B -m unittest discover -s tests -v > results/koi97_archbench/tests.txt 2>&1
fi

