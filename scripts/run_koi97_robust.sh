#!/bin/sh
# From the project root. Previous releases and checkpoints are read-only inputs.
set -eu
PYTHON=${PYTHON:-../.venv/bin/python}
ARCHIVE=${1:-"$HOME/Downloads/drive-download-20261204T215443Z-1-001.zip"}
export PYTHONPATH=scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/keplermpl}
run() { module=$1; shift; "$PYTHON" -B "scripts/$module.py" "$@"; }
root=results/koi97_robust
mkdir -p "$root"
run koi97_release67 "$ARCHIVE"
run koi97_window
run koi97_continuum_check
for split in development train validation blind cases independent; do
    run koi97_robust prepare "$split"
done
for m in single best branches; do
    run koi97_robust train "$m"
    run koi97_robust_evaluate infer "$m"
done
run koi97_robust train best --replicate
run koi97_robust_evaluate infer best --replicate
for name in normal near grazing lower upper shallow interior; do
    case "$name" in grazing|near|lower) n=3600;; *) n=1800;; esac
    if [ ! -f "$root/${name}_delayed$n.json" ]; then run koi97_robust chain "$name" --steps "$n"; fi
done
for start in 0 24 48; do run koi97_window --range "$start" "$((start+24))"; done
for start in 0 12; do run koi97_window --range "$start" "$((start+12))" --stress; done
run koi97_window_quadrature
run koi97_window_neural
for i in 0 1; do
    for m in legacy safe; do
        if [ ! -f "$root/window${i}_${m}_delayed1800.json" ]; then run koi97_window_chain "$i" "$m"; fi
    done
done
if [ ! -f "$root/p0low_delayed2000.json" ]; then run koi97_robust_lower; fi
for name in normal near grazing lower upper shallow interior window0_legacy window0_safe window1_legacy window1_safe p0low; do
    for steps in 4800 9600; do
        if [ ! -f "$root/${name}_transport$steps.json" ]; then run koi97_robust_refine "$name" --steps "$steps"; fi
    done
done
run koi97_window_neural --compare
run koi97_robust_lower --metrics
$PYTHON -B -c 'from koi97_robust_dispersion import closure; closure()'
run koi97_robust_dispersion -1 0 --update
run koi97_robust_dispersion 0 48 --update
run koi97_robust_dispersion 48 192
run koi97_robust_evaluate metrics
run koi97_robust_report
"$PYTHON" -B -m unittest discover -s tests -v > "$root/tests.txt" 2>&1

