#!/usr/bin/env bash
# From the project root. Read-only dependency: completed KOI-98 full-window run.
set -euo pipefail
py=${KEPLER_PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/kepler98mpl}
out=results/koi98_correlated_noise
mkdir -p "$out"
test -f results/koi98_full_window/run_98_omit3.json
cc -O3 -shared -fPIC scripts/koi98_gp.c -o "$out/gp_stats.so"
cc -O3 -shared -fPIC scripts/koi98_gp_generate.c -o "$out/gp_draw.so"
cc -O3 -shared -fPIC scripts/koi98_gp_whiten.c -o "$out/gp_whiten.so"
"$py" -B -m unittest discover -s tests > "$out/tests.log" 2>&1
"$py" -B scripts/koi98_gp_acf.py
"$py" -B scripts/koi98_gp_oot.py
"$py" -B scripts/koi98_gp_white.py
for tag in 98_all 98_omit1 98_omit2 98_omit3 98_nodil; do
    for kernel in 1 2; do
        "$py" -B scripts/koi98_gp_fit.py "$tag" "$kernel"
        "$py" -B scripts/koi98_gp_refine.py "$tag" "$kernel"
    done
done
for kernel in 1 2; do
    "$py" -B scripts/koi98_gp_fit.py 98_all "$kernel" --imaging
done
"$py" -B scripts/koi98_gp_refine.py 98_all 1 --imaging --pilot-only
for kernel in 1 2; do
    "$py" -B scripts/koi98_gp_image.py "$kernel" --pilot-only
done
for kernel in 1 2; do
    "$py" -B scripts/koi98_gp_ridge.py "$kernel"
    for block in 1 2 3; do
        "$py" -B scripts/koi98_gp_prediction.py "$block" "$kernel"
    done
done
"$py" -B scripts/koi98_gp_sim.py
"$py" -B scripts/koi98_gp_full_synthetic.py
for kernel in 1 2; do
    "$py" -B scripts/koi98_gp_recovery.py "$kernel" 0
    "$py" -B scripts/koi98_gp_recovery.py "$kernel" "$kernel"
done
for tag in 98_all 98_nodil 98_omit3; do "$py" -B scripts/koi98_gp_bridge.py "$tag"; done
"$py" -B scripts/koi98_gp_lags.py
"$py" -B scripts/koi98_gp_results.py
"$py" -B scripts/koi98_gp_report.py

