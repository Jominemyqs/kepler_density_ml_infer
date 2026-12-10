#!/bin/sh
# Run from the kepler_density_ml_infer repository root; archived pilot must be present.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=scripts
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kepler_final_mpl"
PY="${PYTHON:-../.venv/bin/python}"
DEST=results/population_final
mkdir -p "$DEST/config" "$DEST/chains" "$DEST/observations"
shasum -a 256 -c "$DEST/frozen_hashes.txt"
"$PY" -B scripts/population_manifest.py
# Build the existing unbinned C sufficient-statistics helper if absent.
if [ ! -f results/koi98_full_window/window_stats.so ]; then
    cc -O3 -shared -fPIC scripts/koi98_window_stats.c -o results/koi98_full_window/window_stats.so
fi
"$PY" -B scripts/stageb_windows.py
for k in 5780885 10264660; do
    for rep in fold full; do
        "$PY" -B scripts/stageb_compression.py "$k" "$rep"
        "$PY" -B scripts/stageb_empirical.py "$k" "$rep"
    done
    for i in 0 1 2 3; do "$PY" -B scripts/stageb_ensemble.py "$k" "$i"; done
    "$PY" -B scripts/stageb_ensemble.py "$k" finish
done
for k in 11086270 12252424; do
    "$PY" -B scripts/stageb_multi.py "$k"
    "$PY" -B scripts/stageb_multi.py "$k" --replicate
    for i in 0 1; do "$PY" -B scripts/stageb_duration.py "$k" "$i"; done
done
"$PY" -B scripts/stageb_assess.py A
"$PY" -B scripts/stageb_delayed.py
"$PY" -B scripts/stageb_extra_score.py
"$PY" -B scripts/stageb_depth.py
"$PY" -B scripts/stageb_conditional.py
"$PY" -B scripts/stageb_pushforward.py
"$PY" -B scripts/stageb_assess.py B
"$PY" -B scripts/stageb_geometry_check.py
"$PY" -B scripts/stageb_duration_score.py
"$PY" -B scripts/stageb_blind.py prepare
"$PY" -B scripts/stageb_block_audit.py
"$PY" -B scripts/stageb_batch.py
"$PY" -B scripts/stageb_blind_score.py
"$PY" -B scripts/stageb_context.py
"$PY" -B scripts/stageb_depth_check.py
"$PY" -B scripts/stageb_plots.py
"$PY" -B scripts/stageb_joint_plot.py
"$PY" -B scripts/stageb_verify.py
"$PY" -B -m unittest discover -s tests -v
