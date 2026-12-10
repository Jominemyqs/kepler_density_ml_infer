#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kepler-stellar-mpl"
py="${KEPLER_PYTHON:-../.venv/bin/python}"
out=results/koi98_full_window
mkdir -p "$out"
cc -O3 -shared -fPIC scripts/koi98_window_stats.c -o "$out/window_stats.so"
"$py" -B scripts/koi98_window.py
"$py" -B scripts/koi98_window_mcmc.py 97_check 98_all 98_same82 98_nodil 98_zero
for k in 1 2 3; do "$py" -B scripts/koi98_window_mcmc.py "98_omit${k}" "98_omit${k}_zero"; done
if [[ ! -f "$out/98_all_7500.json" ]]; then
  "$py" -B -c "from koi98_window_mcmc import run; run('98_all',7500)"
fi
if [[ -f "$out/98_omit3_7500.npz" && ! -f "$out/98_omit3_4300.json" ]]; then
  "$py" -B -c "from koi98_window_mcmc import run; run('98_omit3',4300,['98_omit3_2400.npz','98_omit3_7500.npz','98_all_2400.npz'])"
fi
if [[ -f "$out/98_omit3_zero_2400.npz" && -f "$out/98_omit3_7500.npz" && ! -f "$out/98_omit3_zero_4300.json" ]]; then
  "$py" -B -c "from koi98_window_mcmc import run; run('98_omit3_zero',4300,['98_omit3_zero_2400.npz','98_omit3_7500.npz','98_zero_2400.npz'])"
fi
for tag in 98_omit3 98_omit3_zero; do "$py" -B scripts/koi98_window_hybrid.py "$tag"; done
"$py" -B -c "from koi98_window_mcmc import select_run; select_run('98_omit3_zero',['hybrid1500',20000,4300,7500,2400]); select_run('98_all',[7500,2400]); select_run('98_omit3',['hybrid1500',20000,4300,7500,2400])"
"$py" -B scripts/koi98_event_effects.py
"$py" -B scripts/koi98_window_validate.py
"$py" -B scripts/koi98_block_summary.py
"$py" -B scripts/koi98_baseline_check.py
"$py" -B -m unittest discover -s tests
