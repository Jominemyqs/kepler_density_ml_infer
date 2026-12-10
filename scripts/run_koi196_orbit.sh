#!/usr/bin/env bash
# Run in the existing checkout containing the immutable curated release and prior studies.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${KEPLER_PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/kepler98mpl}
out=results/koi196_orbit
src=data/metadata/koi196_orbit
mkdir -p "$out"
if [[ ! -f results/koi98_full_window/window_stats.so ]]; then
    cc -O3 -shared -fPIC scripts/koi98_window_stats.c -o results/koi98_full_window/window_stats.so
fi
for pair in '1 2009166043257' '2 2009259160929'; do
    read -r quarter stamp <<< "$pair"
    if [[ ! -s "$src/q$quarter.fits" ]]; then
        curl --fail --location --retry 3 "https://archive.stsci.edu/missions/kepler/lightcurves/0094/009410930/kplr009410930-${stamp}_llc.fits" -o "$src/q$quarter.fits.tmp"
        mv "$src/q$quarter.fits.tmp" "$src/q$quarter.fits"
    fi
done
"$py" -B scripts/koi196_orbit.py
"$py" -B -c 'from koi196_orbit import timing_grid; timing_grid(.22,"timing_narrow.npz"); timing_grid(.35,"timing_wide.npz")'
"$py" -B scripts/koi196_evidence.py
"$py" -B -c 'from koi1_spectra import run; from koi196_orbit import OUT; run(OUT)'
for label in O0 O1 O2 O3 O4 O5 O2pub O4pub; do
    "$py" -B scripts/koi196_fit.py "$label"
    "$py" -B scripts/koi196_results.py "$label"
done
"$py" -B -c 'from koi1_geometry import run; from koi196_fit import Kepler41,OUT; [run(s,Kepler41,OUT) for s in ("O0","O1","O5")]'
"$py" -B scripts/koi196_clock_audit.py
"$py" -B scripts/koi196_velocity_check.py
"$py" -B scripts/koi196_results.py
"$py" -B -m unittest discover -s tests > "$out/tests.log" 2>&1

