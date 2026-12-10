#!/usr/bin/env bash
# Run from the existing physical-validation checkout with the curated ZIP accessible.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${KEPLER_PYTHON:-../.venv/bin/python}
export PYTHONPATH=scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/kepler98mpl}
out=results/koi1_orbit
mkdir -p "$out"
# The completed KOI-98 libraries are read-only dependencies. Build only if absent.
for spec in 'koi98_full_window window_stats koi98_window_stats' 'koi98_correlated_noise gp_stats koi98_gp' 'koi98_correlated_noise gp_draw koi98_gp_generate'; do
    read -r folder lib source <<< "$spec"
    if [[ ! -f results/$folder/$lib.so ]]; then
        mkdir -p "results/$folder"
        cc -O3 -shared -fPIC "scripts/$source.c" -o "results/$folder/$lib.so"
    fi
done
"$py" -B scripts/koi1_inputs.py
"$py" -B scripts/koi1_orbit.py
"$py" -B scripts/koi1_priors.py
"$py" -B scripts/koi1_spectra.py
"$py" -B -m unittest discover -s tests > "$out/tests.log" 2>&1
scenarios=(O0 O1 O2 O3 O4 O5)
"$py" -B scripts/koi1_chains.py "${scenarios[@]}" O4linear O4unit O0unit
"$py" -B -c "from koi1_chains import fit; [fit(s,'all') for s in ['O1unit','O2unit','O3unit','O5unit']]"
"$py" -B -c "from koi1_chains import fit; [fit(s,'noq2') for s in ['O1','O4']]"
"$py" -B scripts/koi1_geometry.py "${scenarios[@]}"
"$py" -B scripts/koi1_noise.py
"$py" -B scripts/koi1_noise.py O1 O4
"$py" -B scripts/koi1_predict.py "${scenarios[@]}" O4linear O4unit O0unit O1ou O4ou
"$py" -B scripts/koi1_checks.py depth "${scenarios[@]}" O4linear O1ou O4ou
"$py" -B scripts/koi1_checks.py exposure O1 O4 O5
"$py" -B scripts/koi1_clock.py
"$py" -B scripts/koi1_quarters.py
"$py" -B scripts/koi1_results.py

