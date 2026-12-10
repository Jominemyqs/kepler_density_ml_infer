#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/kepler98mpl}
py=${KEPLER_PYTHON:-../.venv/bin/python}
out=results/stellar_followup
mkdir -p "$out"
for stamp in 2010111051353 2010140023957 2010174090439; do
    if ! test -s "$out/q5_${stamp}.header"; then
        curl --fail --silent --show-error --range 0-23039 "https://archive.stsci.edu/missions/kepler/lightcurves/0114/011446443/kplr011446443-${stamp}_slc.fits" -o "$out/q5_${stamp}.header"
    fi
done
"$py" -B -c "from koi1_chains import fit; from archive import ROOT; fit('O4','omit4to7',ROOT/'results/stellar_followup')"
"$py" -B scripts/koi1_season_validation.py
"$py" -B scripts/koi1_season_checks.py
"$py" -B scripts/stellar_followup_summary.py
"$py" -B scripts/stellar_followup_gaia.py prepare
for target in $("$py" -B -c "import pandas as pd; d=pd.read_csv('results/stellar_followup/gaia_selection.csv'); print(*d.loc[d.selected,'koi'].str.slice(1,6).astype(int))"); do
    "$py" -B scripts/stellar_followup_gaia.py "$target"
done
"$py" -B scripts/stellar_followup_gaia.py score
"$py" -B -m unittest discover -s tests > "$out/tests.log" 2>&1

