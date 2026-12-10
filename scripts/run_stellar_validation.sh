#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kepler-stellar-mpl"
py="${KEPLER_PYTHON:-../.venv/bin/python}"
"$py" -B scripts/stellar_observations.py
# Recheck the source tables on demand, or reuse the versioned verification outputs.
if [[ -n "${BERGER_TABLE2:-}" && -n "${BERGER_TABLE4:-}" ]]; then
  "$py" -B scripts/stellar_gaia_verify.py "$BERGER_TABLE2" "$BERGER_TABLE4"
fi
if [[ -n "${FURLAN_TSV:-}" ]]; then "$py" -B scripts/stellar_imaging.py "$FURLAN_TSV"; fi
for koi in 1 5 97 98 22 127; do
  "$py" -B scripts/stellar_mcmc.py "$koi"
done
for koi in 5 97; do "$py" -B scripts/stellar_mcmc.py "$koi" imaging_eclipse; done
for koi in 1 5; do
  for mode in white_eclipse event_eclipse blend_eclipse; do
    for blocks in 1400 5200; do "$py" -B scripts/stellar_chain_check.py "$koi" "$mode" "$blocks"; done
  done
done
"$py" -B scripts/stellar_geometry_check.py
"$py" -B scripts/stellar_noise_audit.py
"$py" -B scripts/stellar_scoring.py
"$py" -B -m unittest discover -s tests
