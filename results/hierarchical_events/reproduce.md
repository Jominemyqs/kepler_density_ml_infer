# Reproducing the hierarchical-event comparison

Run in the kepler_density_ml_infer repository with its existing environment and archived collaborators' release. For a clean numerical rerun, use a separate checkout or copy, including the unchanged prior result inputs. The native window and OU libraries from the earlier studies must be built for the machine architecture. Their source is scripts/koi98_window_stats.c and scripts/koi98_gp.c. Record the machine and library versions when comparing numerical diagnostics.

```sh
export PYTHONPATH=scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/tmp/hier-event-mpl
py=../.venv/bin/python
out=results/hierarchical_events
mkdir -p "$out"/chains "$out"/observations "$out"/config
shasum -a 256 -c "$out"/freeze.sha256
shasum -a 256 -c "$out"/decision.sha256
"$py" -B scripts/hier_inputs.py prepare

# Development uses archived M0 chains and exactly the earlier held-out windows.
for h in 830 183 7259; do
    "$py" -B scripts/hier_events.py "$h"
    "$py" -B scripts/hier_predict.py "$h"
done
for h in 830 7259; do "$py" -B scripts/hier_recovery.py "$h"; done

# The first M0 proposal had negligible overlap for the 7259 alternatives.
cc -O3 -shared -fPIC scripts/hier_component.c -o "$out"/hier_component.so
for m in M1 M2; do
    "$py" -B scripts/hier_refit.py 7259 "$m"
done
"$py" -B scripts/hier_predict.py 7259 7259_M1_h1
"$py" -B scripts/hier_predict.py 7259 7259_M2_h25
for m in M1 M2; do "$py" -B scripts/hier_warm.py 7259 "$m"; done
"$py" -B scripts/hier_cross.py
"$py" -B scripts/hier_mixed_kernel.py

# Evaluate confirmation after the development decision is frozen.
for k in 5357901 6291653; do "$py" -B scripts/hier_inputs.py "$k"; done
for h in 188 850; do
    "$py" -B scripts/hier_events.py "$h"
    "$py" -B scripts/hier_predict.py "$h"
done
for h in 830 850; do "$py" -B scripts/hier_quarters.py "$h"; done
"$py" -B scripts/hier_observability.py
"$py" -B scripts/hier_stress421.py
"$py" -B scripts/hier_tables.py
"$py" -B scripts/hier_external.py
"$py" -B -m unittest discover -s tests
```

## Reading the outputs

- **comparison.csv** contains one selected computational result per host and model. Densities and their five quantiles are in kg/m³. sdXX_pct is the fractional depth SD as a percentage of transit depth. Raw, fold and depth refer to conditional predictive upper tails. whole, inner and conditional are normalized joint temporal-block log scores in nats. Delta columns subtract M0 on identical data. hierarchy_gain compares M1 to M0, ou_gain compares M2 to M1. Monte Carlo errors come from four proposal-chain groups; paired errors use common proposals when available. score_numerator_ess measures concentration of the predictive integral. Conditional scores or diagnostics from rows with valid=false have no established computational accuracy. qualified adds time-window support, noise and all three predictive gates.
- **bridge_LABEL.npz / weights_LABEL.npz** retain underlying physical samples and their joint physical–hyperparameter probabilities. x and physical share row order, four chains in order. The physical array for these single-host models contains (ρ, q1, q2, host light fraction, b, radius ratio, e cosω, e sinω, epoch seconds, s_d). The log array has axes (draw, quantity, hyperparameter). Quantity order is fit likelihood, fine fit likelihood, whole-block prediction, unconditional inner prediction, conditional inner prediction. Hyperparameter index is 6 × noise index + 2 × scale index + quarter index, in the order in hier_events.py. M0 uses index 4, M1 the first six, M2 all 30. To sample a marginal density draw, sum that model's weights over its hyperparameter axis, normalize and sample a row. Raw proposals alone are not model posterior samples. A failed component or importance calculation remains on disk for audit.
- **chains/** contains fresh M0 proposals and the fit-only 7259 component proposals, including failed attempts. Their JSONs give steps, acceptance, convergence, ESS, timings and seeds. Stage B caps native chains and monitors the grazing branch when sampled. Reweighting overlap and finer-grid checks are separate in models_LABEL.csv. Weighted ESS uses subsampled physical draws (not full-chain autocorrelation ESS). Relative grid ESS and density median displacement use posterior weights. Score errors describe numerical integration, not sampling errors over hosts or quarters.
- **recovery_HOST.csv** stores known truths and all intervals, **coverage.csv** their Wilson limits, and **quadrature_HOST.csv** the 24-case grid check. **stress421_cases.csv** compares alternative fits on paired legacy observations with the original fixed-shrinkage result. **timestamps_events.csv** uses the frozen earlier flux-blind local geometry diagnostic. **external.csv** contains the post-freeze Gaia eligibility, measurement-error-propagated scores and predictive percentiles. No new external catalog acquisition is needed.

