# What one depth measurement per transit can preserve

Full-transit projections recover most of the missing event-depth information in the real KOI-97.01 window. The exact-summary median falls from **0.908% to 0.752% of transit depth**. The full-window median is **0.732%**. The projected summary closes about 89% of the central-summary median gap. Its central 68% width is close to the full-window width. The density medians differ by only a few kg/m³ across the three likelihoods.

| Matched MCMC | Density, kg/m³ | Depth SD, % of depth | q₁ | q₂ | e sin ω |
|---|---|---|---|---|---|
| R0 | 235.1 [211.5, 265.5] | 0.908 [0.777, 1.074] | 0.307 [0.295, 0.320] | 0.350 [0.327, 0.373] | -0.0046 [-0.0466, 0.0325] |
| R1 | 234.1 [208.2, 265.5] | 0.752 [0.677, 0.836] | 0.307 [0.295, 0.320] | 0.350 [0.328, 0.374] | -0.0038 [-0.0464, 0.0360] |
| full | 236.7 [210.6, 267.5] | 0.732 [0.661, 0.806] | 0.317 [0.305, 0.329] | 0.335 [0.314, 0.358] | -0.0052 [-0.0468, 0.0349] |

![Real-star representation posteriors](../results/koi97_archbench/figures/representation.png)

## Observation and likelihood

All models use 98 retained short-cadence events, the same eight physical parameters plus ln s_d, the archived eclipse prior and analytically integrated event polynomials and depth fluctuations. Both summaries use 47,110 cadences inside ±0.17 d. Outer continuum data beyond ±0.20 d condition each event's polynomial prior. The stored transit model integrates five samples across 58.8488 s at the archived knot grid and interpolates to the measured times. This analysis is conditional on the delivered flags, timestamps and formal uncertainties. [Parent model and priors](koi97_expanded_npe.md)

Let Wₑᵦ be the sum of inverse-variance cadence weights in event e and bin b and Fᵦ the weighted fold. R0 keeps 81 folded bins and 98 central event means. R1 uses a fixed circular template with log₁₀(ρ / [kg m⁻³]) = 2.55, b = 0.50, radius ratio 0.085, q₁ = 0.36, q₂ = 0.32 and zero epoch shift. Its positive bin depths Tᵦ are divided by their maximum. The fixed template is evaluated at the existing cadence-weighted quadrature nodes. T is nonzero in 61 bins covering 36,416 timestamps. Templates and weights are identical across simulation truths, architectures and test observations.

For Dₑ = Σᵦ Wₑᵦ Tᵦ², the event projection is Pₑ = Σᵢ wᵢ Tᵦ₍ᵢ₎ (yᵢ−1)/Dₑ. Its white-noise variance is 1/Dₑ. This is the weighted least-squares amplitude of the fixed depth template with a known continuum. Each encoder receives F and the aligned values F_center + Pₑ − Σᵦ (WₑᵦTᵦ/Dₑ)(Fᵦ−1). The alignment removes deterministic sampling differences and is invertible given F. Uncertainty and observing coverage enter through the actual fixed design, inverse-variance weights, fold errors and event noise scales.

For either linear projection S, the reference uses Sμ and SΣSᵀ. Within an event Σ includes measurement noise and the four potential low-rank baseline/depth loadings. R1's fold–projection covariance includes the shared white-noise term WₑᵦTᵦ/(DₑΣₑWₑᵦ). Events are independent before alignment. The identity ΣₑDₑPₑ = ΣᵦTᵦ(ΣₑWₑᵦ)(Fᵦ−1) makes one folded bin redundant. We undo alignment, drop that central fold entry and factor the remaining 80 fold and 98 event coordinates by a Gaussian Schur complement. The tests directly construct overlapping cadence-level covariance rows and check the joint log density against a dense Gaussian. R0 also agrees with the archived implementation. [Tests](../results/koi97_archbench/tests.txt) · [Observation operators](../scripts/koi97_projection.py)

## Where information remains missing

The following shifts are summary minus full posterior medians, divided by the full posterior's central 68% half-width. SW averages the one-dimensional Wasserstein distance across 64 whitened physical directions. The uncertainty is a block-resampling Monte Carlo SD. Each row compares the same realization. Synthetic full windows replay the same baseline coefficients, depth effects and inner cadences as both summaries, and generate the 0.17–0.20 d shoulders conditional on those coefficients. The real comparison uses the archived 122,177-cadence chain. [Full-window likelihood](../scripts/koi97_bench_full.py)

| Observation | Summary | Chains pass | Density shift | s_d shift | Largest absolute shift | SW ± MC SD |
|---|---|---|---|---|---|---|
| real | R0 | yes | -0.05 | +2.43 | 2.43 (depth_sd) | 0.65 ± 0.03 |
| real | R1 | yes | -0.09 | +0.28 | 0.84 (q1) | 0.27 ± 0.02 |
| legacy | R0 | yes | -0.03 | +1.34 | 1.34 (depth_sd) | 0.41 ± 0.04 |
| legacy | R1 | yes | -0.04 | +0.22 | 0.22 (depth_sd) | 0.17 ± 0.03 |
| typical | R0 | yes | -0.07 | -0.03 | 0.15 (q1) | 0.18 ± 0.03 |
| typical | R1 | yes | -0.11 | -0.19 | 0.19 (depth_sd) | 0.20 ± 0.03 |
| high_e1 | R0 | yes | -0.04 | +0.47 | 0.47 (depth_sd) | 0.69 ± 0.07 |
| high_e1 | R1 | yes | -0.05 | +0.49 | 0.49 (depth_sd) | 0.21 ± 0.02 |

Omitting the 8,270 shoulder points while retaining **every unbinned inner cadence** moves the median of every physical parameter by at most 0.113 full-window half-widths on the real star. Reweighting 2,000 full-window draws gave weight ESS 1971. The remaining real q₁ shift of about 0.84 half-widths with R1 therefore comes principally from compression within the transit window. Its sign and magnitude on one star do not establish a repeated-sampling bias. The 81-bin fold includes a relatively wide central bin, and the scalar depth projection discards within-event shape orthogonal to the template. The present comparison cannot apportion the remaining loss between these two effects. [Shoulder control](../results/koi97_archbench/shoulder_control.csv) · [All nine parameters and 95% intervals](../results/koi97_archbench/posterior_intervals.csv) · [Joint comparisons](../results/koi97_archbench/joint_distances.csv)

Retain R1 for estimating s_d on this design. A small follow-up can add one template derivative sensitive to limb shape per event and propagate its covariance with the existing projections. The full-window chain remains the scientific reference.
