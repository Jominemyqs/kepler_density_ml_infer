# Advancement decision for stellar-density NPE

**NO-GO for the full ten-parameter model or cross-KOI inference.** Continue the existing nine-parameter experiment on KOI-97.01 with R1. This decision follows matched synthetic posterior discrepancies and a remaining loss of limb-shape information in the real light curve. All reported references passed the chain gate.

| Question | Finding |
|---|---|
| Does more event information help? | Yes for event-depth dispersion. The real matched median moves from 0.908% to 0.752% of depth, versus 0.732% in the full window. Real density remains near 234–237 kg/m³ with roughly 12% fractional uncertainty. |
| What is lost in compression? | R1 recovers much of the dispersion information. Its largest real median shift against the full-window posterior is 0.84 full half-widths in q1. The omitted continuum shoulders explain very little of this difference. |
| How accurate is the neural approximation? | The physical ridge orientations are usually recognizable. One qualified R1 case (density_edge, NSF) shifts q2 by 14.96 matched half-widths. The median R1 split-reference SW noise floor is 0.15. Difficult-case distances exceed that scale. |
| Is the simpler architecture competitive? | Yes. MDN achieves a better mean physical log score on both representations with lower fit and sampling costs. NSF gives smaller joint distances in several cases. Neither estimator dominates calibration, held-case posterior shape and compute simultaneously. |
| Does calibration justify expansion? | Density covers the truth about 70% of the time at nominal 68%. Some other marginals under-cover. Selection on high true eccentricity accounts for a substantial conditional density-coverage deficit in the exact-prior control and in matched chains. It cannot explain a same-summary neural–MCMC discrepancy. |
| Does single-target amortization justify moving across stars? | Inference is fast once trained, but both the simulator and embedding are conditioned on this star's design. Cross-target fidelity and its amortization cost are unmeasured. |

## Smallest next experiment

1. **Test the orbit–density boundary first.** In the lower-density case, 49% of R1 MDN draws and 61% of NSF draws pair an orbit with a preliminary apparent density that would imply an out-of-prior physical density. Exact-summary MCMC gives 0.66%. Keep R1, the simulator, both heads and the 8,160 training cases fixed. Add a feature or bijective orbital preconditioner that integrates eclipse-prior mass against the *uncertainty* in the apparent-density fit and the physical bounds, retaining full support. Use observation 345 for development, then evaluate fresh lower- and upper-boundary cases with independently diagnosed chains. Compare wrong-side orbital mass, q₂ and density ranks, and the joint distance. Repeat with a second seed before increasing the simulation budget. This isolates the effect of the feature or transform.
2. **Test the residual compression loss before enlarging the physical model.** Add one event-wise projection orthogonal to the depth template and sensitive to limb shape. Keep the same folded bins and propagate every covariance term. Compare its exact-summary MCMC with R1 and the unbinned reference on the real star and the existing paired synthetic full-window cases. This isolates representation error without requiring another neural architecture.
3. **Retain a real-noise check.** Use an independently held contiguous donor block or quarter for a predeclared lag/variance statistic. Upstream clipping and selection, long-timescale covariance, genuine grazing geometry and new observing designs remain outside the validated domain.

For the next decision, require a diagnosed reference for each predeclared hard stratum, repeatable improvements in joint distance relative to the split-chain floor and acceptable marginal/ridge mass errors with uncertainty. Check the downstream scientific quantities, particularly q₁, radius ratio and s_d, alongside density. The independent seismic and Gaia densities played no role in training, selection or this decision.

[Representation comparison](koi97_representation_comparison.md) · [Posterior validation](koi97_posterior_validation.md) · [Architecture and cost](koi97_architecture_benchmark.md) · [Machine-readable comparison](../results/koi97_archbench/benchmark.csv)
