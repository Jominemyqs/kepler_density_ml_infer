# Where the KOI-97.01 residual comes from

At +1.971 hours the 98-event stack is **133.2 ppm below** the restricted transit model. Its formal standard error is 18.6 ppm and its whole-event bootstrap standard error is 20.5 ppm. Of 97 events with coverage, 73 have a negative residual and 24 have a positive residual. Each of the six quarters has a negative mean. The egress discrepancy is shared across epochs, although an individual short-cadence transit rarely measures it precisely. The bin was identified from the original fit. These are descriptive replication and sensitivity checks, not the significance of a pre-specified search for an anomaly.

## Observation and calculation

The read-only input was the collaborator's KOI-97.01 HDU for KIC 5780885. We recovered the pilot optimum with its archived eight-node-per-bin observing design. We then calculated the five-subexposure, quadratic batman model at each stored time, subtracted it from FLUX_DET and weighted the residual by FLUX_DET_ERR⁻². Events are indexed by the delivered ephemeris, P = 4.885488596 d and T₀ = 134.2768785 BKJD. Quarter assignments use the target's quarterly archive time ranges and the predicted event centers. All observations are SC, with a nominal exposure of 58.8488 s. There are 98 events between epoch 26 and 136, 122,735 delivered rows, 122,177 accepted rows and 39,030 accepted rows in the inner 60-bin window. The per-event files record the actual phase-bin counts, including empty bins. [Integration and mask provenance](dataset_integration.md) · [Event table](../results/koi97_model_diagnostics/events.csv) · [Epoch-by-phase arrays](../results/koi97_model_diagnostics/epoch_phase.npz)

| Quarter | Events | Egress bin residual ± event-bootstrap SE (ppm) | Median OOT scatter / formal error |
|---|---:|---:|---:|
| Q3 | 17 | −104 ± 53 | 0.990 |
| Q4 | 16 | −104 ± 50 | 0.995 |
| Q5 | 18 | −158 ± 49 | 0.989 |
| Q6 | 18 | −128 ± 42 | 0.981 |
| Q7 | 16 | −186 ± 46 | 0.988 |
| Q8 | 13 | −120 ± 58 | 0.983 |

The heatmap retains chronological order and leaves empty bins blank. The quarter bands give one whole-event bootstrap SE, with 400 resamples per quarter. The stack compares propagated within-event measurement errors with 1,000 resamples of complete events. These resamples preserve dependence within an event and assume independent events within the pool. Quarter-level generalization is tested separately. The individual examples are the event nearest the median feature amplitude and the event with the largest absolute standardized feature residual. [Heatmap, quarters and stacked errors](../results/koi97_model_diagnostics/event_phase.png) · [Individual transits and timing](../results/koi97_model_diagnostics/individual_timing.png)

## Influence, sampling and normalization

* Leaving out any one event gives −138.4 to −128.4 ppm. Omitting the upper decile in out-of-transit standardized scatter gives −122.1 ppm. All reported posteriors use the full set.
* The feature bin contains 643 measured cadences, about 95.2% of uninterrupted nominal sampling. Three carry delivered flags. The Spearman correlation of event amplitude with coverage is −0.03, with observation epoch −0.04, with central normalization trend −0.06 and with OOT scatter −0.09. Its correlation with selected polynomial order is −0.21. Only three events have order two. The delivered arrays cannot identify pre-export SAP quality bits or recover previously discarded rows.
* The earlier matched-mask sensitivity restored all 72 upward-flagged inner-window points. The restricted χ² remained 261.5, compared with 267.0 under the delivered mask. This disfavors clipping as the primary cause. [Mask sensitivity](../results/shared97/observed_residuals.json)
* Equal-event means and between-event standard errors are −22.0 ± 9.1 ppm across ingress (−2.5 to −1.8 h), +17.9 ± 6.6 ppm at center (|t| < 1.5 h), and −34.7 ± 9.6 ppm across egress (+1.8 to +2.5 h). The OOT weighted mean is effectively zero by construction. The sign on both shoulders motivated a limb-profile test; a timing displacement primarily produces opposite signs on the two slopes.

## Timing and noise

A linearized displacement of the integrated fixed shape gives a typical single-event formal timing error of 19.9 s. Fitting those offsets against epoch gives **+2.00 ± 2.02 s** at epoch 80.39 and **+0.005 ± 0.064 s per orbit**. The timing residual χ² is 115.6 for 96 nominal degrees of freedom. This exploratory template projection conditions on the shape and delivered baselines. It gives little reason for 98 free timing parameters. The independent unbinned global timing fit is in the [ablation report](koi97_model_diagnostics.md).

Median event OOT scatter is 0.989 formal σ. Median OOT residual autocorrelations at 1, 4 and 16 consecutive SC cadences are 0.015, 0.014 and 0.008. Pairs spanning time gaps are omitted. Across the 60 folded bins the median whole-event SE is 1.095 times the nominal SE. A per-event polynomial estimated from common OOT data couples measurements even when the input noise is independent. OOT clipping also narrows a standardized residual distribution. A scatter near one at single-cadence resolution therefore gives limited information about the covariance of a transit-depth estimate.

The phase pattern and its persistence point to a mean-shape error. Fixing the limb profile explains most of that error in held-out quarters. A second discrepancy survives after the mean is improved. Event-depth scatter is 1.82 standardized units after polynomial profiling, compared with a 95% white-noise predictive range of 0.87–1.14. A single inflated error on every folded bin would confound these two effects. [Predictive diagnostics](../results/koi97_model_diagnostics/predictive.json) · [Controlled comparisons and revised benchmark](koi97_model_diagnostics.md)

