# Competing explanations and estimands — preliminary

The candidate is an association between historical AF concentration and later ectopic organization among selected episodes. Adjustment describes a conditional association, not a causal direct effect. In particular, conditioning on the completed index duration or on post-termination ectopic count changes the estimand and may introduce selection or mediation bias.

| Quantity | Role to investigate; not an automatic adjustment |
| --- | --- |
| Historical burden, episode count, longest episode, longest share, time since last AF and prior non-AF interval | Mathematical dependence and competing summaries of AF history; collinearity and support must be assessed. |
| Index duration, onset and termination certainty, recording time and intervention | Episode context and potential selection; duration is known only at termination. Intervention status may be unavailable. |
| Eligible beat count, ectopic count, sinus rate, ventricular ectopy, noise and annotation reliability | Measurement and precision factors. Ectopic count is part of the candidate statistic's conditioning and may carry biological information. |
| Age, sex, medication, ablation history, structural heart disease and left atrial diameter | Potential patient-level explanations or confounders if reliably available; avoid inventing missing values or implying complete covariate coverage. |

A conceptual, uncertain diagram is:

```mermaid
flowchart LR
 U[Patient substrate and treatment] --> H[Historical AF burden and density]
 U --> I[Index episode duration and termination]
 U --> E[Post-termination ectopic count and organization]
 H --> I
 H --> E
 I --> E
 Q[Signal quality and beat-label process] --> O[Measured ectopic organization]
 E --> O
 I --> S[Five-minute sinus observation selected]
 E --> S
 Q --> S
```

The arrows are hypotheses, not established directions. Conditioning on S can select episodes according to both recurrence and measurement quality. A count-conditioned random-placement reference is a mathematical baseline; rate variation, autonomic state and changing local ectopic intensity can produce excess clustering without self-excitation.

## What the proposed comparison would and would not mean

Let `H` be the pre-onset density, `B` the pre-onset burden, `C` the prespecified pair excess, `K` the number of eligible target ectopic beats, and `S=1` indicate that the index onset and termination are observable and the subsequent five-minute window meets all approved rhythm and quality rules. A candidate **descriptive** estimand is the difference in expected `C` between episodes with different observed `H`, at specified values or strata of `B` and other approved historical summaries, among `S=1` episodes for which `C` is measurable. Its exact functional form and weighting are not fixed. It is an association in selected observed windows, not an effect of changing AF density.

A model that gives each episode equal weight answers a different population question from one that first averages over each patient's eligible episodes and then gives each patient equal weight. Either can be dominated by prolific patients in different ways; the investigator should prespecify the target and assess episode concentration. Within-patient density contrasts require patients with at least two eligible episodes and meaningful exposure variation; a pooled association cannot establish such a contrast. Neither a large number of beats nor many episodes from one person supplies independent patient replication.

The null for `C` conditions on the **observed K within each window**, which fixes the expected pair fraction under the specified random-placement reference. This does not make the measurement's variance or precision independent of K, and it does not automatically control patient-level confounding by ectopic rate. Further adjustment for K, stratification by K, and excluding windows below a minimum K each change the comparison and can condition on a post-termination characteristic. If K is affected by prior AF or by shared causes of AF history and ectopy, such conditioning can introduce bias; the direction cannot be inferred from this diagram alone. The five-minute observation requirement likewise selects on post-termination rhythm survival and signal quality, potentially excluding rapid reinitiations. A zero-ectopy window is a meaningful clinical observation but has undefined pair organization and must not be assigned `C=0`.

The complete index episode duration is known at the post-termination landmark. It is therefore temporally available as a descriptive covariate, but conditioning on it asks a different question from an unadjusted association and does not identify a direct causal effect. Source-specific measurement reliability and medication, autonomic state, AF burden and episode architecture remain alternative explanations. Reporting should include the number and characteristics of excluded or undefined windows through the approved aggregate workflow before interpreting any eventual association; no such counts are calculated in Stage 0.
