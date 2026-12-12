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
