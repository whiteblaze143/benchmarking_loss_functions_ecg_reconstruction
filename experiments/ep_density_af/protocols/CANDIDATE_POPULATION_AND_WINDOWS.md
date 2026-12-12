# Candidate population and windows — for investigator review

The scientific target is patients with recurrent AF whose index episode begins after a fully observed six-hour historical window, has a known onset and offset, and is followed by five minutes of interpretable sinus-context ECG with independently supported ectopic beat labels. A six-minute minimum index duration, six-hour history, and five-minute outcome window are provisional research choices, not established clinical thresholds. No patient-level eligibility counts have been generated.

The history window ends at the index onset. AF density is defined only for histories with nonzero, noncontinuous AF and adequate known-rhythm coverage. Index duration is available only after observed termination; it can be a covariate in a post-termination analysis but cannot be used as an onset-time predictor. The outcome window starts at the observed AF offset and retains isolated target ectopic beats. An observed ectopic beat does not by itself make the window ineligible. Recurrent sustained AF or another sustained rhythm, unresolved transitions, recording gaps, noisy segments and unknown beat labels need explicit prespecified handling.

```mermaid
flowchart TD
 A[AF index onset and offset available] --> B[Six-hour historical rhythm coverage]
 B --> C[Density defined and index duration at least six minutes]
 C --> D[Termination to verified sinus-context rhythm]
 D --> E[Five-minute observed window and valid beat labels]
 E --> F[Measurable count-conditioned ectopic clustering]
 D -->|Immediate recurrence, ambiguity or loss| X[Excluded or indeterminate; report reason]
 E -->|Too few verified ectopic beats| Y[Clustering undefined or unreliable; report separately]
```

This design selects episodes with a measurable early post-termination window. Patients with immediate AF reinitiation or poor signal may be systematically excluded; findings would not describe all terminations. IRIDIA's documented first sinus beat does not prove the next five minutes are sinus rhythm, and SHDB's `(N` does not by itself establish sinus rhythm. LTAFDB's reference beat types and rhythm markings require a source-specific validity review. A trial intervention or cardioversion cannot be assumed absent merely from an annotation.

### Unresolved atrial-bigeminy rule

The LTAFDB rhythm table contains `(AB` (atrial bigeminy). A rule requiring only `(N` or `(SBR` throughout the entire outcome window could systematically discard windows with an organized atrial ectopic pattern, changing the target population and potentially removing highly clustered examples. It is not enough to say that isolated PACs are allowed: investigator and clinical review must decide whether a source-confirmed sinus-context `(AB` interval can be retained, how its boundaries and morphology are validated, and how it differs from sustained tachyarrhythmia. Prespecify this without viewing density–ectopy associations, report exclusions, and do not silently merge `(AB` into confirmed sinus. Until then no cohort has passed the five-minute eligibility gate.
