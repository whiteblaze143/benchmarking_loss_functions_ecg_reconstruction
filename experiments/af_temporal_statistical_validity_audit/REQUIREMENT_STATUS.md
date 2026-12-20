# Scope status — 19 December 2026

The audit is ongoing. `Partial` means some evidence exists but the full requested scope is not complete. Evidence pointers identify starting points, not a claim that each file resolves the entire requirement.

| Requested section | Status | Evidence and remaining work |
| --- | --- | --- |
| 1 Estimands | Partial | `ESTIMAND_REGISTRY.md`; competing events and treatment ascertainment remain incomplete. |
| 2 Episode inventory | Partial | Canonical and raw `ELIGIBILITY_FLOW` files; complete recording-hours, source reconciliation and all reasons remain. |
| 3 Factorial eligibility | Partial | Canonical and raw `TEMPORAL_SELECTION_MATRIX` files; matched-population and all support summaries are incomplete. |
| 4 Endpoint construction | Partial | Prior endpoint audits and segmentation sensitivities; blinded review pending, interventions incomplete. |
| 5 Feature dictionary | Partial | `FEATURE_DICTIONARY.csv` covers 25 entries, not every model or clinical variable. |
| 6 Transformations | Partial | Selected arithmetic and spline checks; distributions, examples and held-out comparisons for all predictors remain. |
| 7 Undefined density | Partial | Representation verified in two eligible tables; prespecified alternative encodings and phenotypes remain. |
| 8 Collinearity | Partial | Correlation, VIF and rank checks; covariance resampling and graphical dependence remain. |
| 9 Historical predictors | Partial | Prior outcomes and selected timeline checks; all temporal representations not compared. |
| 10 Cox assumptions | Partial | PH, spline, piecewise, risk-set and influence checks; plots and full functional-form tests remain. |
| 11 Alternative survival models | Partial | Matched Cox, piecewise Cox and parametric accelerated failure time fits; matched absolute predictions and calibration remain. |
| 12 Recurrent episodes | Partial | Patient clustering, influence and matched patient-stratified fits; frailty and equal-patient weighting remain. |
| 13 Censoring | Partial | `CENSORING_IPCW_AUDIT.md`; observed-censoring predictors and full simulation sensitivities remain. |
| 14 Competing events | Partial | Endpoint described as annotated transition; treatment identification and competing-event models remain. |
| 15 Discrete-time models | Partial | Boundary, censoring and monotonicity checks; alternative baseline flexibility and likelihood verification remain. |
| 16 Leakage | Partial | Selected M03/M17 isolation checks; all model paths and tuning not verified. |
| 17 Model comparison | Partial | Paired feature-set comparisons; full phenotype and unknown-onset subgroups remain. |
| 18 Calibration | Partial | Cohort-level calibration and descriptive bins; intervals, flexible curves and duration strata remain. |
| 19 Uncertainty | Partial | Clustered Cox, fixed-prediction and full-refit bootstraps; full cohort and influential-patient variation remains. |
| 20 Penalization and complexity | Partial | Key fixed settings documented; full training-only tuning, learning curves and coefficient stability remain. |
| 21 Information support | Partial | Patient, event and weight counts; formal prediction-model sample-size and precision analysis remains. |
| 22 Literature | Partial | `LITERATURE_EVIDENCE_MATRIX.md`; full supplements and several methodological sources remain. |
| 23 ADEMP | Partial | 3,000 Cox simulation fits across three mechanisms; broader AF-generating and prediction scenarios remain. |
| 24 Numerical verification | Partial | Features, selected leakage and IPCW independently checked; earlier Cox triangulation inspected. Other named estimators remain. |
| 25 Execution priorities | Partial | P0–P2 findings recorded; P0 and P1 are not fully closed. |
| 26 Deliverables | Partial | All 15 named report or table paths exist, but several cover only initial analyses; they must not be mistaken for complete deliverables. |
| 27 Reproducibility and safety | Partial | Aggregate-only audit outputs, selected input hashes and environment recorded; complete source checksums and lockfile remain. |
| 28 Scientific decision | Partial | `FINAL_SCIENTIFIC_INTERPRETATION.md` is an interim conclusion; expanded analyses and clinical review are pending. |
