# Main-branch review: what to investigate next

Reviewed `origin/main` at merge commit `c730e14c`. This is a focused code-and-result review, not a clinician's adjudication or a complete independent replication. The six existing synthetic tests passed. The AF-label mapping remains the confirmed 0 = non-AF, 1 = AF.

## The important correction

The previous handoff describes whole-trajectory segmentation as a next investigation. An earlier analysis already did it: `experiments/af_density_final_clinical_inference/scripts/segmentation.py` and `results/segmentation_sensitivity.csv`. It reconstructs history and index episodes after joining non-AF interruptions bounded by AF. Selected six-hour burden-adjusted results:

| Population and treatment | Density-defined episodes / patients | HR per 0.10 density | Model-based 95% CI |
|---|---:|---:|---:|
| Holter, no gap merging | 452 / 106 | 0.946 | 0.899–0.996 |
| Holter, merge gaps up to 10 seconds | 336 / 98 | 0.965 | 0.901–1.032 |
| Holter, merge gaps up to 30 seconds | 251 / 93 | 0.912 | 0.855–0.973 |
| Vilnius, no gap merging | 101 / 11 | 0.882 | 0.734–1.061 |
| Vilnius, merge gaps up to 30 seconds | 73 / 8 | 0.883 | 0.729–1.069 |

This is not a matched comparison: merging changes index episode onset, eligibility, historical exposure and the patients/episodes analyzed. Its intervals are model-based; do not compare them to patient-bootstrap intervals as though they were identical.

It is also not the same endpoint as the frozen-onset 30-second analysis. The whole-trajectory code joins a short non-AF gap only if followed by AF, recodes that gap as AF, and marks the next non-AF transition as an event. It does not independently require the next non-AF interval to be observed for 30 seconds before it records an event. At exactly 30 seconds it merges (`<=`) whereas the sustained endpoint accepts 30 seconds (`>=`). In contrast, `sustained_endpoint.py` keeps each original index and historical window fixed, reports event time at the beginning of a non-AF period subsequently observed for at least 30 seconds, and censors an unconfirmed candidate at its start. Both answer useful but different questions. Retrospective confirmation also means an event near a prediction horizon may only become known after that horizon.

The historical-only gap analysis and a complete-prior-boundary sensitivity also already exist. Reuse those results and clarify the estimand; do not present whole-trajectory analysis or complete-boundary sensitivity as wholly uninvestigated.

## New focused cohort check

Using the frozen endpoint cache, the original density-defined six-hour cohort, the existing fast Cox implementation and 500 deterministic patient bootstrap draws per cohort, we re-estimated the burden-adjusted HR per 0.10 density. Event totals below count all observed follow-up, not just the first hour.

| Cohort | Episodes / patients | Any-transition HR (patient-bootstrap 95% interval) | 30-second HR (patient-bootstrap 95% interval) | Endpoint time or event status changed |
|---|---:|---:|---:|---:|
| IRIDIA | 80 / 37 | 0.962 (0.828–1.117) | 0.962 (0.828–1.117) | 0 / 80 |
| LTAFDB | 254 / 36 | 0.950 (0.879–1.011) | 1.031 (0.899–1.210) | 190 / 254 |
| SHDB | 118 / 33 | 0.938 (0.874–1.097) | 0.896 (0.830–1.051) | 39 / 118 |
| Vilnius | 101 / 11 | 0.882 (0.656–1.026) | 0.810 (0.524–0.969) | Not calculated here |

The Vilnius estimates are from the already committed aggregate table. The three Holter cohort estimates are new exploratory fixed-definition analyses, recorded in `cohort_endpoint_change.txt`; the changed-endpoint counts were checked from the same private endpoint cache. A changed endpoint can be a changed event time, event status, or both. Different cohort composition, annotation practice and recording characteristics may all matter; these data alone do not identify the cause. The Vilnius estimate rests on 11 patients and its bootstrap interval is fragile. These separate estimates are not a formal interaction test.

The change in pooled Holter log-HR between the 30-second and any-transition endpoints was +0.060, with a paired 500-patient-bootstrap interval of −0.025 to +0.171. This direct comparison includes zero; a change in point estimate and one interval crossing 1 while another does not is not, on its own, evidence of a significant endpoint interaction. The paired exploratory output is in `paired_endpoint_change.txt`.

## Recommended next contribution

The strongest clinical question is **how consistently brief exits from AF are annotated and how clinically meaningful sustained termination is across cohorts**. Density remains a candidate predictor, not a direct measure of remodeling. Prioritize:

1. Have electrophysiology reviewers independently adjudicate a stratified, blinded sample of original waveform transitions, oversampling changed and unchanged endpoints across LTAFDB, SHDB, IRIDIA and Vilnius. Include enough waveform after each transition to judge 10-, 30- and 60-second persistence, recording boundary and quality. Existing Vilnius adjudication templates contain pending reviews; 15-second strips alone cannot establish 30 seconds of persistence. Clinical adjudication requires qualified human reviewers.
2. Write down distinct estimands before new models: instantaneous annotated transition; sustained non-AF from a fixed onset; and a merged-episode phenotype. Fix the exact threshold rule and how unknown rhythm, recording end and windows intersecting a merged episode are handled. Non-AF is not automatically sinus rhythm. Separate retrospectively confirmed time of transition from the time at which confirmation becomes available for prediction.
3. Use the existing trajectory reconstruction as a starting point, and create an explicitly confirmed sustained endpoint after reconstructing the history and index episodes. Match index events or quantify transitions between populations; display cohort-level patient counts, endpoint changes and both per-patient and pooled results. Predefine the paired contrast and patient-bootstrap method, with clear censoring rules. This targeted comparison addresses the gap between the two already completed analyses rather than repeating either.
4. Refit between/within-patient models and selected individual-history predictors under the revised definitions only after the event labels and validation plan are fixed. Use past-only information for real-time predictors and patient-disjoint cohort evaluation. Do not prioritize a larger model or SurvivalPFN rerun over endpoint validity.

The null simulations demonstrate that an inverse between-patient association can arise without a direct density effect in the stated simulated model. They do not disprove a biological role for density, and they did not reproduce the observed absent-AF group pattern. Validate simulation assumptions separately.

## Reproduction and limitations

`paired_endpoint_change.py` and `cohort_endpoint_change.py` use private source files, fixed seed 20261219 through the existing shared bootstrap function, and 500 patient-cluster draws. They must be run from the repository root with the local dependencies and patient-level cache. They write only aggregate summaries. The input cache is reused. Its zero-second event times and statuses exactly matched all 452 density-defined Holter and 101 density-defined Vilnius reference episodes; this check does not independently verify raw waveform labels or rebuild the endpoints from source. The original external-reviewer backend required by the local experiment-audit skill was unavailable in this session; this review is not a formal cross-model integrity verdict.
