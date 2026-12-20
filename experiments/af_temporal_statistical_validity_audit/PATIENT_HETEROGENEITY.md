# Patient heterogeneity and influence — interim findings

The frozen density-defined Holter population contains 452 episodes from 106 patients. Fifty-nine patients have at least two density-defined episodes and at least one termination. Fifty-seven have at least two episodes and density standard deviation greater than 1e-6. The three patients with the most episodes contribute 88 episodes, or 19.5% of the total. Episode count therefore does not describe independent patient support.

A new exploratory sensitivity refit the original cohort-stratified, burden-adjusted Cox model after omitting each patient in turn. The full-sample density HR per 0.10 was 0.946 (patient-clustered 95% CI 0.899–0.996). Across all 106 successful deletion fits, the point estimates ranged from 0.939 to 0.959, with median 0.946. This range is not a confidence interval and does not test causal mechanisms. Failures and warnings were treated as errors and logged; none occurred.

| Omitted cohort | Episodes remaining | Patients remaining | Density HR (patient-clustered 95% CI) |
| --- | ---: | ---: | --- |
| IRIDIA | 372 | 69 | 0.947 (0.897–1.000) |
| LTAFDB | 198 | 70 | 0.939 (0.860–1.025) |
| SHDB | 334 | 73 | 0.948 (0.892–1.006) |

The cohort deletion fits use different populations. Confidence intervals cross or approach 1, but the change in statistical significance is not a test of differences across cohorts. `COX_COHORT_INFLUENCE.csv`, `COX_PATIENT_INFLUENCE_SUMMARY.csv`, `COX_INFLUENCE_FAILURES.csv`, and `cox_influence.py` contain the aggregate results and implementation. Patient identities were not exported.

The earlier patient-stratified model included 405 episodes from 59 patients and produced HR 1.082 (0.997–1.174), as documented in `outputs/audit_v2/canonical_cox_replay.csv`. It targets within-patient risk-set comparisons and uses a different subset from the overall estimate. Differences between these models do not by themselves establish a causal within-patient effect or prove effect heterogeneity. A directly paired comparison, full-refit prediction influence, equal-patient weighting and frailty-model uncertainty remain to be completed.

A paired-population sensitivity now fits both models to those same 405 episodes, from 59 patients with at least two episodes and at least one event (388 events). The cohort-stratified HR per 0.10 density was 0.964 (patient-clustered 95% CI 0.916–1.015); the patient-stratified HR was 1.082 (0.997–1.174). Both adjust for burden. Thus, the directional difference is not explained solely by the change in included episodes. The patient-stratified model uses within-patient risk sets and estimates a different conditional association; a direct test of the difference and a causal explanation are not supplied. `PATIENT_MATCHED_COX.csv` and `patient_matched_cox.py` contain the aggregate results and code.
