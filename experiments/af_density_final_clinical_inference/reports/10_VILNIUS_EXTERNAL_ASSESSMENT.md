# Vilnius independent-cohort assessment

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

The independent cohort was previously examined and is retrospective external assessment. AF_annotation 0 = non-AF and 1 = AF. Cessation of annotated AF is the endpoint; annotation timing, signal quality, rhythm taxonomy and intervention information remain distinct. The 39 monitored patients correspond one-to-one to workbook patient IDs and 39 ECG filenames. Age, sex and other variables were audited by monitored, eligible and density-defined populations; free text medications remain private. Separate age and sex sensitivity models avoid a large clinical model with 11 patients.

| population | model | episodes | patients | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| zenodo | burden | 101 | 11 | 0.8821 | 0.7335 | 1.061 |
| zenodo | history | 101 | 11 | 0.9638 | 0.8123 | 1.143 |
| zenodo | age_sensitivity | 101 | 11 | 0.8734 | 0.7237 | 1.054 |
| zenodo | sex_sensitivity | 101 | 11 | 0.8859 | 0.7385 | 1.063 |
| pooled_sensitivity | burden | 553 | 117 | 0.9386 | 0.8924 | 0.9872 |
| pooled_sensitivity | history | 553 | 117 | 1.022 | 0.957 | 1.092 |

The direction of the burden-adjusted relationship matches Holter but uncertainty is substantial. The history-adjusted association is closer to one. The three largest patient contributors supply 73% of defined episodes, so external precision cannot be inferred from episode count alone. The descriptive pooled sensitivity is consistent with earlier results.

| analysis | episodes | patients | hr | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| drop_top_1 | 56 | 10 | 0.7346 | 0.6486 | 0.8321 | — |
| drop_top_2 | 39 | 9 | 0.8006 | 0.6247 | 1.026 | — |
| equal_patient_weight | 101 | 11 | 0.7657 | 0.6255 | 0.9372 | — |
| leave_one_patient_out_min | — | — | 0.7346 | — | — | 11 |
| leave_one_patient_out_max | — | — | 0.9613 | — | — | 11 |

[Clinical metadata summaries](../results/vilnius_clinical_metadata.csv), [absolute probability results](../results/zenodo_paired_probability_contrasts.csv) and [longer-window report](06_FINAL_TEMPORAL_SCALE_AUDIT.md).
