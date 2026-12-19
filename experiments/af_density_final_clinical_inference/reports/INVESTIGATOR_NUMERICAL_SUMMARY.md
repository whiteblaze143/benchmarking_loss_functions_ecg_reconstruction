# Clinical results for investigators

The primary analysis includes 452 density-defined episodes from 106 patients in the three Holter cohorts. The Vilnius assessment includes 101 density-defined episodes from 11 patients. Density is measured over six hours before onset. Episodes enter follow-up after six minutes of observed AF. The endpoint is transition to annotated non-AF. Unknown rhythm or the recording boundary censors follow-up. All new analyses are post-hoc exploratory.

## Cohort flow

| cohort | recordings | monitored_patients | monitoring_hours | six_hours_known | eligible_patients | density_defined | defined_patients | terminated | censored_unknown | censored_boundary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IRIDIA | 167 | 152 | 6690 | 226 | 121 | 80 | 37 | 184 | 0 | 42 |
| LTAFDB | 84 | 84 | 1961 | 255 | 37 | 254 | 36 | 238 | 0 | 17 |
| SHDB | 98 | 93 | 2331 | 137 | 43 | 118 | 33 | 137 | 0 | 0 |
| ZENODO | 39 | 39 | 6404 | 116 | 16 | 101 | 11 | 109 | 7 | 0 |


## Paired absolute probability differences

Density 0.90 minus 0.50, in percentage points, from full-follow-up Cox models. The 54- and 60-minute residual horizons correspond to minute 60 and minute 66 from onset. Both models use patient-resampled uncertainty.

| population | model | horizon_sec | estimate | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| holter | M3 | 3240 | -7.663 | -14.41 | 0.4272 | 5000 |
| holter | M3 | 3600 | -7.606 | -14.35 | 0.4259 | 5000 |
| holter | M5 | 3240 | 4.735 | -3.961 | 13.37 | 5000 |
| holter | M5 | 3600 | 4.684 | -3.905 | 13.25 | 5000 |
| zenodo | M3 | 3240 | -13.03 | -31.82 | 4.19 | 5000 |
| zenodo | M3 | 3600 | -12.59 | -31.82 | 4.068 | 5000 |
| zenodo | M5 | 3240 | -4.056 | -25.26 | 17.57 | 5000 |
| zenodo | M5 | 3600 | -3.947 | -25.26 | 17.44 | 5000 |


## Progressive Holter associations

Density hazard ratios per 0.10. Confidence limits labeled lo and hi use patient-clustered variance; bootstrap limits are from full patient refits.

| model | variables | episodes | patients | hr | lo | hi | boot_lo | boot_hi | valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | d10 | 452 | 106 | 0.9539 | 0.9147 | 0.9948 | 0.9172 | 0.9997 | 2000 |
| B | d10 + b10 | 452 | 106 | 0.9463 | 0.899 | 0.996 | 0.9015 | 1.003 | 2000 |
| C | d10 + b10 + w6h_log_runs | 452 | 106 | 1.027 | 0.972 | 1.086 | 0.9781 | 1.098 | 2000 |
| D | d10 + b10 + log_exact_last_dur | 452 | 106 | 0.9607 | 0.9128 | 1.011 | 0.9155 | 1.019 | 2000 |
| E | d10 + b10 + w6h_log_recency | 452 | 106 | 0.9441 | 0.8964 | 0.9944 | 0.899 | 1.001 | 2000 |
| F | d10 + b10 + w6h_longest_share_fill | 452 | 106 | 1.034 | 0.9553 | 1.119 | 0.9593 | 1.126 | 2000 |
| G | d10 + b10 + log_exact_last_dur + w6h_log_recency | 452 | 106 | 0.959 | 0.9109 | 1.01 | 0.9132 | 1.018 | 2000 |
| H | d10 + b10 + w6h_log_runs + log_exact_last_dur + w6h_log_recency | 452 | 106 | 1.024 | 0.9688 | 1.082 | 0.9759 | 1.096 | 2000 |
| I | d10 + b10 + w6h_log_runs + log_exact_last_dur + w6h_log_recency + w6h_longest_share_fill | 452 | 106 | 1.039 | 0.9645 | 1.119 | 0.9722 | 1.131 | 2000 |
| J | d10 + b10 + w6h_log_runs + log_exact_last_dur + w6h_log_recency + w6h_longest_share_fill + prior_count_log + prior_resolved_rate + prior_history_known | 452 | 106 | 1.055 | 0.9808 | 1.135 | 0.9857 | 1.147 | 2000 |


## Vilnius and pooled sensitivity

Hazard ratios per 0.10 increase in density, with patient-clustered confidence intervals. Pooled results are a sensitivity analysis.

| population | model | episodes | patients | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| zenodo | burden | 101 | 11 | 0.8821 | 0.7335 | 1.061 |
| zenodo | history | 101 | 11 | 0.9638 | 0.8123 | 1.143 |
| zenodo | age_sensitivity | 101 | 11 | 0.8734 | 0.7237 | 1.054 |
| zenodo | sex_sensitivity | 101 | 11 | 0.8859 | 0.7385 | 1.063 |
| pooled_sensitivity | burden | 553 | 117 | 0.9386 | 0.8924 | 0.9872 |
| pooled_sensitivity | history | 553 | 117 | 1.022 | 0.957 | 1.092 |


## Matched Vilnius six- versus 24-hour history

The separate comparison is the difference between coefficients estimated in two models. The joint comparison estimates coefficients with both densities in one model.

| model | comparison | episodes | patients | alt_hr | ref_hr | coefficient_difference | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | separate | 138 | 13 | 0.8833 | 0.9059 | -0.02524 | -0.2301 | 0.113 | 2000 |
| M3 | joint | 138 | 13 | 0.839 | 0.938 | -0.1115 | -0.3417 | 0.01051 | 2000 |
| M5 | separate | 138 | 13 | 0.9027 | 0.9309 | -0.03076 | -0.3099 | 0.06819 | 2000 |
| M5 | joint | 138 | 13 | 0.8375 | 0.9569 | -0.1333 | -0.4392 | -0.0482 | 2000 |


## Full-refit predictive contrasts

AUROC changes for density-defined samples. Holter estimates are equal-cohort means. Vilnius models were trained on Holter.

| validation | model | contrast | delta | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| Holter_LOCO | M03_RegDiscreteLogit | P2_minus_P1 | 0.1064 | -0.07616 | 0.1783 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | P4_minus_P3 | -0.01915 | -0.08536 | 0.01274 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | P6_minus_P5 | -0.02035 | -0.06648 | 0.02109 | 1000 |
| Holter_LOCO | M03_RegDiscreteLogit | P5_minus_P3 | 0.009473 | -0.06359 | 0.07016 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | P2_minus_P1 | 0.06957 | -0.1375 | 0.4308 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | P4_minus_P3 | 0.02907 | -0.0875 | 0.07144 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | P6_minus_P5 | -0.0241 | -0.1043 | 0.04814 | 1000 |
| Vilnius_external | M03_RegDiscreteLogit | P5_minus_P3 | 0.0227 | -0.1256 | 0.127 | 1000 |
| Holter_LOCO | M17_LogisticHazard | P2_minus_P1 | 0.02619 | -0.0866 | 0.08407 | 1000 |
| Holter_LOCO | M17_LogisticHazard | P4_minus_P3 | -0.01115 | -0.07815 | 0.02465 | 1000 |
| Holter_LOCO | M17_LogisticHazard | P6_minus_P5 | -0.01099 | -0.05055 | 0.02763 | 1000 |
| Holter_LOCO | M17_LogisticHazard | P5_minus_P3 | 0.05464 | -0.01454 | 0.1177 | 1000 |
| Vilnius_external | M17_LogisticHazard | P2_minus_P1 | 0.09995 | -0.05088 | 0.4866 | 1000 |
| Vilnius_external | M17_LogisticHazard | P4_minus_P3 | 0.01646 | -0.04947 | 0.1006 | 1000 |
| Vilnius_external | M17_LogisticHazard | P6_minus_P5 | -0.05269 | -0.1031 | 0.07384 | 1000 |
| Vilnius_external | M17_LogisticHazard | P5_minus_P3 | 0.03348 | -0.2536 | 0.2982 | 1000 |


## Interpretation

The estimated 7.6-percentage-point difference across density 0.50 and 0.90 includes zero in its 95% interval. Observed feature support is limited, and the inverse association is attenuated with conventional episode history and in the multiple-run sensitivity. The Vilnius sample has only 11 density-defined patients, and longer windows have not been shown to improve predictive performance. More detailed tables, diagnostic figures and source provenance are linked from the [evidence matrix](FINAL_AF_DENSITY_EVIDENCE_MATRIX.md).
