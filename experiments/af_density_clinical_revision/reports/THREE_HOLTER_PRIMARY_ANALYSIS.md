# Three Holter cohorts

Post-hoc methodological extension of the locked HRS analysis. All confidence intervals are exploratory and are not adjusted for multiple comparisons.

Across IRIDIA (152), LTAFDB (84), and SHDB (93), 329 patients were monitored. The locked reference has 618 eligible episodes from 201 patients and 452 density-defined episodes from 106 patients. The table distinguishes observed termination events in full follow-up from events by the 60-minute residual endpoint.

| cohort | population | episodes | patients | events | controls | censored | observed_terminations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | all_eligible | 618 | 201 | 347 | 259 | 12 | 559 |
| all | density_defined | 452 | 106 | 314 | 129 | 9 | 428 |
| IRIDIA | all_eligible | 226 | 121 | 59 | 161 | 6 | 184 |
| IRIDIA | density_defined | 80 | 37 | 35 | 42 | 3 | 73 |
| LTAFDB | all_eligible | 255 | 37 | 193 | 56 | 6 | 238 |
| LTAFDB | density_defined | 254 | 36 | 193 | 55 | 6 | 237 |
| SHDB | all_eligible | 137 | 43 | 95 | 42 | 0 | 137 |
| SHDB | density_defined | 118 | 33 | 86 | 32 | 0 | 118 |

The Cox association uses time since the landmark and full observed remaining duration, stratifies by cohort and clusters on patients. All five models use the identical 452 episodes. Density and burden HRs are per 0.10 increase. M4 and M5 add prior run count, exact prior episode duration, recency, and longest-episode share. The constant prior-AF indicator is excluded from the defined-density sample.

| model | feature | hr | lo | hi | p | loglik | partial_AIC | convergence_warning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | b10 | 1.002 | 0.968 | 1.037 | 0.923 | -1807.149 | 3616.297 | False |
| M2 | d10 | 0.954 | 0.915 | 0.995 | 0.027 | -1804.250 | 3610.500 | False |
| M3 | b10 | 0.986 | 0.948 | 1.026 | 0.478 | -1803.812 | 3611.624 | False |
| M3 | d10 | 0.946 | 0.899 | 0.996 | 0.035 | -1803.812 | 3611.624 | False |
| M4 | b10 | 0.991 | 0.954 | 1.029 | 0.635 | -1784.651 | 3579.302 | False |
| M5 | b10 | 1.000 | 0.957 | 1.044 | 0.990 | -1783.806 | 3579.612 | False |
| M5 | d10 | 1.039 | 0.964 | 1.119 | 0.313 | -1783.806 | 3579.612 | False |

The original burden-adjusted density HR (0.946) and history-adjusted HR (1.039) reproduce to numerical tolerance. The additional patient-refitting interval for M3 is 0.897–1.004, so the nominal Wald result is sensitive to the uncertainty method. The matched burden-only association is close to 1. The all-eligible burden association differs because zero-burden histories are included, as detailed in the burden report.

The following patient-cluster refits quantify density HR and penalized partial log-likelihood gains over the corresponding nested baseline. The gains describe fit in the resampled data and do not measure validation performance.

| model | valid | hr_lo | hr_hi | gain_lo | gain_hi |
| --- | --- | --- | --- | --- | --- |
| M3 | 300 | 0.897 | 1.004 | 0.027 | 11.916 |
| M5 | 300 | 0.964 | 1.146 | 0.010 | 10.356 |

Proportional hazards rank-time tests are in `holter_diagnostics.csv`. Full-follow-up density PH p-values are M2 0.521, M3 0.795, M5 0.185. The squared-term sensitivity gives burden curvature p=0.007 and density curvature p=0.096 in a model also adjusting for burden; the linear association should be read together with the observed ranges.

Figures 1–3 and the burden-matched descriptive figures accompany these results.

## Secondary prediction

P1–P6 correspond to A1–A6 in the locked benchmark. The regularized discrete-time logistic model (M03) and logistic hazard model (M17) trained only on two Holter cohorts per held-out fold using the same density-defined population. Equal-cohort means have three contributions; patient resampling within each cohort preserves the aggregation.

| model | arm | auroc | brier |
| --- | --- | --- | --- |
| M03_RegDiscreteLogit | A1_Burden | 0.436 | 0.248 |
| M03_RegDiscreteLogit | A2_Burden_Density | 0.542 | 0.238 |
| M03_RegDiscreteLogit | A3_ConvHistory | 0.626 | 0.204 |
| M03_RegDiscreteLogit | A4_ConvHistory_Density | 0.607 | 0.210 |
| M03_RegDiscreteLogit | A5_ConvHistory_Pers | 0.636 | 0.203 |
| M03_RegDiscreteLogit | A6_Pers_Density | 0.616 | 0.207 |
| M17_LogisticHazard | A1_Burden | 0.494 | 0.272 |
| M17_LogisticHazard | A2_Burden_Density | 0.520 | 0.261 |
| M17_LogisticHazard | A3_ConvHistory | 0.620 | 0.212 |
| M17_LogisticHazard | A4_ConvHistory_Density | 0.609 | 0.218 |
| M17_LogisticHazard | A5_ConvHistory_Pers | 0.675 | 0.198 |
| M17_LogisticHazard | A6_Pers_Density | 0.664 | 0.204 |

| model | contrast | metric | delta | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | A2_Burden_Density minus A1_Burden | AUROC | 0.106 | 0.004 | 0.188 | 500 |
| M03_RegDiscreteLogit | A2_Burden_Density minus A1_Burden | Brier | -0.010 | -0.017 | -0.004 | 500 |
| M03_RegDiscreteLogit | A4_ConvHistory_Density minus A3_ConvHistory | AUROC | -0.019 | -0.048 | 0.009 | 500 |
| M03_RegDiscreteLogit | A4_ConvHistory_Density minus A3_ConvHistory | Brier | 0.006 | 0.000 | 0.013 | 500 |
| M03_RegDiscreteLogit | A6_Pers_Density minus A5_ConvHistory_Pers | AUROC | -0.020 | -0.052 | 0.011 | 500 |
| M03_RegDiscreteLogit | A6_Pers_Density minus A5_ConvHistory_Pers | Brier | 0.005 | -0.002 | 0.012 | 500 |
| M17_LogisticHazard | A2_Burden_Density minus A1_Burden | AUROC | 0.026 | -0.032 | 0.086 | 500 |
| M17_LogisticHazard | A2_Burden_Density minus A1_Burden | Brier | -0.011 | -0.025 | 0.003 | 500 |
| M17_LogisticHazard | A4_ConvHistory_Density minus A3_ConvHistory | AUROC | -0.011 | -0.043 | 0.017 | 500 |
| M17_LogisticHazard | A4_ConvHistory_Density minus A3_ConvHistory | Brier | 0.006 | -0.007 | 0.019 | 500 |
| M17_LogisticHazard | A6_Pers_Density minus A5_ConvHistory_Pers | AUROC | -0.011 | -0.033 | 0.015 | 500 |
| M17_LogisticHazard | A6_Pers_Density minus A5_ConvHistory_Pers | Brier | 0.006 | -0.000 | 0.013 | 500 |

The M03 burden-only AUROC was 0.436, rising to 0.542 with density (paired Δ 0.106, 95% interval 0.004–0.188). M17 rose from 0.494 to 0.520 (Δ 0.026, −0.032 to 0.086). Adding density to conventional history or history plus prior outcomes produced no consistent improvement. The positive P2 result is specific to M03 in this matched sample, with modest absolute discrimination. Calibration intercept/slope and cohort-specific estimates in `holter_prediction.csv`; all-eligible corrected benchmark results are in the pre-existing `af_termination_four_cohort_audit_v2/results/corrected_primary_predictive_results.csv`.
