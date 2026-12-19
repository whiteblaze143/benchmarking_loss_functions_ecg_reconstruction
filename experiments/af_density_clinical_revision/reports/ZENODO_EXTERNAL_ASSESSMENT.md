# Vilnius University independent-cohort assessment

Post-hoc methodological extension of the locked HRS analysis. All confidence intervals are exploratory and are not adjusted for multiple comparisons.

The cohort has 39 monitored patients. The six-hour reference admits 116 episodes from 16 patients; density is defined for 101 episodes from 11 patients. The mapped AF annotation uses 0=non-AF and 1=AF. The same strict history and observed termination rules apply. The cohort was previously examined and is a retrospective external assessment.

| population | episodes | patients | events | controls | censored | observed_terminations |
| --- | --- | --- | --- | --- | --- | --- |
| all_eligible | 116 | 16 | 84 | 28 | 4 | 109 |
| density_defined | 101 | 11 | 82 | 16 | 3 | 98 |

| population | episodes | patients | density_defined | zero_burden | density_ceiling | w6h_burden_q1 | w6h_burden_median | w6h_burden_q3 | w6h_density_q1 | w6h_density_median | w6h_density_q3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eligible | 116 | 16 | 101 | 15 | 14 | 0.023 | 0.152 | 0.487 | 0.693 | 0.942 | 0.998 |
| density_defined | 101 | 11 | 101 | 0 | 14 | 0.061 | 0.188 | 0.558 | 0.693 | 0.942 | 0.998 |

| model | feature | hr | lo | hi | p |
| --- | --- | --- | --- | --- | --- |
| M1 | b10 | 1.028 | 0.953 | 1.108 | 0.477 |
| M3 | b10 | 1.016 | 0.935 | 1.105 | 0.705 |
| M3 | d10 | 0.882 | 0.734 | 1.061 | 0.182 |
| M5 | b10 | 1.017 | 0.929 | 1.114 | 0.709 |
| M5 | d10 | 0.964 | 0.812 | 1.143 | 0.672 |

| model | feature | episodes | patients | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| overall | d10 | 101 | 11 | 0.882 | 0.734 | 1.061 |
| history_adjusted | d10 | 101 | 11 | 0.964 | 0.812 | 1.143 |
| within_between | d10_mean | 101 | 11 | 0.638 | 0.497 | 0.819 |
| within_between | d10_within | 101 | 11 | 0.966 | 0.848 | 1.101 |
| within_between_both | d10_mean | 101 | 11 | 0.625 | 0.509 | 0.767 |
| within_between_both | d10_within | 101 | 11 | 1.083 | 1.011 | 1.161 |
| within_between_history | d10_mean | 101 | 11 | 0.661 | 0.513 | 0.851 |
| within_between_history | d10_within | 101 | 11 | 1.010 | 0.865 | 1.180 |
| within_between_both_history | d10_mean | 101 | 11 | 0.641 | 0.532 | 0.774 |
| within_between_both_history | d10_within | 101 | 11 | 1.103 | 1.025 | 1.187 |
| patient_stratified | d10 | 96 | 7 | 1.111 | 1.053 | 1.173 |
| past_reference | d10_dev | 90 | 8 | 1.001 | 0.916 | 1.095 |
| past_reference_history | d10_dev | 90 | 8 | 1.018 | 0.880 | 1.178 |

Models trained on the three original Holter cohorts only, tested on the identical 101 density-defined Zenodo episodes:

| model | arm | episodes | patients | auroc | brier | calibration_intercept | calibration_slope |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | A1_Burden | 101 | 11 | 0.498 | 0.172 | 0.952 | -0.209 |
| M03_RegDiscreteLogit | A2_Burden_Density | 101 | 11 | 0.568 | 0.168 | 0.932 | 0.464 |
| M03_RegDiscreteLogit | A3_ConvHistory | 101 | 11 | 0.569 | 0.169 | 0.930 | 0.524 |
| M03_RegDiscreteLogit | A4_ConvHistory_Density | 101 | 11 | 0.598 | 0.170 | 0.935 | 0.468 |
| M03_RegDiscreteLogit | A5_ConvHistory_Pers | 101 | 11 | 0.592 | 0.162 | 0.818 | 0.517 |
| M03_RegDiscreteLogit | A6_Pers_Density | 101 | 11 | 0.568 | 0.162 | 0.759 | 0.372 |
| M17_LogisticHazard | A1_Burden | 101 | 11 | 0.481 | 0.175 | 0.895 | -0.318 |
| M17_LogisticHazard | A2_Burden_Density | 101 | 11 | 0.581 | 0.168 | 0.814 | 0.167 |
| M17_LogisticHazard | A3_ConvHistory | 101 | 11 | 0.569 | 0.179 | 0.818 | 0.258 |
| M17_LogisticHazard | A4_ConvHistory_Density | 101 | 11 | 0.585 | 0.165 | 0.583 | 0.284 |
| M17_LogisticHazard | A5_ConvHistory_Pers | 101 | 11 | 0.602 | 0.149 | -0.029 | 0.175 |
| M17_LogisticHazard | A6_Pers_Density | 101 | 11 | 0.550 | 0.148 | -0.011 | 0.131 |

| model | contrast | metric | delta | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | A2_Burden_Density minus A1_Burden | AUROC | 0.070 | -0.080 | 0.414 | 500 |
| M03_RegDiscreteLogit | A2_Burden_Density minus A1_Burden | Brier | -0.004 | -0.035 | 0.014 | 500 |
| M03_RegDiscreteLogit | A4_ConvHistory_Density minus A3_ConvHistory | AUROC | 0.029 | -0.025 | 0.062 | 500 |
| M03_RegDiscreteLogit | A4_ConvHistory_Density minus A3_ConvHistory | Brier | 0.001 | -0.005 | 0.009 | 500 |
| M03_RegDiscreteLogit | A6_Pers_Density minus A5_ConvHistory_Pers | AUROC | -0.024 | -0.079 | 0.035 | 500 |
| M03_RegDiscreteLogit | A6_Pers_Density minus A5_ConvHistory_Pers | Brier | -0.000 | -0.005 | 0.009 | 500 |
| M17_LogisticHazard | A2_Burden_Density minus A1_Burden | AUROC | 0.100 | -0.057 | 0.462 | 500 |
| M17_LogisticHazard | A2_Burden_Density minus A1_Burden | Brier | -0.007 | -0.068 | 0.026 | 500 |
| M17_LogisticHazard | A4_ConvHistory_Density minus A3_ConvHistory | AUROC | 0.016 | -0.071 | 0.085 | 500 |
| M17_LogisticHazard | A4_ConvHistory_Density minus A3_ConvHistory | Brier | -0.014 | -0.052 | 0.002 | 500 |
| M17_LogisticHazard | A6_Pers_Density minus A5_ConvHistory_Pers | AUROC | -0.053 | -0.105 | 0.076 | 500 |
| M17_LogisticHazard | A6_Pers_Density minus A5_ConvHistory_Pers | Brier | -0.000 | -0.012 | 0.004 | 500 |

The burden-adjusted HR was 0.882 (0.734–1.061), compatible in direction with the Holter estimate; the history-adjusted HR was 0.964 (0.812–1.143), also compatible with a weak or absent independent association. Both models had positive density increments over burden alone, with intervals including zero. Both increments over conventional history were also positive in Zenodo, whereas the corresponding Holter estimates were negative. The history-plus-prior-outcomes comparisons were negative in both populations. The between-patient association was inverse (HR 0.625), and the within-patient estimate was 1.083 when both burden and density were decomposed. Only seven patients had varying density, and the three highest-frequency patients contributed 73% of episodes. The past-reference and conventional-history-adjusted within-patient estimates were close to 1. This is insufficient evidence of recurrence of the within-patient effect across patients. 

## Supplementary corrected benchmark (116 episodes, 16 patients)

The earlier all-eligible assessment used 116 episodes, including zero-burden histories, so its estimates use a different sample from the matched analysis above. SurvivalPFN is a pretrained tabular survival model, using the Holter data as its training context. Its AUROC for conventional history, history plus prior individual termination outcomes, and the latter plus density was 0.720, 0.806 and 0.788, respectively. Corrected IPCW Brier scores were 0.174, 0.146 and 0.144. The AUROC improvement from prior outcomes was +0.086 (95% patient-bootstrap interval −0.005 to 0.157). M17 gave AUROC 0.739, 0.774 and 0.744. These previously completed runs support the interpretation that prior individual outcomes may help discrimination, while the density contribution varies by metric. See [the corrected benchmark](../../af_termination_four_cohort_audit_v2/reports/HRS_2027_FINAL_RESULTS.md) and [Zenodo sensitivity table](../../af_termination_four_cohort_audit_v2/reports/ZENODO_ANNOTATION_VALIDITY_REPORT.md).
