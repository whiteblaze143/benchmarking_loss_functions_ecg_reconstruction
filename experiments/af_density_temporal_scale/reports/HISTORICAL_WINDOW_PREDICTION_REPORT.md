# Historical-window prediction

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

M03 is regularized discrete logistic survival regression; M17 is a neural logistic-hazard model. A5 uses conventional AF history and prior termination outcomes. A6 adds density. Both arms are evaluated on exactly the same density-defined episodes. ΔAUROC is A6 minus A5; the fixed-prediction intervals resample patients and recompute censoring weights, but do not refit the models. A pooled AUROC weights cohorts by their events and controls and is not the equal-cohort macro-average.

| W_min | model | n_episodes | n_patients | n_events_H | auroc_ipcw | macro_auroc_four_cohorts | patient_weighted_auroc | delta_auc_A6_minus_A5 | delta_auc_ci_lo | delta_auc_ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | M03_RegDiscreteLogit | 633 | 108 | 474 | 0.690 | 0.668 | 0.683 | 0.003 | -0.006 | 0.011 |
| 30 | M17_LogisticHazard | 633 | 108 | 474 | 0.642 | 0.651 | 0.646 | -0.044 | -0.065 | -0.023 |
| 60 | M03_RegDiscreteLogit | 633 | 116 | 468 | 0.702 | 0.684 | 0.651 | -0.001 | -0.005 | 0.005 |
| 60 | M17_LogisticHazard | 633 | 116 | 468 | 0.663 | 0.651 | 0.645 | -0.041 | -0.064 | -0.021 |
| 120 | M03_RegDiscreteLogit | 637 | 116 | 468 | 0.703 | 0.671 | 0.635 | 0.001 | -0.006 | 0.008 |
| 120 | M17_LogisticHazard | 637 | 116 | 468 | 0.659 | 0.638 | 0.634 | -0.022 | -0.040 | -0.003 |
| 180 | M03_RegDiscreteLogit | 615 | 115 | 451 | 0.690 | 0.644 | 0.648 | -0.007 | -0.017 | -0.001 |
| 180 | M17_LogisticHazard | 615 | 115 | 451 | 0.678 | 0.633 | 0.640 | -0.012 | -0.036 | 0.009 |
| 360 | M03_RegDiscreteLogit | 553 | 117 | 396 | 0.678 | 0.610 | 0.603 | -0.012 | -0.027 | 0.002 |
| 360 | M17_LogisticHazard | 553 | 117 | 396 | 0.718 | 0.638 | 0.667 | -0.003 | -0.028 | 0.024 |
| 720 | M03_RegDiscreteLogit | 395 | 103 | 268 | 0.730 | 0.661 | 0.669 | -0.008 | -0.019 | 0.006 |
| 720 | M17_LogisticHazard | 395 | 103 | 268 | 0.749 | 0.685 | 0.708 | -0.009 | -0.038 | 0.020 |
| 1440 | M03_RegDiscreteLogit | 87 | 27 | 42 | 0.523 | — | 0.523 | 0.028 | -0.020 | 0.082 |
| 1440 | M17_LogisticHazard | 87 | 27 | 42 | 0.307 | — | 0.310 | 0.022 | -0.009 | 0.073 |
| 2880 | M03_RegDiscreteLogit | 29 | 19 | 8 | 0.518 | — | 0.442 | -0.006 | -0.037 | 0.000 |
| 2880 | M17_LogisticHazard | 29 | 19 | 8 | 0.476 | — | 0.408 | 0.042 | -0.055 | 0.150 |

Brier score compares predicted probabilities with outcomes; a negative change favors adding density. These patient-bootstrap intervals also condition on the fitted predictions.

| W_min | model | delta_brier_A6_minus_A5 | delta_brier_ci_lo | delta_brier_ci_hi |
| --- | --- | --- | --- | --- |
| 30 | M03_RegDiscreteLogit | -0.000 | -0.001 | 0.001 |
| 30 | M17_LogisticHazard | 0.007 | 0.002 | 0.012 |
| 60 | M03_RegDiscreteLogit | 0.000 | -0.001 | 0.001 |
| 60 | M17_LogisticHazard | 0.007 | 0.003 | 0.012 |
| 120 | M03_RegDiscreteLogit | -0.000 | -0.001 | 0.001 |
| 120 | M17_LogisticHazard | 0.004 | -0.001 | 0.010 |
| 180 | M03_RegDiscreteLogit | 0.001 | 0.000 | 0.003 |
| 180 | M17_LogisticHazard | 0.002 | -0.004 | 0.009 |
| 360 | M03_RegDiscreteLogit | 0.003 | 0.000 | 0.006 |
| 360 | M17_LogisticHazard | 0.002 | -0.007 | 0.009 |
| 720 | M03_RegDiscreteLogit | 0.004 | 0.000 | 0.008 |
| 720 | M17_LogisticHazard | 0.003 | -0.005 | 0.012 |
| 1440 | M03_RegDiscreteLogit | -0.008 | -0.027 | 0.013 |
| 1440 | M17_LogisticHazard | -0.038 | -0.064 | -0.015 |
| 2880 | M03_RegDiscreteLogit | -0.000 | -0.001 | 0.000 |
| 2880 | M17_LogisticHazard | -0.013 | -0.036 | 0.011 |

`matched_window_prediction.csv` contains matched pairwise and common 1/2/3/6/12-hour populations, burden-only and conventional-history arms, and comparisons with the 6-hour conventional baseline held fixed while alternative burden and density are added. `three_holter_window_validation.csv` reports each original Holter cohort held out after training on the other two, plus Zenodo held out after training on all three. Paired AUROC and Brier intervals for these held-out comparisons are in `three_holter_paired_uncertainty.csv`; their bootstraps hold predictions fixed and resample patients within each cohort. Per-cohort calibration intercepts and slopes are in `heldout_cohort_calibration.csv`. The four-cohort model additionally uses exploratory leave-one-cohort-out evaluation. The alternative horizon at 24 hours has zero observed controls in the strict density-defined set, so AUROC is unsupported.

At the 6-hour reference window, the three-Holter equal-cohort macro AUROC is:

| model | arm | n_episodes | n_patients | n_valid_cohorts | macro_auroc_three_holter | macro_brier_three_holter |
| --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | A5_ConvHistory_Pers | 452 | 106 | 3 | 0.636 | 0.203 |
| M03_RegDiscreteLogit | A6_Pers_Density | 452 | 106 | 3 | 0.616 | 0.207 |
| M17_LogisticHazard | A5_ConvHistory_Pers | 452 | 106 | 3 | 0.673 | 0.199 |
| M17_LogisticHazard | A6_Pers_Density | 452 | 106 | 3 | 0.664 | 0.204 |

The matched A6-minus-A5 changes at six hours, with patient-bootstrap intervals on fixed predictions, are:

| model | population | n_episodes | n_patients | delta_auc | auc_ci_lo | auc_ci_hi | delta_brier | brier_ci_lo | brier_ci_hi | n_boot_valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | three_holter_macro | 452 | 106 | -0.020 | -0.051 | 0.011 | 0.005 | -0.003 | 0.012 | 500 |
| M03_RegDiscreteLogit | heldout_ZENODO | 101 | 11 | -0.024 | -0.091 | 0.035 | -0.000 | -0.005 | 0.008 | 500 |
| M17_LogisticHazard | three_holter_macro | 452 | 106 | -0.009 | -0.033 | 0.014 | 0.005 | -0.001 | 0.013 | 500 |
| M17_LogisticHazard | heldout_ZENODO | 101 | 11 | -0.050 | -0.112 | 0.073 | -0.000 | -0.015 | 0.004 | 500 |

For context, the six-hour density-augmented models have the following held-out calibration estimates. Values are exploratory and can be unstable in small cohorts.

| model | heldout_cohort | n_episodes | n_patients | calibration_intercept | calibration_slope | status |
| --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | IRIDIA | 80 | 37 | -0.151 | 0.518 | fit |
| M03_RegDiscreteLogit | LTAFDB | 254 | 36 | -0.298 | 0.276 | fit |
| M03_RegDiscreteLogit | SHDB | 118 | 33 | 0.275 | 0.443 | fit |
| M03_RegDiscreteLogit | ZENODO | 101 | 11 | 0.759 | 0.372 | fit |
| M17_LogisticHazard | IRIDIA | 80 | 37 | -0.220 | 0.354 | fit |
| M17_LogisticHazard | LTAFDB | 254 | 36 | 0.104 | 0.483 | fit |
| M17_LogisticHazard | SHDB | 118 | 33 | 0.057 | 0.534 | fit |
| M17_LogisticHazard | ZENODO | 101 | 11 | -0.009 | 0.139 | fit |

Patient-bootstrap intervals with model refitting on matched 1h/3h versus 6h comparisons are below. The difference compares the AUROC gain from adding density at the alternative window with the gain at 6h. These intervals address training variability as well as patient resampling. Only 100 draws were used, so interval endpoints are approximate.

| W_min | model | n_episodes | n_patients | n_boot_valid | delta_difference_median | delta_difference_ci_lo | delta_difference_ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | M03_RegDiscreteLogit | 503 | 100 | 100 | 0.019 | -0.019 | 0.064 |
| 60 | M17_LogisticHazard | 503 | 100 | 100 | -0.009 | -0.074 | 0.027 |
| 180 | M03_RegDiscreteLogit | 531 | 107 | 100 | 0.009 | -0.023 | 0.060 |
| 180 | M17_LogisticHazard | 531 | 107 | 100 | 0.006 | -0.029 | 0.040 |

The analogous 48h-versus-6h Zenodo-only patient-grouped refitting comparison follows. It uses 121 episodes from 13 patients and 100 draws.

| model | n_episodes | n_patients | n_boot_valid | delta_difference_median | delta_difference_ci_lo | delta_difference_ci_hi |
| --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | 121 | 13 | 100 | 0.054 | -0.052 | 0.163 |
| M17_LogisticHazard | 121 | 13 | 100 | 0.071 | -0.021 | 0.205 |
