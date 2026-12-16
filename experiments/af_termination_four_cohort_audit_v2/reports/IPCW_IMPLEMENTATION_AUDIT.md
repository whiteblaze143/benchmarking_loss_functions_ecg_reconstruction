# Priority 0 — IPCW Evaluation Implementation Audit & Reevaluation

## 1. Root Cause Identified
The legacy evaluator computed censoring survival $G(t)$ via `KaplanMeierFitter().fit(np.minimum(t_arr, horizon), event_observed=1 - e_arr)`, truncating post-horizon censoring events back to `horizon` while retaining `censored=1`. Every synthetic test (`10/10` passing, `max |Lifelines - FromScratch NumPy| = 1.42e-14`) confirms exact equivalence between our two independent untruncated evaluators, while moving post-horizon censoring from `2h` to `3h` leaves `1h` weights invariant (`0.0` diff vs `2.6667` legacy weight distortion).

## 2. Original vs Corrected Primary Metrics (`M17_LogisticHazard` & `M23_SurvivalPFN`)
```
             benchmark              model                 arm  macro_auroc_legacy  macro_auroc_corrected  auroc_legacy  auroc_corrected  macro_brier_std_corrected  macro_brier_norm_corrected  brier_std_corrected  brier_norm_corrected
          3Cohort_LOCO M17_LogisticHazard      A3_ConvHistory            0.654936               0.654936           NaN              NaN                   0.204420                    0.204420                  NaN                   NaN
          3Cohort_LOCO M17_LogisticHazard A5_ConvHistory_Pers            0.713661               0.713661           NaN              NaN                   0.189254                    0.189254                  NaN                   NaN
          3Cohort_LOCO M17_LogisticHazard     A6_Pers_Density            0.713849               0.713849           NaN              NaN                   0.187614                    0.187614                  NaN                   NaN
          3Cohort_LOCO    M23_SurvivalPFN      A3_ConvHistory            0.699328               0.699328           NaN              NaN                   0.201294                    0.201294                  NaN                   NaN
          3Cohort_LOCO    M23_SurvivalPFN A5_ConvHistory_Pers            0.720529               0.720529           NaN              NaN                   0.195764                    0.195764                  NaN                   NaN
          3Cohort_LOCO    M23_SurvivalPFN     A6_Pers_Density            0.723819               0.723819           NaN              NaN                   0.194074                    0.194074                  NaN                   NaN
          4Cohort_LOCO M17_LogisticHazard      A3_ConvHistory            0.693506               0.693506           NaN              NaN                   0.190646                    0.190646                  NaN                   NaN
          4Cohort_LOCO M17_LogisticHazard A5_ConvHistory_Pers            0.736897               0.736897           NaN              NaN                   0.171171                    0.171171                  NaN                   NaN
          4Cohort_LOCO M17_LogisticHazard     A6_Pers_Density            0.719830               0.719830           NaN              NaN                   0.176354                    0.176354                  NaN                   NaN
          4Cohort_LOCO    M23_SurvivalPFN      A3_ConvHistory            0.709221               0.709221           NaN              NaN                   0.184381                    0.184381                  NaN                   NaN
          4Cohort_LOCO    M23_SurvivalPFN A5_ConvHistory_Pers            0.744381               0.744381           NaN              NaN                   0.172390                    0.172390                  NaN                   NaN
          4Cohort_LOCO    M23_SurvivalPFN     A6_Pers_Density            0.741123               0.741123           NaN              NaN                   0.171412                    0.171412                  NaN                   NaN
Zenodo_External_Strict M17_LogisticHazard      A3_ConvHistory                 NaN                    NaN      0.738603         0.738603                        NaN                         NaN             0.174958              0.174958
Zenodo_External_Strict M17_LogisticHazard A5_ConvHistory_Pers                 NaN                    NaN      0.774240         0.774240                        NaN                         NaN             0.146409              0.146409
Zenodo_External_Strict M17_LogisticHazard     A6_Pers_Density                 NaN                    NaN      0.744296         0.744296                        NaN                         NaN             0.152149              0.152149
Zenodo_External_Strict    M23_SurvivalPFN      A3_ConvHistory                 NaN                    NaN      0.719706         0.719706                        NaN                         NaN             0.174109              0.174109
Zenodo_External_Strict    M23_SurvivalPFN A5_ConvHistory_Pers                 NaN                    NaN      0.805692         0.805692                        NaN                         NaN             0.146190              0.146190
Zenodo_External_Strict    M23_SurvivalPFN     A6_Pers_Density                 NaN                    NaN      0.787919         0.787919                        NaN                         NaN             0.143751              0.143751
```

## 3. Level C (1,000-Replicate Patient-Resampled Refitting Bootstrap)
```
   benchmark    bootstrap_level                model    contrast  n_attempted  n_valid  invalid_frac  delta_macro_auroc_mean     ci_lo    ci_hi  boot_prop_delta_auroc_gt0  delta_brier_std_mean  brier_ci_lo  brier_ci_hi
4Cohort_LOCO Level_C_Refit_1000 M03_RegDiscreteLogit A5_minus_A3         1000     1000           0.0                0.006037 -0.022689 0.038283                      0.655             -0.002922    -0.013545     0.006744
4Cohort_LOCO Level_C_Refit_1000 M03_RegDiscreteLogit A6_minus_A5         1000     1000           0.0               -0.011899 -0.039802 0.005515                      0.119              0.003086    -0.001904     0.010242
4Cohort_LOCO Level_C_Refit_1000 M03_RegDiscreteLogit A4_minus_A3         1000     1000           0.0               -0.010184 -0.039357 0.010999                      0.202              0.003598    -0.000906     0.010739
4Cohort_LOCO Level_C_Refit_1000   M17_LogisticHazard A5_minus_A3         1000     1000           0.0                0.039402  0.000884 0.085059                      0.977             -0.019901    -0.038500    -0.006409
4Cohort_LOCO Level_C_Refit_1000   M17_LogisticHazard A6_minus_A5         1000     1000           0.0               -0.012164 -0.039500 0.013991                      0.161              0.003243    -0.008100     0.013558
4Cohort_LOCO Level_C_Refit_1000   M17_LogisticHazard A4_minus_A3         1000     1000           0.0               -0.006569 -0.030531 0.015771                      0.283             -0.007434    -0.018156    -0.000160
```
