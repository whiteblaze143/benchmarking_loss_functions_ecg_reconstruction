# Study B — Fixed Baseline Patient-Level Density Report

Baseline AF burden, canonical density, and prior episode history are measured strictly inside `[rec_start, rec_start + B_base]` (`B_base` = 24h, 48h, 72h), predicting annotated AF-to-non-AF termination of strictly subsequent newly initiated episodes (`> rec_start + B_base`) with zero future leakage. Separate from the blinded `DENSITY-AF-LONG` future-burden protocol.

```
 baseline_hr   coverage_regime                          model      status  n_episodes  n_patients  n_events  hr_density    ci_lo    ci_hi        p_cox  cv_auroc  cv_brier_std                              validation_scheme
          24 95pct_ChronoNonAF             1_BaseDensity_Only          OK         162          31       143    0.804440 0.705507 0.917247 1.153556e-03  0.345188      0.287680 INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL
          24 95pct_ChronoNonAF   2_BaseDensity_Adj_BaseBurden          OK         162          31       143    0.831638 0.694356 0.996062 4.519132e-02  0.580115      0.239003 INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL
          24 95pct_ChronoNonAF     3_BaseDensity_Adj_BaseConv          OK         162          31       143    1.001988 0.861650 1.165184 9.794193e-01  0.685342      0.254534 INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL
          24 95pct_ChronoNonAF 4_BaseDensity_Adj_BaseTermRate          OK         162          31       143    0.868217 0.737577 1.021995 8.941364e-02  0.645879      0.240814 INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL
          24 95pct_ChronoNonAF  5_RollingDensity_SameEpisodes          OK         150          24       135    0.892668 0.779263 1.022577 1.014374e-01  0.618083      0.224179 INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL
          24     100pct_Strict                            ALL NO_EPISODES           0           0         0         NaN      NaN      NaN          NaN       NaN           NaN                                           NONE
          48 95pct_ChronoNonAF             1_BaseDensity_Only          OK         126          26       104    0.848950 0.738835 0.975478 2.087271e-02  0.650804      0.232415                               LOCO_MultiCohort
          48 95pct_ChronoNonAF   2_BaseDensity_Adj_BaseBurden          OK         126          26       104    0.882047 0.777988 1.000023 5.003805e-02  0.760765      0.181018                               LOCO_MultiCohort
          48 95pct_ChronoNonAF     3_BaseDensity_Adj_BaseConv          OK         126          26       104    0.835627 0.732521 0.953247 7.525927e-03  0.783062      0.182465                               LOCO_MultiCohort
          48 95pct_ChronoNonAF 4_BaseDensity_Adj_BaseTermRate          OK         126          26       104    0.703033 0.583206 0.847479 2.191866e-04  0.788780      0.164984                               LOCO_MultiCohort
          48 95pct_ChronoNonAF  5_RollingDensity_SameEpisodes          OK         124          25       104    0.909559 0.811076 1.019999 1.049484e-01  0.738478      0.195299                               LOCO_MultiCohort
          48     100pct_Strict                            ALL NO_EPISODES           0           0         0         NaN      NaN      NaN          NaN       NaN           NaN                                           NONE
          72 95pct_ChronoNonAF             1_BaseDensity_Only          OK          90          20        68    0.871073 0.742655 1.021696 8.984238e-02  0.491131      0.272755                               LOCO_MultiCohort
          72 95pct_ChronoNonAF   2_BaseDensity_Adj_BaseBurden          OK          90          20        68    0.831457 0.714836 0.967104 1.667438e-02  0.704352      0.228179                               LOCO_MultiCohort
          72 95pct_ChronoNonAF     3_BaseDensity_Adj_BaseConv          OK          90          20        68    0.818147 0.736730 0.908563 1.747159e-04  0.739835      0.188176                               LOCO_MultiCohort
          72 95pct_ChronoNonAF 4_BaseDensity_Adj_BaseTermRate          OK          90          20        68    0.811984 0.748908 0.880373 4.460965e-07  0.789283      0.168345                               LOCO_MultiCohort
          72 95pct_ChronoNonAF  5_RollingDensity_SameEpisodes          OK          90          20        68    0.848229 0.723298 0.994738 4.287760e-02  0.636734      0.240229                               LOCO_MultiCohort
          72     100pct_Strict                            ALL NO_EPISODES           0           0         0         NaN      NaN      NaN          NaN       NaN           NaN                                           NONE
```
