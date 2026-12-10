# DENSITY-AF V2.2 — Final Statistical & Clinical Endpoint Closeout

- **Git Commit:** `792ef0ce`
- **Python Environment:** `3.12.3` (`lifelines==0.30.3`, `statsmodels==0.14.6`, `scipy==1.16.3`, `scikit-learn==1.8.0`, `pandas==2.3.3`, `numpy==2.3.5`)
- **Note on R:** `R` / `Rscript` is not installed on this host; all Cox PH models were reconciled using `lifelines.CoxPHFitter` exact cluster-robust sandwich covariance (`_compute_sandwich_estimator`, verified `max diff = 0.0` against `summary['se(coef)']`) plus `2,000`-replicate cohort-stratified patient-clustered bootstrap via `statsmodels.duration.hazard_regression.PHReg(..., ties="efron")`.

---

## 1. Task 1 (P0): Exact Cluster-Robust Sandwich Cox Inference & Bootstrap Reconciliation

In V2.1, `cph_J.variance_matrix_` (the non-robust model-based covariance) was mistakenly used for joint contrasts `D_B_T - D_B_R` and `D_W_T - D_W_R`. V2.2 replaces it with the exact cluster-robust sandwich covariance matrix and runs `2,000`-replicate patient-clustered bootstraps for **both** `burden_adjusted` and `conv_history_adjusted` across Models A, B, and C.

- **Methodological Distinction:** Models A & B use **fixed retrospective patient means** computed across the full observation window, whereas Model C uses a **time-varying strictly past-only historical reference** (`>=1` prior defined-density episode).

### Naive vs. Exact Sandwich vs. 2,000-Rep Bootstrap (`D_B_T - D_B_R`)
```
                      model                         reference_type            adjustment  diff_B_T_minus_R  se_diff_B_naive_v2_1  p_diff_B_naive_v2_1  se_diff_B_sandwich  p_diff_B_sandwich  se_diff_B_boot  boot_diff_B_ci95_lo  boot_diff_B_ci95_hi
      ModelA_Full_CommonRef       fixed_retrospective_patient_mean       burden_adjusted         -0.219002              0.045631             0.000002            0.054123           0.000052        0.064193            -0.342259            -0.092542
      ModelA_Full_CommonRef       fixed_retrospective_patient_mean conv_history_adjusted         -0.160974              0.058589             0.006005            0.070058           0.021578        0.081848            -0.322614            -0.009511
ModelB_MatchedObs_CommonRef       fixed_retrospective_patient_mean       burden_adjusted         -0.172997              0.046239             0.000183            0.058465           0.003087        0.069776            -0.293453            -0.022299
ModelB_MatchedObs_CommonRef       fixed_retrospective_patient_mean conv_history_adjusted         -0.122132              0.058549             0.036982            0.073609           0.097077        0.089673            -0.290111             0.064007
  ModelC_PastOnly_CommonRef time_varying_past_only_historical_mean       burden_adjusted         -0.108913              0.051266             0.033632            0.073561           0.138717        0.087901            -0.255162             0.094739
  ModelC_PastOnly_CommonRef time_varying_past_only_historical_mean conv_history_adjusted         -0.038397              0.063957             0.548263            0.088347           0.663840        0.102960            -0.219078             0.186715
```

### Complete 4-Hypothesis Primary Inference Family (Model A, `statsmodels` Holm)
```
                      hypothesis  beta_estimate  hr_or_ratio  sandwich_se  sandwich_ci95_lo  sandwich_ci95_hi  raw_sandwich_wald_p  holm_4test_adjusted_p  significant_holm_005  boot2000_ci95_lo  boot2000_ci95_hi
 1_Between_Density_Termination_T      -0.168372     0.845040     0.045430         -0.257413         -0.079330             0.000210               0.000631                  True         -0.279330         -0.079585
2_Between_Density_Reinitiation_R       0.050633     1.051937     0.054259         -0.055713          0.156980             0.350732               0.701463                 False         -0.087468          0.168260
  3_Joint_Contrast_H1B_T_minus_R      -0.219002     0.803320     0.054123         -0.325081         -0.112922             0.000052               0.000208                  True         -0.342259         -0.092542
  4_Joint_Contrast_H1W_T_minus_R       0.030827     1.031307     0.043621         -0.054668          0.116322             0.479753               0.701463                 False         -0.059490          0.118278
```

### Cluster-Bootstrap & Optimizer Diagnostics
```
                      model                         reference_type            adjustment  n_boot_requested  n_finite  n_failed  n_warnings  tied_event_times_T  tied_event_times_R  score_norm_joint  cond_num_joint
      ModelA_Full_CommonRef       fixed_retrospective_patient_mean       burden_adjusted              2000      2000         0           0                   1                  14          0.003845        7.163137
      ModelA_Full_CommonRef       fixed_retrospective_patient_mean conv_history_adjusted              2000      2000         0           0                   1                  14          0.003282       84.981131
ModelB_MatchedObs_CommonRef       fixed_retrospective_patient_mean       burden_adjusted              2000      2000         0           0                   1                  14          0.003436        6.932391
ModelB_MatchedObs_CommonRef       fixed_retrospective_patient_mean conv_history_adjusted              2000      2000         0           0                   1                  14          0.003012       82.053915
  ModelC_PastOnly_CommonRef time_varying_past_only_historical_mean       burden_adjusted              2000      2000         0           0                   1                  14          0.019412        6.599656
  ModelC_PastOnly_CommonRef time_varying_past_only_historical_mean conv_history_adjusted              2000      2000         0           0                   1                  14          0.002260       83.504819
```

---

## 2. Task 2: Fixed-Grid 12h Prediction Error Decomposition (`N = 326` Independent Patients)

Decomposing the `326`-patient fixed-grid LOCO prediction (`164` zero-AF, `34` continuous-AF, `128` defined-density) shows that `1_Burden_CarryForward` outperforms Ridge regression **both** overall (`53.09` vs `85.33 min` MAE) and inside the `128`-patient `State_DefinedDensity` subset (`89.35` vs `122.66 min` MAE, `Δ = -33.31 min`, 95% CI `[-47.87, -20.07]`), because Ridge shrinks extreme `0%`/`100%` and high-burden trajectories toward the training mean (`mean signed error = -28.84 min` in `State_DefinedDensity`). Adding Charitos density (`123.66 min`) or Butkuvienė aggregation (`122.99 min`) yields no improvement.

```
                 stratum  n_patients                    model    mae_min   rmse_min  mean_signed_error_min  delta_mae_vs_conv_history  ci95_delta_mae_lo  ci95_delta_mae_hi
All_Patients_MacroCohort         326    1_Burden_CarryForward  53.089914 101.316871              -8.507806                 -32.243447         -39.714648         -25.143806
All_Patients_MacroCohort         326 2_Burden_Plus_Indicators  81.018862 106.143027             -10.820069                  -4.314499          -7.501081          -1.077020
All_Patients_MacroCohort         326           3_Conv_History  85.333361 114.619396             -20.967938                   0.000000           0.000000           0.000000
All_Patients_MacroCohort         326     4_Conv_Plus_Charitos  86.192893 115.702583             -21.957913                   0.859532           0.404848           1.337155
All_Patients_MacroCohort         326   5_Conv_Plus_Butkuviene  85.948530 115.531434             -21.776953                   0.615168           0.211510           1.041366
            State_ZeroAF         164    1_Burden_CarryForward  33.829075  81.899307             -33.829075                 -15.556327         -19.236409         -11.532138
            State_ZeroAF         164 2_Burden_Plus_Indicators  49.640709  75.117733              -2.055545                   0.255307           0.184501           0.322635
            State_ZeroAF         164           3_Conv_History  49.385402  75.149987              -2.451857                   0.000000           0.000000           0.000000
            State_ZeroAF         164     4_Conv_Plus_Charitos  49.987237  75.079147              -1.454513                   0.601834           0.452620           0.745549
            State_ZeroAF         164   5_Conv_Plus_Butkuviene  50.140402  75.060121              -1.185035                   0.755000           0.572498           0.930255
      State_ContinuousAF          34    1_Burden_CarryForward  44.135576  99.404871              44.135576                 -55.132584         -73.658354         -36.468102
      State_ContinuousAF          34 2_Burden_Plus_Indicators  99.377204 115.995572             -26.682214                   0.109044          -0.013277           0.223714
      State_ContinuousAF          34           3_Conv_History  99.268160 115.776853             -26.809433                   0.000000           0.000000           0.000000
      State_ContinuousAF          34     4_Conv_Plus_Charitos  99.284919 115.764865             -26.897818                   0.016760          -0.025108           0.052631
      State_ContinuousAF          34   5_Conv_Plus_Butkuviene  99.317121 115.841144             -26.819665                   0.048962           0.022768           0.073449
    State_DefinedDensity         128    1_Burden_CarryForward  89.354833 131.832474               6.900279                 -33.305735         -47.865986         -20.065223
    State_DefinedDensity         128 2_Burden_Plus_Indicators 114.487484 135.512700              -7.883947                  -8.173085         -14.601265          -2.296325
    State_DefinedDensity         128           3_Conv_History 122.660568 149.791095             -28.841085                   0.000000           0.000000           0.000000
    State_DefinedDensity         128     4_Conv_Plus_Charitos 123.656727 151.760886             -32.540928                   0.996158          -0.141340           2.120541
    State_DefinedDensity         128   5_Conv_Plus_Butkuviene 122.993227 151.492045             -32.452289                   0.332659          -0.773420           1.477257
```

---

## 3. Task 3: Corrected 60-min Durable Recovery & KM Reinitiation (No 6h Follow-Up Gate)

Reconstructing 60-min post-offset recovery directly from `rhythm_intervals.parquet` and `runs_g0.parquet` without requiring `complete_6h` expands the early-termination cohort from `228` episodes (`67` pts) to **`344` episodes (`87` pts)**: `51` Success, `282` Failure, `11` Indeterminate (`42.8%` equal-patient durable non-AF excluding indeterminate; `22.3%` confirmed sinus in SHDB+LTAFDB; patient-weighted KM median reinitiation `8.79 min`, `10.8%` censored, `55.3%` KM 60-min reinitiation probability).

```
                     subset  n_ep  n_pt  nonaf_60m_success  nonaf_60m_failure  nonaf_60m_indeterminate  p_durable_nonaf_60m_eqpt_excl_ind  p_durable_sinus_60m_eqpt_excl_ind  censoring_rate  km_median_reinit_min  km_reinit_prob_60m
   All_EarlyTerm_Harmonized   344    87                 51                282                       11                           0.428213                           0.222500        0.107558                  8.79            0.553324
          All_EarlyTerm_Raw   344    87                 51                282                       11                           0.428213                           0.222500        0.107558                  8.79            0.553312
 Complete6h_Only_Harmonized   228    67                 40                188                        0                           0.425871                           0.236585        0.078947                  4.97            0.574129
IRIDIA_EarlyTerm_Harmonized    59    35                 36                 19                        4                           0.729798                                NaN        0.355932                248.05            0.255979
  SHDB_EarlyTerm_Harmonized    95    26                 12                 76                        7                           0.380208                           0.380208        0.147368                  3.16            0.602317
LTAFDB_EarlyTerm_Harmonized   190    26                  3                187                        0                           0.089744                           0.076923        0.010526                  0.35            0.910256
```

---

## 4. Task 4: Paired Opportunity Contrasts (`N = 268` Identical-Support Episodes, `68` Patients)

On the percentage-point (`pp`) scale, `A_post_60_pct - Y_R_pct` is **`+6.50 pp`** (95% CI `[+2.84, +8.56]`, `p = 9.15e-8`) episode-weighted and **`+3.13 pp`** (CI `[+0.79, +5.63]`, `p = 0.0059`) equal-patient-weighted, confirming that fixed-window post-offset AF occupancy does not reproduce the negative between-patient association seen in the 6h landmark-bounded recurrent exposure `Y_R_pct`.

```
             outcome             adjustment              weighting  beta_D_B  boot_B_ci95_lo  boot_B_ci95_hi  p_B_cluster  beta_D_W  boot_W_ci95_lo  boot_W_ci95_hi  p_W_cluster
 diff_60_minus_YR_pp            burden_only       episode_weighted  6.497175        2.836044        8.563280 9.151506e-08  1.434206       -0.794623        3.330781     0.172784
 diff_60_minus_YR_pp            burden_only equal_patient_weighted  3.130540        0.790768        5.629129 5.948850e-03  1.069425       -1.017985        2.978855     0.324266
 diff_60_minus_YR_pp plus_log_just_term_dur       episode_weighted  5.664029        1.760566        7.740338 2.268643e-05  1.498530       -0.418345        3.152822     0.108688
 diff_60_minus_YR_pp plus_log_just_term_dur equal_patient_weighted  2.955987        0.591886        5.419721 7.137043e-03  1.090102       -0.991663        3.199175     0.302764
diff_360_minus_YR_pp            burden_only       episode_weighted  1.582937        0.281029        3.227584 2.252694e-02  0.387975       -0.619313        1.700873     0.480890
diff_360_minus_YR_pp            burden_only equal_patient_weighted  0.635059       -0.306094        1.851467 2.150155e-01  1.130789       -0.023388        2.612409     0.082133
diff_360_minus_YR_pp plus_log_just_term_dur       episode_weighted  0.203050       -0.674791        1.328479 6.505119e-01  0.494512       -0.227454        1.522610     0.245274
diff_360_minus_YR_pp plus_log_just_term_dur equal_patient_weighted -0.013787       -1.431548        1.022041 9.802398e-01  1.207646        0.109350        2.354017     0.033305
```

---

## 5. Reporting Corrections Applied

1. **Poisson vs. Negative Binomial:** Both Poisson and Negative Binomial (`alpha = 1.0` fixed dispersion, not estimated) are reported in `experiments/density_af_transition_dynamics_v2_1/harmonized_transition_rates_v2_1.csv`; no dispersion-estimation claim is made.
2. **State Conservation:** Exact state-time conservation (`AF + nonAF = 21,600 s`) holds only for interval durations inside complete windows, not as a conservation identity on transition event counts across different harmonization rules.
3. **SHDB Structural Context:** `Echo_LAD` associates with cumulative AF burden (`+1.318 pp/mm`, `p = 0.0072` in `n = 92` overall; `+1.235 pp/mm`, `p = 0.0292` in `n = 72` AF-positive, attenuating to `p = 0.1030` excluding top-3 Cook's distance patients; `p = 0.6344` in `n = 31` defined-density), not with a density-specific phenotype.
4. **Central Figure Units & Uncertainty:** `TRANSITION_DYNAMICS_V2_2_SUMMARY.{png,pdf,svg}` displays exact cluster-robust sandwich 95% CIs in Panel A, percentage-point (`pp`) labels and paired contrasts in Panel B, and corrected `N=344` 60-min durable recovery in Panel C.
