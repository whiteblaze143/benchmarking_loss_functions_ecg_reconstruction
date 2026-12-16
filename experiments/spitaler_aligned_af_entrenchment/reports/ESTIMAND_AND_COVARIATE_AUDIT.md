# Estimand & Covariate Completeness, Collinearity, and Density Saturation Audit

## 1. Post-Hoc Exploratory Estimands
- **Analysis A (Overall Density Prognosis):** Cohort-stratified `d10 + b10`.
- **Analysis B (Within vs Between Patient Phenotype):** 4-variable extended Mundlak decomposition + patient-stratified Cox.
- **Analysis C (Exposure–Recovery Persistence):** `log1p(PrevDur_complete)` $\times$ `log1p(Recency_confirmed)` adjusted for `w6h_burden`.
- **Analysis D (Duration Dependence):** Left-truncated (`entry = 360s` and `0s`) Weibull, Shared-Frailty Weibull, Flexible Spline, and Log-Normal on elapsed AF duration.

## 2. Density Saturation & Collinearity (`4Cohort_Pooled`, `n = 553`)
```
                  var1  n_complete  vif_var1  pct_density_single_run_eq1  pct_density_eq1
            w6h_burden         553  2.042396                   14.285714        14.466546
           w6h_density         553  2.551465                   14.285714        14.466546
          w6h_log_runs         553  4.111367                   14.285714        14.466546
w6h_longest_share_fill         553  4.210525                   14.285714        14.466546
      log_prev_dur_any         553  1.435083                   14.285714        14.466546
          log_rec_full         553  1.562428                   14.285714        14.466546
```

## 3. Top Correlation Pairs (`4Cohort_Pooled`)
```
                  var1                   var2  pearson_r  spearman_rho
            w6h_burden            w6h_density  -0.526074     -0.491211
            w6h_burden           w6h_log_runs   0.420635      0.359610
            w6h_burden w6h_longest_share_fill  -0.343168     -0.297539
            w6h_burden       log_prev_dur_any   0.192682      0.231215
            w6h_burden           log_rec_full  -0.492087     -0.573827
           w6h_density           w6h_log_runs  -0.649837     -0.734431
           w6h_density w6h_longest_share_fill   0.712059      0.792070
           w6h_density       log_prev_dur_any   0.095578      0.180355
           w6h_density           log_rec_full   0.315699      0.346825
          w6h_log_runs w6h_longest_share_fill  -0.838392     -0.861359
          w6h_log_runs       log_prev_dur_any  -0.366691     -0.357004
          w6h_log_runs           log_rec_full  -0.468788     -0.438532
w6h_longest_share_fill       log_prev_dur_any   0.311332      0.296298
w6h_longest_share_fill           log_rec_full   0.394429      0.369852
      log_prev_dur_any           log_rec_full   0.167472      0.101595
```

## 4. Covariate Completeness (`4Cohort_Pooled`, `n = 734`)
```
                 covariate  n_nonnull_episodes  pct_complete  n_nonnull_patients       median          q25           q75
                   dur_sec                 734    100.000000                 217  2172.177750   733.352437   8287.077422
         prior_dur_any_sec                 616     83.923706                 147   442.171875    97.423250   3113.003250
    prior_dur_complete_sec                 598     81.471390                 140   410.790000    92.089344   2566.888500
recency_confirmed_full_sec                 616     83.923706                 147    31.085000     7.462891    677.281250
           w6h_recency_sec                 553     75.340599                 117    20.617188     6.992188    169.615000
                  w6h_runs                 734    100.000000                 217     4.000000     1.000000     19.000000
         w6h_longest_share                 553     75.340599                 117     0.501937     0.286041      0.827729
                w6h_burden                 734    100.000000                 217     0.287419     0.000302      0.934657
               w6h_density                 553     75.340599                 117     0.835261     0.492950      0.995515
   f4_n_prior_resolved_60m                 734    100.000000                 217     2.000000     0.000000      8.000000
          obs_hist_len_sec                 734    100.000000                 217 64202.026563 42781.747656 101472.577500
                    f8_age                 137     18.664850                  43    72.000000    68.000000     81.000000
                    f8_sex                 137     18.664850                  43          NaN          NaN           NaN
                 f8_lad_mm                 137     18.664850                  43    41.000000    37.000000     44.000000
               f8_lvef_pct                 137     18.664850                  43    66.000000    60.000000     68.000000
```
