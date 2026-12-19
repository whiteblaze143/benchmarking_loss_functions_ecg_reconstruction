# Physiological Adjustment Hierarchy & Previous Exposure × Recovery Interaction

## 1. Nested Adjustment Hierarchy A–I (`4Cohort`, Matched Complete Population)
Note: Attenuation of `hr_d10` when adding mathematically overlapping rhythm summaries (`w6h_log_runs`, `w6h_longest_share_fill`) measures statistical redundancy, not proof against AF entrenchment.
```
             stratification                        model  n_episodes  n_patients   hr_d10  ci_lo_d10  ci_hi_d10    p_d10  hr_L_prev  hr_R_rec   hr_LxR    p_LxR
     CohortStrat_MatchedAll              A_Density_Alone         546         114 0.949028   0.908900   0.990927 0.017622        NaN       NaN      NaN      NaN
     CohortStrat_MatchedAll             B_Density_Burden         546         114 0.945373   0.896355   0.997070 0.038640        NaN       NaN      NaN      NaN
     CohortStrat_MatchedAll             C_B_plus_PrevDur         546         114 0.957373   0.907707   1.009757 0.108990   0.910792       NaN      NaN      NaN
     CohortStrat_MatchedAll            D_B_plus_Recovery         546         114 0.942764   0.892678   0.995660 0.034331        NaN  0.935794      NaN      NaN
     CohortStrat_MatchedAll    E_B_plus_PrevDur_Recovery         546         114 0.954879   0.904440   1.008130 0.095407   0.915195  0.953244      NaN      NaN
     CohortStrat_MatchedAll E_Spline3df_PrevDur_Recovery         546         114 0.968885   0.915382   1.025514 0.275413        NaN       NaN      NaN      NaN
     CohortStrat_MatchedAll         F_E_plus_Interaction         546         114 0.954534   0.904032   1.007858 0.093388   0.911624  0.946302 1.020395 0.174976
     CohortStrat_MatchedAll             G_F_plus_EpCount         546         114 1.014832   0.961268   1.071381 0.594604   0.962365  0.965498 1.009939 0.524270
     CohortStrat_MatchedAll           H_G_plus_LongShare         546         114 1.021129   0.954295   1.092642 0.544904   0.962662  0.966521 1.010209 0.511006
     CohortStrat_MatchedAll           I_H_plus_PriorTerm         546         114 1.030969   0.965979   1.100331 0.358578   0.964930  0.968676 1.013235 0.397678
PatientStrat_MatchedMultiEp              A_Density_Alone         496          64 1.066414   0.999582   1.137714 0.051493        NaN       NaN      NaN      NaN
PatientStrat_MatchedMultiEp             B_Density_Burden         496          64 1.082543   1.011884   1.158136 0.021277        NaN       NaN      NaN      NaN
PatientStrat_MatchedMultiEp             C_B_plus_PrevDur         496          64 1.083528   1.012133   1.159959 0.021067   0.917437       NaN      NaN      NaN
PatientStrat_MatchedMultiEp            D_B_plus_Recovery         496          64 1.082631   1.011981   1.158214 0.021117        NaN  0.961862      NaN      NaN
PatientStrat_MatchedMultiEp    E_B_plus_PrevDur_Recovery         496          64 1.083583   1.012209   1.159990 0.020940   0.918629  0.975304      NaN      NaN
PatientStrat_MatchedMultiEp E_Spline3df_PrevDur_Recovery         496          64 1.087675   1.013953   1.166757 0.018927        NaN       NaN      NaN      NaN
PatientStrat_MatchedMultiEp         F_E_plus_Interaction         496          64 1.081521   1.009229   1.158991 0.026400   0.920907  0.973226 1.012148 0.622442
PatientStrat_MatchedMultiEp             G_F_plus_EpCount         496          64 1.104454   1.026759   1.188028 0.007595   0.936057  0.969790 1.008462 0.732018
PatientStrat_MatchedMultiEp           H_G_plus_LongShare         496          64 1.102232   1.011768   1.200786 0.025897   0.935628  0.969749 1.008693 0.727772
PatientStrat_MatchedMultiEp           I_H_plus_PriorTerm         496          64 1.100095   1.011487   1.196464 0.025975   0.927333  0.990183 1.006003 0.831985
```

## 2. Exposure × Recovery Interaction & Boundary/Interruption Sensitivities
```
                    sensitivity stratification         adjustment  n_episodes  n_patients  hr_L_star      p_L  hr_R_star      p_R   hr_LxR  ci_lo_LxR  ci_hi_LxR    p_LxR
          4Cohort_CompletePrior    CohortStrat         Adj_Burden         598         140   0.890473 0.000020   0.942658 0.104306 0.990317   0.969169   1.011925 0.376930
          4Cohort_CompletePrior    CohortStrat Adj_Burden_Density         546         114   0.920833 0.003208   0.949607 0.260233 1.020397   0.991057   1.050606 0.174939
          4Cohort_CompletePrior   PatientStrat         Adj_Burden         529          71   0.928754 0.034256   0.987979 0.840497 1.015611   0.982142   1.050220 0.364923
          4Cohort_CompletePrior   PatientStrat Adj_Burden_Density         496          64   0.926461 0.060614   0.975258 0.738011 1.012152   0.964656   1.061986 0.622322
 3Cohort_NoZenodo_CompletePrior    CohortStrat         Adj_Burden         491         127   0.881924 0.000008   0.946304 0.202898 0.991446   0.967564   1.015917 0.489835
 3Cohort_NoZenodo_CompletePrior    CohortStrat Adj_Burden_Density         445         103   0.908421 0.001286   0.929853 0.147484 1.018839   0.987039   1.051663 0.248647
 3Cohort_NoZenodo_CompletePrior   PatientStrat         Adj_Burden         426          62   0.907679 0.021278   0.991680 0.927931 1.001548   0.956854   1.048331 0.947038
 3Cohort_NoZenodo_CompletePrior   PatientStrat Adj_Burden_Density         398          56   0.903384 0.031170   0.898220 0.254646 0.998677   0.944723   1.055711 0.962724
    4Cohort_AllPriorAnyBoundary    CohortStrat         Adj_Burden         616         147   0.878339 0.000002   0.941600 0.088391 0.990383   0.970238   1.010947 0.356711
    4Cohort_AllPriorAnyBoundary    CohortStrat Adj_Burden_Density         553         117   0.919695 0.003649   0.956687 0.330999 1.025776   0.996501   1.055911 0.084934
    4Cohort_AllPriorAnyBoundary   PatientStrat         Adj_Burden         546          77   0.938950 0.062464   0.998398 0.978272 1.016258   0.984812   1.048707 0.314591
    4Cohort_AllPriorAnyBoundary   PatientStrat Adj_Burden_Density         503          67   0.934378 0.102011   0.979822 0.782808 1.012729   0.965592   1.062167 0.602968
 4Cohort_CompletePrior_RecGe30s    CohortStrat         Adj_Burden         295         111   0.934222 0.101413   0.882272 0.006375 0.981342   0.953976   1.009493 0.191814
 4Cohort_CompletePrior_RecGe30s    CohortStrat Adj_Burden_Density         243          85   1.005302 0.912309   0.873268 0.046300 1.034500   0.995153   1.075402 0.086457
 4Cohort_CompletePrior_RecGe30s   PatientStrat         Adj_Burden         231          47   1.008696 0.891841   0.962537 0.626530 0.994744   0.953136   1.038168 0.808983
 4Cohort_CompletePrior_RecGe30s   PatientStrat Adj_Burden_Density         197          39   0.992035 0.920352   0.944732 0.590091 0.994742   0.930197   1.063765 0.877587
 4Cohort_CompletePrior_RecGe60s    CohortStrat         Adj_Burden         244         104   0.974246 0.578138   0.858747 0.002482 0.962837   0.933391   0.993212 0.016856
 4Cohort_CompletePrior_RecGe60s    CohortStrat Adj_Burden_Density         192          77   1.044422 0.456894   0.857493 0.054919 1.014901   0.971726   1.059995 0.504859
 4Cohort_CompletePrior_RecGe60s   PatientStrat         Adj_Burden         176          36   1.020867 0.800843   0.944800 0.541868 1.000429   0.956629   1.046233 0.985033
 4Cohort_CompletePrior_RecGe60s   PatientStrat Adj_Burden_Density         142          27   0.978920 0.826906   0.930889 0.590268 0.989081   0.903686   1.082546 0.811638
4Cohort_CompletePrior_PureNonAF    CohortStrat         Adj_Burden         596         140   0.888779 0.000010   0.948850 0.154508 0.988181   0.966815   1.010019 0.286371
4Cohort_CompletePrior_PureNonAF    CohortStrat Adj_Burden_Density         546         114   0.920480 0.002979   0.949589 0.260095 1.020397   0.991057   1.050606 0.174940
4Cohort_CompletePrior_PureNonAF   PatientStrat         Adj_Burden         526          70   0.924034 0.017347   1.007464 0.898633 1.011847   0.979894   1.044841 0.471909
4Cohort_CompletePrior_PureNonAF   PatientStrat Adj_Burden_Density         496          64   0.926248 0.058188   0.975247 0.737884 1.012152   0.964655   1.061986 0.622326
```

## 3. Adjusted 60-Min Termination Probability Surface (Cells Masked if `< 5` Patients)
```
prev_dur_bin recovery_bin  n_episodes  n_patients  n_events_60m     support_status  adj_prob_term_60m
         <5m         <15m         233          64           183          SUPPORTED           0.745427
         <5m       15-60m          14          12             9          SUPPORTED           0.698274
         <5m         1-3h           7           7             4 MASKED_LOW_SUPPORT                NaN
         <5m          >3h          14          12             6          SUPPORTED           0.638512
       5-20m         <15m         103          38            88          SUPPORTED           0.688469
       5-20m       15-60m           2           2             2 MASKED_LOW_SUPPORT                NaN
       5-20m         1-3h           5           5             4 MASKED_LOW_SUPPORT                NaN
       5-20m          >3h           0           0             0 MASKED_LOW_SUPPORT                NaN
      20-60m         <15m          70          33            53          SUPPORTED           0.643102
      20-60m       15-60m           4           4             3 MASKED_LOW_SUPPORT                NaN
      20-60m         1-3h           6           5             3 MASKED_LOW_SUPPORT                NaN
      20-60m          >3h          11           9             7          SUPPORTED           0.516213
        >60m         <15m          64          36            33          SUPPORTED           0.588933
        >60m       15-60m           8           7             1 MASKED_LOW_SUPPORT                NaN
        >60m         1-3h           8           5             3 MASKED_LOW_SUPPORT                NaN
        >60m          >3h          49          37             9          SUPPORTED           0.456232
```
