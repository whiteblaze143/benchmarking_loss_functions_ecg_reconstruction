# Stage X — Calibration & Exploratory Decision-Curve Analysis Report

Note: Target-cohort Platt recalibration (`target_recalibrated_EXPLORATORY_*`) uses Zenodo labels for intercept/slope estimation and is strictly labeled **exploratory sensitivity**, separate from frozen external validation (`train_platt_*`).

## 1. External Zenodo Calibration Summary (`M03`, `M14`, `M17`, `M23`)
```
                model                 arm  mean_obs_60m  mean_pred_60m  cal_in_the_large_prob_diff  cal_slope  ece_10bin  train_platt_brier  target_recalibrated_EXPLORATORY_brier
 M03_RegDiscreteLogit      A3_ConvHistory      0.718918       0.618711                    0.100207   1.192259   0.160621           0.178848                               0.149292
 M03_RegDiscreteLogit A5_ConvHistory_Pers      0.718918       0.644163                    0.074755   1.084815   0.122754           0.168933                               0.148517
 M03_RegDiscreteLogit     A6_Pers_Density      0.718918       0.655372                    0.063546   0.976936   0.101981           0.168948                               0.150811
M14_LightGBM_Discrete      A3_ConvHistory      0.718918       0.643411                    0.075507   1.387402   0.112143           0.164159                               0.140627
M14_LightGBM_Discrete A5_ConvHistory_Pers      0.718918       0.701918                    0.017000   1.016900   0.122884           0.152084                               0.144454
M14_LightGBM_Discrete     A6_Pers_Density      0.718918       0.706075                    0.012843   0.945456   0.106286           0.153240                               0.146241
   M17_LogisticHazard      A3_ConvHistory      0.718918       0.655621                    0.063297   0.625611   0.174487           0.194795                               0.163278
   M17_LogisticHazard A5_ConvHistory_Pers      0.718918       0.739292                   -0.020374   0.557306   0.135822           0.160445                               0.153506
   M17_LogisticHazard     A6_Pers_Density      0.718918       0.709028                    0.009890   0.664134   0.142143           0.169064                               0.154664
      M23_SurvivalPFN      A3_ConvHistory      0.718918       0.583618                    0.135300   1.183095   0.152357                NaN                                    NaN
      M23_SurvivalPFN A5_ConvHistory_Pers      0.718918       0.616139                    0.102779   1.431183   0.121287                NaN                                    NaN
      M23_SurvivalPFN     A6_Pers_Density      0.718918       0.631870                    0.087048   1.304990   0.122139                NaN                                    NaN
```

## 2. Exploratory Decision-Curve Net Benefit on Strict Zenodo (`M17_LogisticHazard`)
```
                regime                strategy  threshold  net_benefit
zenodo_external_strict               Treat_All        0.3     0.598454
zenodo_external_strict              Treat_None        0.3     0.000000
zenodo_external_strict      M17_A3_ConvHistory        0.3     0.615953
zenodo_external_strict M17_A5_ConvHistory_Pers        0.3     0.645873
zenodo_external_strict     M17_A6_Pers_Density        0.3     0.624550
zenodo_external_strict               Treat_All        0.5     0.437836
zenodo_external_strict              Treat_None        0.5     0.000000
zenodo_external_strict      M17_A3_ConvHistory        0.5     0.435398
zenodo_external_strict M17_A5_ConvHistory_Pers        0.5     0.528662
zenodo_external_strict     M17_A6_Pers_Density        0.5     0.519970
zenodo_external_strict               Treat_All        0.7     0.063060
zenodo_external_strict              Treat_None        0.7     0.000000
zenodo_external_strict      M17_A3_ConvHistory        0.7     0.242564
zenodo_external_strict M17_A5_ConvHistory_Pers        0.7     0.307076
zenodo_external_strict     M17_A6_Pers_Density        0.7     0.305059
```
