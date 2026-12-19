# Stage VI — Lookback (1h–72h), Landmark (2m–60m) & Horizon (5m–24h) Sensitivity

## 1. Lookback Window Sensitivity (Natural & Matched Cohorts, `M17_LogisticHazard`)
```
 lookback_hours           subset_mode                 arm  n_episodes  n_patients          eligible_cohorts    auroc  cox_burden_adj_hr
              1               natural      A3_ConvHistory         930         254 IRIDIA+LTAFDB+SHDB+ZENODO 0.690711           0.895313
              1               natural A5_ConvHistory_Pers         930         254 IRIDIA+LTAFDB+SHDB+ZENODO 0.740747           0.895313
              1               natural     A6_Pers_Density         930         254 IRIDIA+LTAFDB+SHDB+ZENODO 0.742384           0.895313
              1 matched_4cohort_1h_6h      A3_ConvHistory         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.694988           0.884570
              1 matched_4cohort_1h_6h A5_ConvHistory_Pers         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.737017           0.884570
              1 matched_4cohort_1h_6h     A6_Pers_Density         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.744491           0.884570
              1    matched_ext_1h_24h      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.436444           0.794314
              1    matched_ext_1h_24h A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.553718           0.794314
              1    matched_ext_1h_24h     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.601769           0.794314
              2               natural      A3_ConvHistory         890         245 IRIDIA+LTAFDB+SHDB+ZENODO 0.695265           0.919942
              2               natural A5_ConvHistory_Pers         890         245 IRIDIA+LTAFDB+SHDB+ZENODO 0.739473           0.919942
              2               natural     A6_Pers_Density         890         245 IRIDIA+LTAFDB+SHDB+ZENODO 0.733584           0.919942
              2 matched_4cohort_1h_6h      A3_ConvHistory         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.692585           0.904231
              2 matched_4cohort_1h_6h A5_ConvHistory_Pers         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.738944           0.904231
              2 matched_4cohort_1h_6h     A6_Pers_Density         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.739197           0.904231
              2    matched_ext_1h_24h      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.516184           0.977746
              2    matched_ext_1h_24h A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.568533           0.977746
              2    matched_ext_1h_24h     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.640229           0.977746
              3               natural      A3_ConvHistory         848         237 IRIDIA+LTAFDB+SHDB+ZENODO 0.697312           0.910544
              3               natural A5_ConvHistory_Pers         848         237 IRIDIA+LTAFDB+SHDB+ZENODO 0.730662           0.910544
              3               natural     A6_Pers_Density         848         237 IRIDIA+LTAFDB+SHDB+ZENODO 0.729413           0.910544
              3 matched_4cohort_1h_6h      A3_ConvHistory         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.694562           0.905584
              3 matched_4cohort_1h_6h A5_ConvHistory_Pers         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.735394           0.905584
              3 matched_4cohort_1h_6h     A6_Pers_Density         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.734774           0.905584
              3    matched_ext_1h_24h      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.501561           1.012306
              3    matched_ext_1h_24h A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.560347           1.012306
              3    matched_ext_1h_24h     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.634502           1.012306
              6               natural      A3_ConvHistory         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.693506           0.938594
              6               natural A5_ConvHistory_Pers         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.736897           0.938594
              6               natural     A6_Pers_Density         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.719830           0.938594
              6 matched_4cohort_1h_6h      A3_ConvHistory         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.693506           0.938594
              6 matched_4cohort_1h_6h A5_ConvHistory_Pers         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.736897           0.938594
              6 matched_4cohort_1h_6h     A6_Pers_Density         734         217 IRIDIA+LTAFDB+SHDB+ZENODO 0.719830           0.938594
              6    matched_ext_1h_24h      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.503946           0.986777
              6    matched_ext_1h_24h A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.602691           0.986777
              6    matched_ext_1h_24h     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.667218           0.986777
             12               natural      A3_ConvHistory         502         172 IRIDIA+LTAFDB+SHDB+ZENODO 0.689356           0.968587
             12               natural A5_ConvHistory_Pers         502         172 IRIDIA+LTAFDB+SHDB+ZENODO 0.742752           0.968587
             12               natural     A6_Pers_Density         502         172 IRIDIA+LTAFDB+SHDB+ZENODO 0.699320           0.968587
             12    matched_ext_1h_24h      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.534332           0.998394
             12    matched_ext_1h_24h A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.617663           0.998394
             12    matched_ext_1h_24h     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.706846           0.998394
             24               natural      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.492809           0.963143
             24               natural A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.583322           0.963143
             24               natural     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.613610           0.963143
             24    matched_ext_1h_24h      A3_ConvHistory         127          55             IRIDIA+ZENODO 0.492809           0.963143
             24    matched_ext_1h_24h A5_ConvHistory_Pers         127          55             IRIDIA+ZENODO 0.583322           0.963143
             24    matched_ext_1h_24h     A6_Pers_Density         127          55             IRIDIA+ZENODO 0.613610           0.963143
             48               natural      A3_ConvHistory          37          24             IRIDIA+ZENODO      NaN           1.026838
             48               natural A5_ConvHistory_Pers          37          24             IRIDIA+ZENODO      NaN           1.026838
             48               natural     A6_Pers_Density          37          24             IRIDIA+ZENODO      NaN           1.026838
```

## 2. Landmark Sensitivity (`M17_LogisticHazard`)
```
 landmark_min                 arm  n_episodes  n_events_60m  loco_macro_auroc  auroc_ZENODO
            2      A3_ConvHistory        1220           912          0.763408      0.794647
            2 A5_ConvHistory_Pers        1220           912          0.777562      0.830067
            2     A6_Pers_Density        1220           912          0.764538      0.819392
            5      A3_ConvHistory         804           501          0.716451      0.757537
            5 A5_ConvHistory_Pers         804           501          0.752552      0.800154
            5     A6_Pers_Density         804           501          0.737701      0.783542
            6      A3_ConvHistory         734           431          0.693506      0.738603
            6 A5_ConvHistory_Pers         734           431          0.736897      0.774240
            6     A6_Pers_Density         734           431          0.719830      0.744296
           10      A3_ConvHistory         593           303          0.643072      0.687160
           10 A5_ConvHistory_Pers         593           303          0.695728      0.720267
           10     A6_Pers_Density         593           303          0.680370      0.663474
           15      A3_ConvHistory         503           227          0.613143      0.702781
           15 A5_ConvHistory_Pers         503           227          0.648235      0.713876
           15     A6_Pers_Density         503           227          0.638980      0.688552
           30      A3_ConvHistory         394           144          0.579874      0.649450
           30 A5_ConvHistory_Pers         394           144          0.604820      0.732271
           30     A6_Pers_Density         394           144          0.597879      0.692396
           60      A3_ConvHistory         295            82          0.539937      0.521053
           60 A5_ConvHistory_Pers         295            82          0.518199      0.494737
           60     A6_Pers_Density         295            82          0.520330      0.410526
```

## 3. Prediction Horizon Sensitivity (`M17_LogisticHazard`)
```
horizon_label                 arm  n_episodes  n_events_h  loco_macro_auroc  auroc_ZENODO
           5m      A3_ConvHistory         734         154          0.613391      0.673082
           5m A5_ConvHistory_Pers         734         154          0.624680      0.623077
           5m     A6_Pers_Density         734         154          0.552682      0.620717
          15m      A3_ConvHistory         734         285          0.657396      0.697779
          15m A5_ConvHistory_Pers         734         285          0.681446      0.710725
          15m     A6_Pers_Density         734         285          0.656562      0.704229
          30m      A3_ConvHistory         734         355          0.647518      0.690947
          30m A5_ConvHistory_Pers         734         355          0.687243      0.692584
          30m     A6_Pers_Density         734         355          0.690795      0.706485
          60m      A3_ConvHistory         734         431          0.693506      0.738603
          60m A5_ConvHistory_Pers         734         431          0.736897      0.774240
          60m     A6_Pers_Density         734         431          0.719830      0.744296
           2h      A3_ConvHistory         734         512          0.722601      0.809908
           2h A5_ConvHistory_Pers         734         512          0.729258      0.850274
           2h     A6_Pers_Density         734         512          0.722683      0.834570
           4h      A3_ConvHistory         734         597          0.735756      0.873281
           4h A5_ConvHistory_Pers         734         597          0.756755      0.899969
           4h     A6_Pers_Density         734         597          0.754079      0.889216
           6h      A3_ConvHistory         734         618          0.740065      0.888956
           6h A5_ConvHistory_Pers         734         618          0.744707      0.886651
           6h     A6_Pers_Density         734         618          0.745837      0.887811
          12h      A3_ConvHistory         734         647          0.732995      0.891847
          12h A5_ConvHistory_Pers         734         647          0.763453      0.904953
          12h     A6_Pers_Density         734         647          0.777201      0.920286
          24h      A3_ConvHistory         734         662          0.828888      0.967373
          24h A5_ConvHistory_Pers         734         662          0.835920      0.967373
          24h     A6_Pers_Density         734         662          0.837462      0.967373
```
