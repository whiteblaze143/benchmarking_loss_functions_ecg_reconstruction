# Exploratory Recency-Weighted AF Exposure $M_\tau(t_0)$

> **Disclaimer:** $M_\tau(t_0)$ is an exploratory statistical exposure metric, **not** a direct measurement of atrial electrical remodelling.

## 1. Synthetic Early vs Recent 2h AF Verification (6h Window, 33.3% Burden, Density = 1.0)
```
tau_label  tau_sec  early_2h_af_val  recent_2h_af_val  ratio_recent_to_early
      15m    900.0     1.124974e-07          0.999665           8.886111e+06
      30m   1800.0     3.293204e-04          0.981690           2.980958e+03
       1h   3600.0     1.587624e-02          0.866813           5.459815e+01
       2h   7200.0     9.003057e-02          0.665241           7.389056e+00
       4h  14400.0     1.863237e-01          0.506480           2.718282e+00
       6h  21600.0     2.302372e-01          0.448441           1.947734e+00
      12h  43200.0     2.795660e-01          0.390166           1.395612e+00
```

## 2. Corrected Untruncated IPCW Nested LOCO Benchmark
```
      cohort_set                model                   feature_spec  n_episodes  macro_auroc_corrected  levelB_ci_lo  levelB_ci_hi  macro_brier_std_corrected  macro_brier_norm_corrected                             selected_taus
         4Cohort M03_RegDiscreteLogit                      01_Burden         734               0.604107      0.537838      0.677345                   0.198506                    0.198506                                       NaN
         4Cohort M03_RegDiscreteLogit                     02_Density         734               0.657638      0.581666      0.728617                   0.192827                    0.192827                                       NaN
         4Cohort M03_RegDiscreteLogit            03_PrevDur_Recovery         734               0.695779      0.637075      0.761905                   0.176919                    0.176919                                       NaN
         4Cohort M03_RegDiscreteLogit            04_Mtau6h_15m_Alone         734               0.601788      0.534865      0.667565                   0.239468                    0.239468                                       NaN
         4Cohort M03_RegDiscreteLogit            04_Mtau6h_30m_Alone         734               0.602184      0.538299      0.668840                   0.240703                    0.240703                                       NaN
         4Cohort M03_RegDiscreteLogit             04_Mtau6h_1h_Alone         734               0.603314      0.537848      0.671815                   0.245155                    0.245155                                       NaN
         4Cohort M03_RegDiscreteLogit             04_Mtau6h_2h_Alone         734               0.601959      0.535309      0.674014                   0.250911                    0.250911                                       NaN
         4Cohort M03_RegDiscreteLogit             04_Mtau6h_4h_Alone         734               0.600860      0.534535      0.674663                   0.255306                    0.255306                                       NaN
         4Cohort M03_RegDiscreteLogit             04_Mtau6h_6h_Alone         734               0.600258      0.533680      0.673139                   0.257012                    0.257012                                       NaN
         4Cohort M03_RegDiscreteLogit            04_Mtau6h_12h_Alone         734               0.599724      0.533333      0.674018                   0.258734                    0.258734                                       NaN
         4Cohort M03_RegDiscreteLogit 05_Mtau6h_NestedSelected_Alone         734               0.587620           NaN           NaN                   0.249695                    0.249695   IRIDIA:4h|LTAFDB:30m|SHDB:2h|ZENODO:15m
         4Cohort M03_RegDiscreteLogit      06_Burden_Plus_NestedMtau         734               0.624734           NaN           NaN                   0.197425                    0.197425     IRIDIA:6h|LTAFDB:2h|SHDB:6h|ZENODO:2h
         4Cohort M03_RegDiscreteLogit              07_ConvHistory_A3         734               0.709833      0.643374      0.773605                   0.180952                    0.180952                                       NaN
         4Cohort M03_RegDiscreteLogit                 08_ConvPers_A5         734               0.719238      0.648443      0.785568                   0.175546                    0.175546                                       NaN
         4Cohort M03_RegDiscreteLogit          09_A5_Plus_NestedMtau         734               0.719249           NaN           NaN                   0.173284                    0.173284  IRIDIA:30m|LTAFDB:1h|SHDB:12h|ZENODO:30m
         4Cohort   M17_LogisticHazard                      01_Burden         734               0.619533      0.554608      0.687738                   0.202043                    0.202043                                       NaN
         4Cohort   M17_LogisticHazard                     02_Density         734               0.660266      0.582394      0.730326                   0.190562                    0.190562                                       NaN
         4Cohort   M17_LogisticHazard            03_PrevDur_Recovery         734               0.689586      0.625547      0.758659                   0.173615                    0.173615                                       NaN
         4Cohort   M17_LogisticHazard            04_Mtau6h_15m_Alone         734               0.675371      0.616933      0.736844                   0.224749                    0.224749                                       NaN
         4Cohort   M17_LogisticHazard            04_Mtau6h_30m_Alone         734               0.686209      0.630622      0.743739                   0.225944                    0.225944                                       NaN
         4Cohort   M17_LogisticHazard             04_Mtau6h_1h_Alone         734               0.666282      0.608481      0.730916                   0.231131                    0.231131                                       NaN
         4Cohort   M17_LogisticHazard             04_Mtau6h_2h_Alone         734               0.658548      0.591909      0.726252                   0.236916                    0.236916                                       NaN
         4Cohort   M17_LogisticHazard             04_Mtau6h_4h_Alone         734               0.656808      0.587973      0.726702                   0.240521                    0.240521                                       NaN
         4Cohort   M17_LogisticHazard             04_Mtau6h_6h_Alone         734               0.659312      0.588124      0.729322                   0.242667                    0.242667                                       NaN
         4Cohort   M17_LogisticHazard            04_Mtau6h_12h_Alone         734               0.657244      0.586856      0.723303                   0.245025                    0.245025                                       NaN
         4Cohort   M17_LogisticHazard 05_Mtau6h_NestedSelected_Alone         734               0.685257           NaN           NaN                   0.226032                    0.226032 IRIDIA:30m|LTAFDB:15m|SHDB:30m|ZENODO:30m
         4Cohort   M17_LogisticHazard      06_Burden_Plus_NestedMtau         734               0.660085           NaN           NaN                   0.198360                    0.198360  IRIDIA:15m|LTAFDB:1h|SHDB:30m|ZENODO:15m
         4Cohort   M17_LogisticHazard              07_ConvHistory_A3         734               0.694533      0.620543      0.762433                   0.190454                    0.190454                                       NaN
         4Cohort   M17_LogisticHazard                 08_ConvPers_A5         734               0.736462      0.678906      0.795735                   0.171439                    0.171439                                       NaN
         4Cohort   M17_LogisticHazard          09_A5_Plus_NestedMtau         734               0.731828           NaN           NaN                   0.173574                    0.173574  IRIDIA:15m|LTAFDB:2h|SHDB:30m|ZENODO:12h
3Cohort_NoZenodo M03_RegDiscreteLogit                      01_Burden         618               0.565106      0.502200      0.632325                   0.224903                    0.224903                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit                     02_Density         618               0.624253      0.556404      0.669298                   0.216294                    0.216294                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit            03_PrevDur_Recovery         618               0.682603      0.620214      0.735809                   0.187119                    0.187119                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit            04_Mtau6h_15m_Alone         618               0.576799      0.507796      0.640266                   0.243670                    0.243670                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit            04_Mtau6h_30m_Alone         618               0.573662      0.505117      0.640891                   0.243371                    0.243371                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit             04_Mtau6h_1h_Alone         618               0.571672      0.502266      0.639251                   0.249149                    0.249149                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit             04_Mtau6h_2h_Alone         618               0.567615      0.502114      0.638147                   0.257801                    0.257801                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit             04_Mtau6h_4h_Alone         618               0.565877      0.501696      0.636706                   0.265121                    0.265121                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit             04_Mtau6h_6h_Alone         618               0.565361      0.500791      0.633725                   0.267972                    0.267972                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit            04_Mtau6h_12h_Alone         618               0.565362      0.500873      0.633978                   0.270917                    0.270917                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit 05_Mtau6h_NestedSelected_Alone         618               0.576799           NaN           NaN                   0.243670                    0.243670            IRIDIA:15m|LTAFDB:15m|SHDB:15m
3Cohort_NoZenodo M03_RegDiscreteLogit      06_Burden_Plus_NestedMtau         618               0.597309           NaN           NaN                   0.214034                    0.214034             IRIDIA:1h|LTAFDB:30m|SHDB:30m
3Cohort_NoZenodo M03_RegDiscreteLogit              07_ConvHistory_A3         618               0.676903      0.610646      0.727280                   0.195495                    0.195495                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit                 08_ConvPers_A5         618               0.684951      0.613023      0.734934                   0.192236                    0.192236                                       NaN
3Cohort_NoZenodo M03_RegDiscreteLogit          09_A5_Plus_NestedMtau         618               0.687919           NaN           NaN                   0.189982                    0.189982              IRIDIA:30m|LTAFDB:2h|SHDB:2h
3Cohort_NoZenodo   M17_LogisticHazard                      01_Burden         618               0.588073      0.531307      0.656237                   0.233387                    0.233387                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard                     02_Density         618               0.628108      0.563977      0.681516                   0.219441                    0.219441                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard            03_PrevDur_Recovery         618               0.676200      0.613670      0.729709                   0.184090                    0.184090                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard            04_Mtau6h_15m_Alone         618               0.647073      0.590047      0.696518                   0.231294                    0.231294                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard            04_Mtau6h_30m_Alone         618               0.675018      0.623843      0.721140                   0.232579                    0.232579                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard             04_Mtau6h_1h_Alone         618               0.660360      0.601379      0.715401                   0.241039                    0.241039                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard             04_Mtau6h_2h_Alone         618               0.634603      0.571361      0.697863                   0.253715                    0.253715                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard             04_Mtau6h_4h_Alone         618               0.613360      0.551835      0.675880                   0.264350                    0.264350                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard             04_Mtau6h_6h_Alone         618               0.604970      0.538909      0.669234                   0.268136                    0.268136                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard            04_Mtau6h_12h_Alone         618               0.615419      0.543926      0.678204                   0.271561                    0.271561                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard 05_Mtau6h_NestedSelected_Alone         618               0.632076           NaN           NaN                   0.245200                    0.245200            IRIDIA:30m|LTAFDB:12h|SHDB:30m
3Cohort_NoZenodo   M17_LogisticHazard      06_Burden_Plus_NestedMtau         618               0.634531           NaN           NaN                   0.218277                    0.218277             IRIDIA:15m|LTAFDB:15m|SHDB:1h
3Cohort_NoZenodo   M17_LogisticHazard              07_ConvHistory_A3         618               0.661250      0.590397      0.709464                   0.202127                    0.202127                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard                 08_ConvPers_A5         618               0.714250      0.646606      0.755435                   0.189009                    0.189009                                       NaN
3Cohort_NoZenodo   M17_LogisticHazard          09_A5_Plus_NestedMtau         618               0.714730           NaN           NaN                   0.193272                    0.193272            IRIDIA:30m|LTAFDB:30m|SHDB:30m
```
