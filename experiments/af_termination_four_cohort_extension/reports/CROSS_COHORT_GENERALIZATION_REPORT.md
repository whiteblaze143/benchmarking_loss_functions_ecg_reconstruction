# Stages III & IV — 50 Cross-Cohort Partitions, 4-Cohort LOCO & 15 Grouped-CV Report

## 1. 4-Cohort Leave-One-Cohort-Out (LOCO) Macro & Pooled Summary (`n = 734`, `217` pts)
```
                model                    arm  macro_auroc  macro_auroc_ci_lo  macro_auroc_ci_hi  macro_brier  pooled_auroc  auroc_IRIDIA  auroc_LTAFDB  auroc_SHDB  auroc_ZENODO
      M00_KaplanMeier              A1_Burden     0.500000           0.500000           0.500000     0.286601      0.268322      0.500000      0.500000    0.500000      0.500000
   M00_EmpiricalBayes              A1_Burden     0.652831           0.567275           0.700411     0.249665      0.676999      0.503359      0.667776    0.720677      0.719511
            M01_CoxPH              A1_Burden     0.599100           0.537415           0.674563     0.210141      0.651439      0.641267      0.498913    0.555138      0.701080
            M01_CoxPH         A3_ConvHistory     0.711454           0.641095           0.772447     0.194411      0.785758      0.713756      0.689284    0.686967      0.755807
            M01_CoxPH A4_ConvHistory_Density     0.705509           0.636451           0.763761     0.196931      0.782045      0.713640      0.673589    0.672932      0.761873
            M01_CoxPH    A5_ConvHistory_Pers     0.708838           0.636750           0.777005     0.190510      0.793819      0.706092      0.696304    0.704762      0.728196
            M01_CoxPH        A6_Pers_Density     0.697732           0.626446           0.765196     0.193040      0.789648      0.705758      0.678976    0.687218      0.718978
 M03_RegDiscreteLogit              A1_Burden     0.604107           0.541575           0.677982     0.203022      0.659140      0.641267      0.518944    0.555138      0.701080
 M03_RegDiscreteLogit         A3_ConvHistory     0.709833           0.640963           0.771811     0.186665      0.792975      0.719323      0.674016    0.696491      0.749501
 M03_RegDiscreteLogit A4_ConvHistory_Density     0.703038           0.637051           0.762264     0.189425      0.788783      0.717952      0.664367    0.671679      0.758152
 M03_RegDiscreteLogit    A5_ConvHistory_Pers     0.719238           0.647177           0.781545     0.180971      0.803465      0.720066      0.684000    0.718797      0.754089
 M03_RegDiscreteLogit        A6_Pers_Density     0.708926           0.640127           0.772264     0.183767      0.798590      0.718062      0.670583    0.701253      0.745808
       M06_WeibullAFT              A1_Burden     0.599100           0.537415           0.674563     0.204203      0.657734      0.641267      0.498913    0.555138      0.701080
       M06_WeibullAFT         A3_ConvHistory     0.713448           0.642765           0.774265     0.188313      0.795133      0.716787      0.692048    0.687469      0.757489
       M06_WeibullAFT A4_ConvHistory_Density     0.706600           0.637648           0.765705     0.190832      0.789659      0.716146      0.675807    0.673434      0.761014
       M06_WeibullAFT    A5_ConvHistory_Pers     0.707626           0.634684           0.777197     0.184201      0.801348      0.707754      0.696303    0.705514      0.720932
       M06_WeibullAFT        A6_Pers_Density     0.697150           0.624479           0.765877     0.186822      0.796923      0.706471      0.680276    0.690977      0.710878
      M12_XGBoost_Cox              A1_Burden     0.573315           0.515347           0.635479     0.221916      0.649265      0.631997      0.425677    0.579825      0.655761
      M12_XGBoost_Cox         A3_ConvHistory     0.708510           0.642389           0.775864     0.195463      0.782047      0.714667      0.651343    0.724937      0.743094
      M12_XGBoost_Cox A4_ConvHistory_Density     0.699853           0.633364           0.763886     0.197611      0.778637      0.707208      0.655365    0.704010      0.732828
      M12_XGBoost_Cox    A5_ConvHistory_Pers     0.725233           0.660977           0.784529     0.190240      0.795222      0.716804      0.702257    0.724937      0.756933
      M12_XGBoost_Cox        A6_Pers_Density     0.725616           0.668599           0.779057     0.190989      0.795675      0.708093      0.706134    0.712531      0.775705
M14_LightGBM_Discrete              A1_Burden     0.599872           0.543426           0.663351     0.213522      0.659311      0.667415      0.484291    0.564912      0.682870
M14_LightGBM_Discrete         A3_ConvHistory     0.718792           0.646066           0.785344     0.187702      0.791322      0.729123      0.654119    0.724812      0.767113
M14_LightGBM_Discrete A4_ConvHistory_Density     0.703252           0.635771           0.769201     0.194323      0.781342      0.718396      0.657313    0.697494      0.739807
M14_LightGBM_Discrete    A5_ConvHistory_Pers     0.739578           0.680787           0.797991     0.183054      0.806870      0.732419      0.703363    0.754386      0.768146
M14_LightGBM_Discrete        A6_Pers_Density     0.735926           0.682339           0.791054     0.183636      0.802474      0.732600      0.705895    0.739098      0.766112
   M17_LogisticHazard              A1_Burden     0.619280           0.555856           0.690468     0.206483      0.670325      0.642523      0.564300    0.578947      0.691350
   M17_LogisticHazard         A3_ConvHistory     0.693506           0.620303           0.756121     0.195557      0.781077      0.675007      0.684726    0.675689      0.738603
   M17_LogisticHazard A4_ConvHistory_Density     0.696412           0.621415           0.762086     0.187466      0.789821      0.709519      0.642681    0.684211      0.749237
   M17_LogisticHazard    A5_ConvHistory_Pers     0.736897           0.679028           0.791972     0.175656      0.817649      0.704145      0.723337    0.745865      0.774240
   M17_LogisticHazard        A6_Pers_Density     0.719830           0.652331           0.784492     0.182269      0.807088      0.708314      0.693626    0.733083      0.744296
      M23_SurvivalPFN              A1_Burden     0.637143           0.567427           0.707232     0.201232      0.667730      0.641685      0.566936    0.652381      0.687570
      M23_SurvivalPFN         A3_ConvHistory     0.709221           0.638729           0.778969     0.188259      0.784863      0.695202      0.710950    0.711028      0.719706
      M23_SurvivalPFN A4_ConvHistory_Density     0.709928           0.641645           0.777733     0.188273      0.784543      0.696054      0.713821    0.693484      0.736354
      M23_SurvivalPFN    A5_ConvHistory_Pers     0.744381           0.682870           0.796279     0.175514      0.814054      0.708422      0.715542    0.747870      0.805692
      M23_SurvivalPFN        A6_Pers_Density     0.741123           0.679167           0.797053     0.174464      0.815411      0.711359      0.725865    0.739348      0.787919
```

## 2. Paired Contrasts & 200-Rep Refitting Bootstrap Sensitivity
```
                model    contrast  delta_macro_auroc  delta_macro_auroc_ci_lo  delta_macro_auroc_ci_hi  p_boot_delta_macro_auroc_gt0  refit_delta_macro_auroc_mean  refit_delta_macro_auroc_ci_lo  refit_delta_macro_auroc_ci_hi
            M01_CoxPH A5_minus_A3          -0.002615                -0.015440                 0.011276                        0.3855                           NaN                            NaN                            NaN
            M01_CoxPH A6_minus_A5          -0.011106                -0.023206                 0.002594                        0.0690                           NaN                            NaN                            NaN
            M01_CoxPH A4_minus_A3          -0.005945                -0.020340                 0.006366                        0.1515                           NaN                            NaN                            NaN
 M03_RegDiscreteLogit A5_minus_A3           0.009405                -0.006148                 0.021217                        0.8695                      0.006532                  -2.165019e-02                       0.034732
 M03_RegDiscreteLogit A6_minus_A5          -0.010312                -0.023565                 0.003930                        0.0945                     -0.011669                  -3.778486e-02                       0.005520
 M03_RegDiscreteLogit A4_minus_A3          -0.006795                -0.020682                 0.007005                        0.1640                     -0.010247                  -3.980636e-02                       0.011301
       M06_WeibullAFT A5_minus_A3          -0.005822                -0.018785                 0.008192                        0.2415                           NaN                            NaN                            NaN
       M06_WeibullAFT A6_minus_A5          -0.010475                -0.022268                 0.002346                        0.0650                           NaN                            NaN                            NaN
       M06_WeibullAFT A4_minus_A3          -0.006848                -0.020988                 0.004813                        0.1080                           NaN                            NaN                            NaN
      M12_XGBoost_Cox A5_minus_A3           0.016723                -0.005289                 0.034521                        0.9310                           NaN                            NaN                            NaN
      M12_XGBoost_Cox A6_minus_A5           0.000383                -0.015298                 0.019518                        0.4885                           NaN                            NaN                            NaN
      M12_XGBoost_Cox A4_minus_A3          -0.008657                -0.027946                 0.007531                        0.1565                           NaN                            NaN                            NaN
M14_LightGBM_Discrete A5_minus_A3           0.020787                -0.008597                 0.051060                        0.9145                           NaN                            NaN                            NaN
M14_LightGBM_Discrete A6_minus_A5          -0.003652                -0.020060                 0.012404                        0.3275                           NaN                            NaN                            NaN
M14_LightGBM_Discrete A4_minus_A3          -0.015539                -0.035075                 0.001079                        0.0380                           NaN                            NaN                            NaN
   M17_LogisticHazard A5_minus_A3           0.043390                 0.013566                 0.078329                        0.9990                      0.039244                   5.260013e-07                       0.081444
   M17_LogisticHazard A6_minus_A5          -0.017067                -0.040706                 0.002375                        0.0485                     -0.010272                  -3.478833e-02                       0.011543
   M17_LogisticHazard A4_minus_A3           0.002905                -0.012188                 0.019151                        0.6735                     -0.006340                  -2.968714e-02                       0.015893
      M23_SurvivalPFN A5_minus_A3           0.035160                 0.001993                 0.057487                        0.9850                           NaN                            NaN                            NaN
      M23_SurvivalPFN A6_minus_A5          -0.003258                -0.008769                 0.004289                        0.2490                           NaN                            NaN                            NaN
      M23_SurvivalPFN A4_minus_A3           0.000707                -0.008914                 0.010158                        0.5300                           NaN                            NaN                            NaN
```
