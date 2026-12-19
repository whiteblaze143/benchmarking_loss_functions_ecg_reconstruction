# Stage I — Frozen 3-Cohort -> Zenodo v6 External Validation Report

All models were trained exclusively on `IRIDIA + LTAFDB + SHDB` (`n = 618`) using locked hyperparameters, training-only median imputation, `StandardScaler`, and training-only Empirical Bayes Beta-Binomial priors, with zero tuning on `ZENODO`.

## 1. Strict Zenodo External Performance (`n = 116`, `16` patients, `84` 60-min events)
```
                model                    arm    auroc  auroc_ci_lo  auroc_ci_hi    brier  harrell_c_index  ibs_5m_60m  cal_in_the_large_prob_diff  cal_slope
      M00_KaplanMeier              A1_Burden 0.500000     0.500000     0.500000 0.225328         0.500000    0.237867                    0.152489        NaN
   M00_EmpiricalBayes              A1_Burden 0.719511     0.478657     0.860146 0.189901         0.627306    0.287789                   -0.051811   0.598333
            M01_CoxPH              A1_Burden 0.701080     0.523249     0.894068 0.175201         0.623601    0.202692                    0.120049   1.996219
            M01_CoxPH         A3_ConvHistory 0.755807     0.566664     0.968829 0.168290         0.648353    0.198681                    0.109229   1.632017
            M01_CoxPH A4_ConvHistory_Density 0.761873     0.579035     0.968013 0.169333         0.645042    0.200959                    0.110584   1.583110
            M01_CoxPH    A5_ConvHistory_Pers 0.728196     0.522463     0.967217 0.164074         0.636371    0.198158                    0.083011   1.363449
            M01_CoxPH        A6_Pers_Density 0.718978     0.527598     0.963901 0.165119         0.625177    0.201949                    0.074789   1.222109
   M02_ElasticNet_Cox              A1_Burden 0.701080     0.523249     0.894068 0.176985         0.623601    0.203908                    0.119874   2.177627
   M02_ElasticNet_Cox         A3_ConvHistory 0.767327     0.577322     0.971055 0.168822         0.657812    0.198230                    0.113847   1.952886
   M02_ElasticNet_Cox A4_ConvHistory_Density 0.767385     0.583043     0.971055 0.168053         0.656393    0.198318                    0.112057   1.946831
   M02_ElasticNet_Cox    A5_ConvHistory_Pers 0.760446     0.564806     0.969595 0.165463         0.655920    0.196288                    0.103789   1.857410
   M02_ElasticNet_Cox        A6_Pers_Density 0.752876     0.557469     0.969286 0.164233         0.649456    0.196779                    0.096319   1.757503
    M03_DiscreteLogit              A1_Burden 0.701080     0.523249     0.894068 0.168410         0.623601    0.198050                    0.118130   1.468122
    M03_DiscreteLogit         A3_ConvHistory 0.749518     0.564016     0.959633 0.164828         0.640312    0.198340                    0.101382   1.195936
    M03_DiscreteLogit A4_ConvHistory_Density 0.758574     0.590155     0.962850 0.165561         0.639051    0.200941                    0.102148   1.161561
    M03_DiscreteLogit    A5_ConvHistory_Pers 0.751129     0.556844     0.965272 0.158251         0.644411    0.195348                    0.074441   1.077172
    M03_DiscreteLogit        A6_Pers_Density 0.746653     0.568514     0.967734 0.159025         0.634006    0.199594                    0.064443   0.979428
 M03_RegDiscreteLogit              A1_Burden 0.701080     0.523249     0.894068 0.168094         0.623601    0.197742                    0.116963   1.464037
 M03_RegDiscreteLogit         A3_ConvHistory 0.749501     0.564151     0.959633 0.164650         0.640312    0.198376                    0.100207   1.192259
 M03_RegDiscreteLogit A4_ConvHistory_Density 0.758152     0.588616     0.962850 0.165380         0.639524    0.200736                    0.101157   1.156038
 M03_RegDiscreteLogit    A5_ConvHistory_Pers 0.754089     0.560643     0.965272 0.158053         0.645357    0.195029                    0.074755   1.084815
 M03_RegDiscreteLogit        A6_Pers_Density 0.745808     0.566373     0.967734 0.158879         0.632902    0.199477                    0.063546   0.976936
          M04_Cloglog              A1_Burden 0.701080     0.523249     0.894068 0.168275         0.623601    0.197966                    0.117928   1.468919
          M04_Cloglog         A3_ConvHistory 0.747809     0.563030     0.959633 0.165058         0.640155    0.198723                    0.102405   1.209887
          M04_Cloglog A4_ConvHistory_Density 0.757306     0.587801     0.961657 0.165878         0.640155    0.201411                    0.103446   1.174535
          M04_Cloglog    A5_ConvHistory_Pers 0.757161     0.569854     0.965272 0.158422         0.646461    0.195489                    0.077315   1.101288
          M04_Cloglog        A6_Pers_Density 0.748749     0.576041     0.967734 0.159065         0.634794    0.199537                    0.068407   1.009339
       M06_WeibullAFT              A1_Burden 0.701080     0.523249     0.894068 0.173818         0.623601    0.206972                    0.117025   1.920995
       M06_WeibullAFT         A3_ConvHistory 0.757489     0.568809     0.968963 0.165890         0.648668    0.201780                    0.103049   1.581913
       M06_WeibullAFT A4_ConvHistory_Density 0.761014     0.577712     0.967024 0.166894         0.644411    0.204016                    0.104393   1.534017
       M06_WeibullAFT    A5_ConvHistory_Pers 0.720932     0.517362     0.967058 0.161907         0.632745    0.200697                    0.071731   1.263004
       M06_WeibullAFT        A6_Pers_Density 0.710878     0.513660     0.963881 0.163270         0.619975    0.204347                    0.063515   1.131429
      M12_XGBoost_Cox              A1_Burden 0.655761     0.485820     0.852929 0.185260         0.600189    0.207715                    0.124958   1.288736
      M12_XGBoost_Cox         A3_ConvHistory 0.743094     0.559907     0.968395 0.167552         0.662463    0.195609                    0.092727   1.188221
      M12_XGBoost_Cox A4_ConvHistory_Density 0.732828     0.555359     0.973508 0.167675         0.673025    0.194520                    0.085717   1.126937
      M12_XGBoost_Cox    A5_ConvHistory_Pers 0.756933     0.576563     0.980592 0.155168         0.664749    0.188210                    0.051534   1.151146
      M12_XGBoost_Cox        A6_Pers_Density 0.775705     0.638867     0.982710 0.151174         0.665537    0.186883                    0.036959   1.070195
M14_LightGBM_Discrete              A1_Burden 0.682870     0.520641     0.869103 0.170741         0.597351    0.199155                    0.115050   1.339211
M14_LightGBM_Discrete         A3_ConvHistory 0.767113     0.560966     0.967718 0.151335         0.670266    0.186804                    0.075507   1.387402
M14_LightGBM_Discrete A4_ConvHistory_Density 0.739807     0.549256     0.956072 0.158298         0.667507    0.191541                    0.073494   1.165451
M14_LightGBM_Discrete    A5_ConvHistory_Pers 0.768146     0.622340     0.976868 0.145855         0.650008    0.185313                    0.017000   1.016900
M14_LightGBM_Discrete        A6_Pers_Density 0.766112     0.634796     0.970088 0.146856         0.656078    0.186452                    0.012843   0.945456
         M16_DeepSurv              A1_Burden 0.701080     0.523249     0.894068 0.177007         0.623601    0.203054                    0.121321   1.985302
         M16_DeepSurv         A3_ConvHistory 0.746219     0.558334     0.970119 0.169527         0.644254    0.201749                    0.125904   1.730308
         M16_DeepSurv A4_ConvHistory_Density 0.753887     0.579652     0.980619 0.170308         0.637001    0.204186                    0.121876   1.676275
         M16_DeepSurv    A5_ConvHistory_Pers 0.813679     0.692678     0.975669 0.149864         0.670582    0.188107                    0.075522   1.570255
         M16_DeepSurv        A6_Pers_Density 0.792484     0.658723     0.976910 0.149555         0.663487    0.189305                    0.071555   1.452141
   M17_LogisticHazard              A1_Burden 0.691350     0.519588     0.875431 0.171712         0.618714    0.209212                    0.104472   1.248240
   M17_LogisticHazard         A3_ConvHistory 0.738603     0.522808     0.964962 0.179287         0.652767    0.210744                    0.063297   0.625611
   M17_LogisticHazard A4_ConvHistory_Density 0.749237     0.532841     0.978360 0.168851         0.656866    0.202303                    0.044985   0.712954
   M17_LogisticHazard    A5_ConvHistory_Pers 0.774240     0.645551     0.969653 0.153278         0.638893    0.201521                   -0.020374   0.557306
   M17_LogisticHazard        A6_Pers_Density 0.744296     0.567055     0.964709 0.158392         0.642835    0.200338                    0.009890   0.664134
      M23_SurvivalPFN              A1_Burden 0.687570     0.511129     0.881506 0.164719         0.615876    0.198788                    0.108452   1.206266
      M23_SurvivalPFN         A3_ConvHistory 0.719706     0.517058     0.943751 0.176588         0.623286    0.212264                    0.135300   1.183095
      M23_SurvivalPFN A4_ConvHistory_Density 0.736354     0.546741     0.944954 0.170877         0.622497    0.209108                    0.125254   1.200685
      M23_SurvivalPFN    A5_ConvHistory_Pers 0.805692     0.670420     0.967645 0.149272         0.664118    0.191086                    0.102779   1.431183
      M23_SurvivalPFN        A6_Pers_Density 0.787919     0.647248     0.966083 0.147405         0.648668    0.191674                    0.087048   1.304990
```

## 2. Paired Bootstrap Contrasts (2,000 Patient-Clustered Replicates)
```
                model    contrast  delta_auroc  delta_auroc_ci_lo  delta_auroc_ci_hi  delta_brier  p_boot_delta_auroc_gt0
            M01_CoxPH A5_minus_A3    -0.027611          -0.060824       6.747066e-03    -0.004216                  0.1375
            M01_CoxPH A6_minus_A5    -0.009218          -0.026703       1.729471e-02     0.001045                  0.2815
            M01_CoxPH A4_minus_A3     0.006066          -0.018182       2.126417e-02     0.001043                  0.6980
   M02_ElasticNet_Cox A5_minus_A3    -0.006881          -0.023912       6.598854e-03    -0.003359                  0.1450
   M02_ElasticNet_Cox A6_minus_A5    -0.007570          -0.020882       8.400807e-03    -0.001230                  0.2010
   M02_ElasticNet_Cox A4_minus_A3     0.000058          -0.016009       8.089386e-03    -0.000769                  0.5475
    M03_DiscreteLogit A5_minus_A3     0.001611          -0.017905       1.916260e-02    -0.006577                  0.5195
    M03_DiscreteLogit A6_minus_A5    -0.004476          -0.029622       2.700043e-02     0.000774                  0.5350
    M03_DiscreteLogit A4_minus_A3     0.009056          -0.012904       3.088523e-02     0.000732                  0.7560
 M03_RegDiscreteLogit A5_minus_A3     0.004588          -0.017381       1.812264e-02    -0.006597                  0.5860
 M03_RegDiscreteLogit A6_minus_A5    -0.008281          -0.034191       2.426519e-02     0.000826                  0.4750
 M03_RegDiscreteLogit A4_minus_A3     0.008650          -0.016501       3.047389e-02     0.000730                  0.7435
          M04_Cloglog A5_minus_A3     0.009351          -0.010987       2.215773e-02    -0.006636                  0.8295
          M04_Cloglog A6_minus_A5    -0.008411          -0.033989       2.391206e-02     0.000643                  0.4670
          M04_Cloglog A4_minus_A3     0.009497          -0.013426       3.038836e-02     0.000820                  0.7695
       M06_WeibullAFT A5_minus_A3    -0.036557          -0.074409       1.110223e-16    -0.003983                  0.0260
       M06_WeibullAFT A6_minus_A5    -0.010055          -0.029375       1.315952e-02     0.001363                  0.2550
       M06_WeibullAFT A4_minus_A3     0.003525          -0.020404       1.617657e-02     0.001004                  0.5230
      M12_XGBoost_Cox A5_minus_A3     0.013839          -0.025646       3.959937e-02    -0.012384                  0.7350
      M12_XGBoost_Cox A6_minus_A5     0.018772          -0.021031       8.183254e-02    -0.003994                  0.6650
      M12_XGBoost_Cox A4_minus_A3    -0.010267          -0.050026       1.329406e-02     0.000123                  0.2155
M14_LightGBM_Discrete A5_minus_A3     0.001033          -0.091042       8.769385e-02    -0.005480                  0.5315
M14_LightGBM_Discrete A6_minus_A5    -0.002034          -0.042526       2.978514e-02     0.001001                  0.4335
M14_LightGBM_Discrete A4_minus_A3    -0.027306          -0.082698       1.041819e-02     0.006963                  0.1025
         M16_DeepSurv A5_minus_A3     0.067460          -0.019018       1.407795e-01    -0.019664                  0.9125
         M16_DeepSurv A6_minus_A5    -0.021194          -0.038713       9.734301e-03    -0.000308                  0.1160
         M16_DeepSurv A4_minus_A3     0.007668          -0.005386       2.633090e-02     0.000781                  0.8665
   M17_LogisticHazard A5_minus_A3     0.035637          -0.034669       1.400977e-01    -0.026009                  0.7865
   M17_LogisticHazard A6_minus_A5    -0.029944          -0.092682       2.155201e-02     0.005114                  0.1470
   M17_LogisticHazard A4_minus_A3     0.010633          -0.008240       4.590794e-02    -0.010436                  0.9015
      M23_SurvivalPFN A5_minus_A3     0.085986          -0.007183       1.585260e-01    -0.027316                  0.9560
      M23_SurvivalPFN A6_minus_A5    -0.017772          -0.031360       2.505855e-03    -0.001868                  0.0500
      M23_SurvivalPFN A4_minus_A3     0.016649          -0.007691       3.361410e-02    -0.005712                  0.8755
```

## 3. History-Depth Trajectory on Strict Zenodo
```
             model depth_stratum                    arm  n_episodes  n_patients    auroc    brier
M17_LogisticHazard             0         A3_ConvHistory          17          16 0.955142 0.095289
M17_LogisticHazard             0 A4_ConvHistory_Density          17          16 0.932713 0.107051
M17_LogisticHazard             0    A5_ConvHistory_Pers          17          16 0.932713 0.118922
M17_LogisticHazard             0        A6_Pers_Density          17          16 0.932713 0.119197
M17_LogisticHazard             1         A3_ConvHistory          12          12 1.000000 0.147763
M17_LogisticHazard             1 A4_ConvHistory_Density          12          12 1.000000 0.130020
M17_LogisticHazard             1    A5_ConvHistory_Pers          12          12 1.000000 0.141320
M17_LogisticHazard             1        A6_Pers_Density          12          12 1.000000 0.123845
M17_LogisticHazard             2         A3_ConvHistory           7           7      NaN      NaN
M17_LogisticHazard             2    A5_ConvHistory_Pers           7           7      NaN      NaN
M17_LogisticHazard             2        A6_Pers_Density           7           7      NaN      NaN
M17_LogisticHazard           3-5         A3_ConvHistory          17           6 0.531851 0.122063
M17_LogisticHazard           3-5 A4_ConvHistory_Density          17           6 0.598830 0.115694
M17_LogisticHazard           3-5    A5_ConvHistory_Pers          17           6 0.665809 0.112088
M17_LogisticHazard           3-5        A6_Pers_Density          17           6 0.500000 0.120525
M17_LogisticHazard          6-10         A3_ConvHistory          20           4 0.331435 0.200993
M17_LogisticHazard          6-10 A4_ConvHistory_Density          20           4 0.386756 0.161900
M17_LogisticHazard          6-10    A5_ConvHistory_Pers          20           4 0.304021 0.145199
M17_LogisticHazard          6-10        A6_Pers_Density          20           4 0.359342 0.177144
M17_LogisticHazard           >10         A3_ConvHistory          43           4 0.377154 0.237556
M17_LogisticHazard           >10 A4_ConvHistory_Density          43           4 0.388977 0.234416
M17_LogisticHazard           >10    A5_ConvHistory_Pers          43           4 0.757648 0.193693
M17_LogisticHazard           >10        A6_Pers_Density          43           4 0.598086 0.194965
   M23_SurvivalPFN             0         A3_ConvHistory          17          16 0.886662 0.134608
   M23_SurvivalPFN             0 A4_ConvHistory_Density          17          16 0.887855 0.137918
   M23_SurvivalPFN             0    A5_ConvHistory_Pers          17          16 0.842997 0.140510
   M23_SurvivalPFN             0        A6_Pers_Density          17          16 0.865426 0.141064
   M23_SurvivalPFN             1         A3_ConvHistory          12          12 0.914545 0.156681
   M23_SurvivalPFN             1 A4_ConvHistory_Density          12          12 0.886061 0.153458
   M23_SurvivalPFN             1    A5_ConvHistory_Pers          12          12 0.943030 0.146216
   M23_SurvivalPFN             1        A6_Pers_Density          12          12 0.943030 0.145824
   M23_SurvivalPFN             2         A3_ConvHistory           7           7      NaN      NaN
   M23_SurvivalPFN             2 A4_ConvHistory_Density           7           7      NaN      NaN
   M23_SurvivalPFN             2    A5_ConvHistory_Pers           7           7      NaN      NaN
   M23_SurvivalPFN             2        A6_Pers_Density           7           7      NaN      NaN
   M23_SurvivalPFN           3-5         A3_ConvHistory          17           6 0.832199 0.136022
   M23_SurvivalPFN           3-5 A4_ConvHistory_Density          17           6 0.966158 0.125937
   M23_SurvivalPFN           3-5    A5_ConvHistory_Pers          17           6 0.933021 0.120798
   M23_SurvivalPFN           3-5        A6_Pers_Density          17           6 0.933021 0.119972
   M23_SurvivalPFN          6-10         A3_ConvHistory          20           4 0.499165 0.151298
   M23_SurvivalPFN          6-10 A4_ConvHistory_Density          20           4 0.499165 0.150898
   M23_SurvivalPFN          6-10    A5_ConvHistory_Pers          20           4 0.637468 0.131559
   M23_SurvivalPFN          6-10        A6_Pers_Density          20           4 0.554486 0.133920
   M23_SurvivalPFN           >10         A3_ConvHistory          43           4 0.295745 0.233430
   M23_SurvivalPFN           >10 A4_ConvHistory_Density          43           4 0.318578 0.224063
   M23_SurvivalPFN           >10    A5_ConvHistory_Pers          43           4 0.561349 0.174951
   M23_SurvivalPFN           >10        A6_Pers_Density          43           4 0.565270 0.169352
```
