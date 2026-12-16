# Dynamic Termination Prediction & Corrected Risk-Set Time-Varying Cox

## 1. Corrected Predictable Risk-Set Time-Varying Cox (`d10 × log1p(start/3600)`)
```
      cohort_set stratification  n_episodes  n_patients  base_d10_hr  base_d10_ci_lo  base_d10_ci_hi  base_d10_p  tv_d10_x_logstart_hr  tv_ci_lo  tv_ci_hi     tv_p
         4Cohort    CohortStrat         553         117     0.945649        0.788153        1.134616    0.547681              0.976541  0.583773  1.633568 0.927944
         4Cohort   PatientStrat         503          67     1.087301        0.715220        1.652951    0.695314              0.961783  0.154575  5.984333 0.966676
3Cohort_NoZenodo    CohortStrat         452         106     0.955921        0.817625        1.117609    0.571797              0.969676  0.636536  1.477171 0.885985
3Cohort_NoZenodo   PatientStrat         405          59     1.104096        0.788553        1.545905    0.564171              0.904582  0.215705  3.793463 0.890945
```

## 2. Dynamic Next-60m Prediction Across Supported Landmarks (`M03_RegDiscreteLogit`)
```
                cohort_set  landmark_min                          model  n_cohorts          cohorts_included  n_episodes  n_patients  n_events_60m  macro_auroc_corrected  macro_brier_std_corrected  cal_in_large  cal_slope
                   4Cohort             6            01_Elapsed_Baseline          4 IRIDIA|LTAFDB|SHDB|ZENODO         734         217           431               0.500000                   0.280249     -0.004439  -2.222974
                   4Cohort             6         02_Elapsed_Plus_Burden          4 IRIDIA|LTAFDB|SHDB|ZENODO         734         217           431               0.604107                   0.198506     -0.002963   1.056894
                   4Cohort             6        03_Elapsed_Plus_Density          4 IRIDIA|LTAFDB|SHDB|ZENODO         734         217           431               0.657638                   0.192827     -0.028537   1.018673
                   4Cohort             6    04_Elapsed_Plus_PrevDur_Rec          4 IRIDIA|LTAFDB|SHDB|ZENODO         734         217           431               0.688654                   0.180060     -0.030284   1.088685
                   4Cohort             6      05_Elapsed_Plus_PriorTerm          4 IRIDIA|LTAFDB|SHDB|ZENODO         734         217           431               0.642628                   0.233260     -0.044965   0.364924
                   4Cohort             6                 06_Complete_A6          4 IRIDIA|LTAFDB|SHDB|ZENODO         734         217           431               0.708926                   0.177914     -0.048540   0.766321
          3Cohort_NoZenodo             6            01_Elapsed_Baseline          3        IRIDIA|LTAFDB|SHDB         618         201           347               0.500000                   0.318548      0.001955  -1.689564
          3Cohort_NoZenodo             6         02_Elapsed_Plus_Burden          3        IRIDIA|LTAFDB|SHDB         618         201           347               0.565106                   0.224903     -0.018865   1.057413
          3Cohort_NoZenodo             6        03_Elapsed_Plus_Density          3        IRIDIA|LTAFDB|SHDB         618         201           347               0.624253                   0.216294     -0.042994   1.229746
          3Cohort_NoZenodo             6    04_Elapsed_Plus_PrevDur_Rec          3        IRIDIA|LTAFDB|SHDB         618         201           347               0.670651                   0.190006     -0.035094   1.180009
          3Cohort_NoZenodo             6      05_Elapsed_Plus_PriorTerm          3        IRIDIA|LTAFDB|SHDB         618         201           347               0.648569                   0.246740     -0.082760   0.303397
          3Cohort_NoZenodo             6                 06_Complete_A6          3        IRIDIA|LTAFDB|SHDB         618         201           347               0.668123                   0.196493     -0.054422   0.668618
                   4Cohort            15            01_Elapsed_Baseline          4 IRIDIA|LTAFDB|SHDB|ZENODO         503         205           227               0.500000                   0.289055     -0.037485  -2.049603
                   4Cohort            15         02_Elapsed_Plus_Burden          4 IRIDIA|LTAFDB|SHDB|ZENODO         503         205           227               0.583192                   0.236360     -0.023713   0.914737
                   4Cohort            15        03_Elapsed_Plus_Density          4 IRIDIA|LTAFDB|SHDB|ZENODO         503         205           227               0.627578                   0.234566     -0.028214   0.977105
                   4Cohort            15    04_Elapsed_Plus_PrevDur_Rec          4 IRIDIA|LTAFDB|SHDB|ZENODO         503         205           227               0.630578                   0.222613     -0.046785   1.032372
                   4Cohort            15      05_Elapsed_Plus_PriorTerm          4 IRIDIA|LTAFDB|SHDB|ZENODO         503         205           227               0.630949                   0.245035     -0.057571   0.369971
                   4Cohort            15                 06_Complete_A6          4 IRIDIA|LTAFDB|SHDB|ZENODO         503         205           227               0.641419                   0.223557     -0.067091   0.691073
          3Cohort_NoZenodo            15            01_Elapsed_Baseline          3        IRIDIA|LTAFDB|SHDB         429         189           180               0.500000                   0.306298     -0.047500  -1.581551
          3Cohort_NoZenodo            15         02_Elapsed_Plus_Burden          3        IRIDIA|LTAFDB|SHDB         429         189           180               0.547393                   0.255065     -0.049095   0.276863
          3Cohort_NoZenodo            15        03_Elapsed_Plus_Density          3        IRIDIA|LTAFDB|SHDB         429         189           180               0.504352                   0.271795     -0.021211  -0.468809
          3Cohort_NoZenodo            15    04_Elapsed_Plus_PrevDur_Rec          3        IRIDIA|LTAFDB|SHDB         429         189           180               0.590710                   0.231625     -0.054518   1.161454
          3Cohort_NoZenodo            15      05_Elapsed_Plus_PriorTerm          3        IRIDIA|LTAFDB|SHDB         429         189           180               0.624035                   0.256523     -0.081939   0.253558
          3Cohort_NoZenodo            15                 06_Complete_A6          3        IRIDIA|LTAFDB|SHDB         429         189           180               0.584293                   0.245163     -0.085713   0.539208
                   4Cohort            30            01_Elapsed_Baseline          4 IRIDIA|LTAFDB|SHDB|ZENODO         394         197           144               0.500000                   0.278803     -0.055120  -1.883276
                   4Cohort            30         02_Elapsed_Plus_Burden          4 IRIDIA|LTAFDB|SHDB|ZENODO         394         197           144               0.614335                   0.243172     -0.063563   0.672561
                   4Cohort            30        03_Elapsed_Plus_Density          4 IRIDIA|LTAFDB|SHDB|ZENODO         394         197           144               0.613380                   0.243517     -0.065078   0.681379
                   4Cohort            30    04_Elapsed_Plus_PrevDur_Rec          4 IRIDIA|LTAFDB|SHDB|ZENODO         394         197           144               0.625347                   0.239603     -0.073494   0.820556
                   4Cohort            30      05_Elapsed_Plus_PriorTerm          4 IRIDIA|LTAFDB|SHDB|ZENODO         394         197           144               0.566593                   0.255481     -0.066451   0.159538
                   4Cohort            30                 06_Complete_A6          4 IRIDIA|LTAFDB|SHDB|ZENODO         394         197           144               0.582354                   0.253860     -0.101102   0.452891
          3Cohort_NoZenodo            30            01_Elapsed_Baseline          3        IRIDIA|LTAFDB|SHDB         345         183           119               0.500000                   0.287276     -0.071358  -1.539378
          3Cohort_NoZenodo            30         02_Elapsed_Plus_Burden          3        IRIDIA|LTAFDB|SHDB         345         183           119               0.438225                   0.271597     -0.133648  -0.897036
          3Cohort_NoZenodo            30        03_Elapsed_Plus_Density          3        IRIDIA|LTAFDB|SHDB         345         183           119               0.502503                   0.273253     -0.130054  -0.810406
          3Cohort_NoZenodo            30    04_Elapsed_Plus_PrevDur_Rec          3        IRIDIA|LTAFDB|SHDB         345         183           119               0.565126                   0.265194     -0.141627  -0.190311
          3Cohort_NoZenodo            30      05_Elapsed_Plus_PriorTerm          3        IRIDIA|LTAFDB|SHDB         345         183           119               0.515384                   0.273917     -0.078036  -0.779278
          3Cohort_NoZenodo            30                 06_Complete_A6          3        IRIDIA|LTAFDB|SHDB         345         183           119               0.449323                   0.318989     -0.179557  -0.396305
                   4Cohort            60            01_Elapsed_Baseline          4 IRIDIA|LTAFDB|SHDB|ZENODO         295         174            82               0.500000                   0.237151     -0.049858  -1.639431
                   4Cohort            60         02_Elapsed_Plus_Burden          4 IRIDIA|LTAFDB|SHDB|ZENODO         295         174            82               0.582196                   0.214227     -0.025379   0.869720
                   4Cohort            60        03_Elapsed_Plus_Density          4 IRIDIA|LTAFDB|SHDB|ZENODO         295         174            82               0.609744                   0.214223     -0.028816   0.829143
                   4Cohort            60    04_Elapsed_Plus_PrevDur_Rec          4 IRIDIA|LTAFDB|SHDB|ZENODO         295         174            82               0.534453                   0.219913     -0.032813   0.767237
                   4Cohort            60      05_Elapsed_Plus_PriorTerm          4 IRIDIA|LTAFDB|SHDB|ZENODO         295         174            82               0.574418                   0.227656     -0.043694  -0.430353
                   4Cohort            60                 06_Complete_A6          4 IRIDIA|LTAFDB|SHDB|ZENODO         295         174            82               0.569212                   0.220745     -0.032566   0.653328
          3Cohort_NoZenodo            60            01_Elapsed_Baseline          3        IRIDIA|LTAFDB|SHDB         266         162            72               0.500000                   0.243379     -0.065820  -1.392350
          3Cohort_NoZenodo            60         02_Elapsed_Plus_Burden          3        IRIDIA|LTAFDB|SHDB         266         162            72               0.499053                   0.228384     -0.080471  -0.393890
          3Cohort_NoZenodo            60        03_Elapsed_Plus_Density          3        IRIDIA|LTAFDB|SHDB         266         162            72               0.551335                   0.227705     -0.081563   0.045397
          3Cohort_NoZenodo            60    04_Elapsed_Plus_PrevDur_Rec          3        IRIDIA|LTAFDB|SHDB         266         162            72               0.553662                   0.232556     -0.094397   0.219520
          3Cohort_NoZenodo            60      05_Elapsed_Plus_PriorTerm          3        IRIDIA|LTAFDB|SHDB         266         162            72               0.491161                   0.248727     -0.076915  -1.001152
          3Cohort_NoZenodo            60                 06_Complete_A6          3        IRIDIA|LTAFDB|SHDB         266         162            72               0.482729                   0.266787     -0.142177  -0.007642
                   4Cohort           120            01_Elapsed_Baseline          4 IRIDIA|LTAFDB|SHDB|ZENODO         206         142            57               0.500000                   0.219043     -0.034356  -1.801697
                   4Cohort           120         02_Elapsed_Plus_Burden          4 IRIDIA|LTAFDB|SHDB|ZENODO         206         142            57               0.582512                   0.216350      0.003673   0.611430
                   4Cohort           120        03_Elapsed_Plus_Density          4 IRIDIA|LTAFDB|SHDB|ZENODO         206         142            57               0.596748                   0.208920      0.003560   0.806907
                   4Cohort           120    04_Elapsed_Plus_PrevDur_Rec          4 IRIDIA|LTAFDB|SHDB|ZENODO         206         142            57               0.607750                   0.213314      0.032798   0.625700
                   4Cohort           120      05_Elapsed_Plus_PriorTerm          4 IRIDIA|LTAFDB|SHDB|ZENODO         206         142            57               0.497725                   0.218771     -0.034856  -0.103880
                   4Cohort           120                 06_Complete_A6          4 IRIDIA|LTAFDB|SHDB|ZENODO         206         142            57               0.524138                   0.222886     -0.015207   0.286206
          3Cohort_NoZenodo           120            01_Elapsed_Baseline          3        IRIDIA|LTAFDB|SHDB         187         131            53               0.500000                   0.238051     -0.062547  -1.391822
          3Cohort_NoZenodo           120         02_Elapsed_Plus_Burden          3        IRIDIA|LTAFDB|SHDB         187         131            53               0.553469                   0.242611     -0.052360  -0.177335
          3Cohort_NoZenodo           120        03_Elapsed_Plus_Density          3        IRIDIA|LTAFDB|SHDB         187         131            53               0.511286                   0.235688     -0.046782  -0.338127
          3Cohort_NoZenodo           120    04_Elapsed_Plus_PrevDur_Rec          3        IRIDIA|LTAFDB|SHDB         187         131            53               0.591603                   0.236121     -0.017422   0.258933
          3Cohort_NoZenodo           120      05_Elapsed_Plus_PriorTerm          3        IRIDIA|LTAFDB|SHDB         187         131            53               0.499009                   0.242726     -0.062298  -0.887359
          3Cohort_NoZenodo           120                 06_Complete_A6          3        IRIDIA|LTAFDB|SHDB         187         131            53               0.496544                   0.289117     -0.154150  -0.016609
4Cohort_JointMultiLandmark            -1             JOINT_Elapsed_Only          4 IRIDIA|LTAFDB|SHDB|ZENODO        2132         217           941               0.621874                   0.262421           NaN        NaN
4Cohort_JointMultiLandmark            -1      JOINT_Elapsed_Plus_Burden          4 IRIDIA|LTAFDB|SHDB|ZENODO        2132         217           941               0.676827                   0.214797           NaN        NaN
4Cohort_JointMultiLandmark            -1 JOINT_Elapsed_Plus_PrevDur_Rec          4 IRIDIA|LTAFDB|SHDB|ZENODO        2132         217           941               0.685671                   0.204695           NaN        NaN
4Cohort_JointMultiLandmark            -1   JOINT_Elapsed_Plus_PriorTerm          4 IRIDIA|LTAFDB|SHDB|ZENODO        2132         217           941               0.667264                   0.231925           NaN        NaN
4Cohort_JointMultiLandmark            -1          JOINT_Elapsed_Plus_A5          4 IRIDIA|LTAFDB|SHDB|ZENODO        2132         217           941               0.694196                   0.205175           NaN        NaN
```
