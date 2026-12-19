# Stage V — Exhaustive 128 Feature-Family Ablations, T-Decomposition & Density Availability

## 1. Top 5 Feature-Family Subsets (`2^7 = 128`, 14 Cached Training Subsets) — `M17_LogisticHazard`
```
family_subset  n_families  loco_macro_auroc  loco_auroc_ZENODO  mean_50part_auroc
          D+T           2          0.754740           0.792205           0.715123
        D+L+T           3          0.751962           0.792004           0.705330
        C+D+T           3          0.751951           0.802805           0.709617
        D+T+F           3          0.751354           0.803159           0.715705
      B+D+T+F           4          0.751338           0.774804           0.716818
```

## 2. Top 5 Feature-Family Subsets — `M03_RegDiscreteLogit`
```
family_subset  n_families  loco_macro_auroc  loco_auroc_ZENODO  mean_50part_auroc
      C+R+D+T           4          0.729578           0.758353           0.738042
      B+C+D+T           4          0.729490           0.756923           0.728310
        C+D+T           3          0.728778           0.752681           0.738892
      C+D+L+T           4          0.727624           0.753118           0.716271
    B+C+R+D+T           5          0.727046           0.754075           0.725010
```

## 3. Termination-History (`T`) Decomposition (`M17` & `M03`)
```
               model                  t_variant  loco_macro_auroc  auroc_ZENODO
M03_RegDiscreteLogit                  T_none_A3          0.709833      0.749501
M03_RegDiscreteLogit      T_only_resolved_count          0.702170      0.720173
M03_RegDiscreteLogit          T_only_term_count          0.701740      0.713750
M03_RegDiscreteLogit       T_only_nonterm_count          0.716228      0.781338
M03_RegDiscreteLogit T_term_plus_nonterm_counts          0.717607      0.763540
M03_RegDiscreteLogit       T_only_raw_rate_fill          0.723114      0.757143
M03_RegDiscreteLogit             T_only_eb_prob          0.722663      0.761397
M03_RegDiscreteLogit    T_resolved_plus_eb_prob          0.719015      0.749883
M03_RegDiscreteLogit             T_log1p_counts          0.723435      0.749021
M03_RegDiscreteLogit                  T_full_A5          0.719238      0.754089
  M17_LogisticHazard                  T_none_A3          0.693506      0.738603
  M17_LogisticHazard      T_only_resolved_count          0.705847      0.736699
  M17_LogisticHazard          T_only_term_count          0.706879      0.720549
  M17_LogisticHazard       T_only_nonterm_count          0.707324      0.784680
  M17_LogisticHazard T_term_plus_nonterm_counts          0.730560      0.789530
  M17_LogisticHazard       T_only_raw_rate_fill          0.721209      0.745914
  M17_LogisticHazard             T_only_eb_prob          0.721491      0.747661
  M17_LogisticHazard    T_resolved_plus_eb_prob          0.730851      0.763045
  M17_LogisticHazard             T_log1p_counts          0.736107      0.754641
  M17_LogisticHazard                  T_full_A5          0.736897      0.774240
```

## 4. Density-Availability Ablation
```
                    stratum           indicator_mode                model                    arm  n_episodes  n_patients  loco_macro_auroc  auroc_ZENODO
           Full_Cohort_n734                 standard M03_RegDiscreteLogit         A3_ConvHistory         734         217          0.709833      0.749501
           Full_Cohort_n734    without_def_indicator M03_RegDiscreteLogit A4_ConvHistory_Density         734         217          0.703038      0.758152
           Full_Cohort_n734 with_has_defined_density M03_RegDiscreteLogit A4_ConvHistory_Density         734         217          0.703387      0.759438
           Full_Cohort_n734                 standard M03_RegDiscreteLogit    A5_ConvHistory_Pers         734         217          0.719238      0.754089
           Full_Cohort_n734    without_def_indicator M03_RegDiscreteLogit        A6_Pers_Density         734         217          0.708926      0.745808
           Full_Cohort_n734 with_has_defined_density M03_RegDiscreteLogit        A6_Pers_Density         734         217          0.709590      0.746676
           Full_Cohort_n734                 standard   M17_LogisticHazard         A3_ConvHistory         734         217          0.693506      0.738603
           Full_Cohort_n734    without_def_indicator   M17_LogisticHazard A4_ConvHistory_Density         734         217          0.696412      0.749237
           Full_Cohort_n734 with_has_defined_density   M17_LogisticHazard A4_ConvHistory_Density         734         217          0.699810      0.749602
           Full_Cohort_n734                 standard   M17_LogisticHazard    A5_ConvHistory_Pers         734         217          0.736897      0.774240
           Full_Cohort_n734    without_def_indicator   M17_LogisticHazard        A6_Pers_Density         734         217          0.719830      0.744296
           Full_Cohort_n734 with_has_defined_density   M17_LogisticHazard        A6_Pers_Density         734         217          0.730033      0.757730
  Defined_Density_Only_n553                 standard M03_RegDiscreteLogit         A3_ConvHistory         553         117          0.621219      0.569213
  Defined_Density_Only_n553                 standard M03_RegDiscreteLogit A4_ConvHistory_Density         553         117          0.614002      0.598285
  Defined_Density_Only_n553                 standard M03_RegDiscreteLogit    A5_ConvHistory_Pers         553         117          0.634379      0.591908
  Defined_Density_Only_n553                 standard M03_RegDiscreteLogit        A6_Pers_Density         553         117          0.610159      0.567812
  Defined_Density_Only_n553                 standard   M17_LogisticHazard         A3_ConvHistory         553         117          0.609904      0.568026
  Defined_Density_Only_n553                 standard   M17_LogisticHazard A4_ConvHistory_Density         553         117          0.605114      0.586779
  Defined_Density_Only_n553                 standard   M17_LogisticHazard    A5_ConvHistory_Pers         553         117          0.645812      0.599992
  Defined_Density_Only_n553                 standard   M17_LogisticHazard        A6_Pers_Density         553         117          0.638254      0.553382
Zero_Burden_or_Missing_n181                 standard M03_RegDiscreteLogit         A3_ConvHistory         181         137               NaN      0.916667
Zero_Burden_or_Missing_n181                 standard M03_RegDiscreteLogit A4_ConvHistory_Density         181         137               NaN      0.916667
Zero_Burden_or_Missing_n181                 standard M03_RegDiscreteLogit    A5_ConvHistory_Pers         181         137               NaN      0.916667
Zero_Burden_or_Missing_n181                 standard M03_RegDiscreteLogit        A6_Pers_Density         181         137               NaN      0.916667
Zero_Burden_or_Missing_n181                 standard   M17_LogisticHazard         A3_ConvHistory         181         137               NaN      0.916667
Zero_Burden_or_Missing_n181                 standard   M17_LogisticHazard A4_ConvHistory_Density         181         137               NaN      0.625000
Zero_Burden_or_Missing_n181                 standard   M17_LogisticHazard    A5_ConvHistory_Pers         181         137               NaN      0.500000
Zero_Burden_or_Missing_n181                 standard   M17_LogisticHazard        A6_Pers_Density         181         137               NaN      0.500000
```
