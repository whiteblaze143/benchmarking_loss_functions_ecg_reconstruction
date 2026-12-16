# Previous-Episode Duration & Sequential Patient-Recognition Baselines

```
                    baseline_model            estimator  n_features  macro_auroc_corrected  macro_brier_std_corrected  macro_brier_norm_corrected  auroc_ZENODO  brier_std_ZENODO  pooled_auroc  cal_slope  cal_in_large
                  01_Population_KM      M00_KaplanMeier           0               0.500000                   0.280249                    0.280249      0.500000          0.222362      0.270685  -2.238118     -0.005344
                   02_Burden_Alone M03_RegDiscreteLogit           2               0.604107                   0.198506                    0.198506      0.701080          0.164814      0.654681   1.053550     -0.003124
                  03_Density_Alone M03_RegDiscreteLogit           2               0.657638                   0.192827                    0.192827      0.759826          0.159266      0.722809   1.020422     -0.028398
              04_PrevDur_Log_Alone M03_RegDiscreteLogit           2               0.675511                   0.197364                    0.197364      0.718221          0.161865      0.707682   0.889898     -0.016498
           05_PrevDur_ClinicalBins M03_RegDiscreteLogit           4               0.690507                   0.180740                    0.180740      0.725854          0.152839      0.754193   0.998921     -0.018220
         06_Seq_BetaBinomial_Alone   M00_EmpiricalBayes           0               0.652831                   0.238625                    0.238625      0.719511          0.180568      0.678005   0.547139     -0.141887
              07_Seq_ExpandingRate M03_RegDiscreteLogit           3               0.676324                   0.198320                    0.198320      0.687983          0.154529      0.721928   0.849653     -0.028589
          08_Seq_MostRecentOutcome M03_RegDiscreteLogit           2               0.695401                   0.198123                    0.198123      0.765165          0.151182      0.701346   0.871185     -0.025814
              09_Seq_Last3Outcomes M03_RegDiscreteLogit           2               0.698748                   0.195745                    0.195745      0.753490          0.152845      0.727815   0.921010     -0.025052
              10_Seq_Last5Outcomes M03_RegDiscreteLogit           2               0.698049                   0.196268                    0.196268      0.760341          0.152765      0.729424   0.917406     -0.024929
                11_Seq_EWA_History M03_RegDiscreteLogit           2               0.701514                   0.193417                    0.193417      0.796440          0.147056      0.731057   0.932821     -0.025086
         12_PrevDur_plus_BetaBinom M03_RegDiscreteLogit           3               0.713345                   0.179953                    0.179953      0.752043          0.152692      0.779613   0.995578     -0.022611
        13_Hier_RE_Online_Discrete      HierRE_Discrete           7               0.734153                   0.178214                    0.178214      0.770228          0.161085      0.807892   0.570670     -0.045473
             14_A3_ConvHistory_M17   M17_LogisticHazard           7               0.694533                   0.190454                    0.190454      0.738603          0.175922      0.776946   0.743482     -0.035548
                15_A5_ConvPers_M17   M17_LogisticHazard          11               0.736462                   0.171439                    0.171439      0.773818          0.147006      0.814090   0.810006     -0.034862
       16_A5_plus_TimeMonStart_M17   M17_LogisticHazard          12               0.734636                   0.195002                    0.195002      0.765828          0.242500      0.787015   0.643282     -0.016981
17_NEGCTRL_DepthMatched_Shuffle_A5   M17_LogisticHazard          11               0.711962                        NaN                         NaN           NaN               NaN           NaN        NaN           NaN
```
