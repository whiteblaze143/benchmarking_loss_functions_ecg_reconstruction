# Matched-Window, Missingness-Assignment & Within–Between Multiday Cox Report

Principal exploratory extended-history analysis uses **48h at `>= 95%` known-rhythm coverage** (chronological elapsed window `W`), retaining `100%` complete coverage as strict reference. Unknown rhythm during ongoing AF is always treated as right censoring, never termination.

## 1. 48h Missing-Rhythm Assignment, Coverage Threshold & Contiguous Gap Sensitivity
```
              axis                       setting  n_episodes  n_patients  n_events  hr_cohort_strat    ci_lo    ci_hi        p  hr_pt_strat  pt_ci_lo  pt_ci_hi     pt_p
missing_assignment          unk_as_nonaf_chronoW         163          33       138         0.880687 0.805456 0.962944 0.005290     1.010270  0.914441  1.116141 0.840740
missing_assignment             unk_as_af_chronoW         168          35       142         0.874207 0.793704 0.962876 0.006381     0.990142  0.911079  1.076065 0.815496
missing_assignment unk_agree_bridge_300s_chronoW         163          33       138         0.880737 0.805526 0.962970 0.005295     1.010824  0.914715  1.117032 0.832725
missing_assignment                  known_concat         163          33       138         0.880003 0.805001 0.961992 0.004915     1.010161  0.914197  1.116199 0.842641
coverage_threshold                         90pct         163          33       138         0.880687 0.805456 0.962944 0.005290          NaN       NaN       NaN      NaN
coverage_threshold                         95pct         163          33       138         0.880687 0.805456 0.962944 0.005290          NaN       NaN       NaN      NaN
coverage_threshold                      97.22pct         161          33       137         0.884185 0.809840 0.965354 0.006017          NaN       NaN       NaN      NaN
coverage_threshold                         99pct         147          31       129         0.888435 0.809910 0.974574 0.012228          NaN       NaN       NaN      NaN
coverage_threshold                        100pct          29          19        22         1.026838 0.818748 1.287817 0.818700          NaN       NaN       NaN      NaN
    max_contig_gap                   max_gap_30s          50          21        41         0.963232 0.846038 1.096661 0.571417          NaN       NaN       NaN      NaN
    max_contig_gap                   max_gap_60s          50          21        41         0.963232 0.846038 1.096661 0.571417          NaN       NaN       NaN      NaN
    max_contig_gap               max_gap_300s_5m         162          32       138         0.887043 0.810643 0.970644 0.009097          NaN       NaN       NaN      NaN
    max_contig_gap              max_gap_900s_15m         163          33       138         0.880687 0.805456 0.962944 0.005290          NaN       NaN       NaN      NaN
```

## 2. Matched-Window Cox (`6h vs 12h/24h/48h/72h/120h`)
```
     coverage_regime            comparison window_evaluated                    model                  status  n_episodes  n_patients        hr    ci_lo      ci_hi            p                extra_info
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h           1_Density_Only                      OK         456          95  0.961736 0.907907   1.018755 1.842847e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h             2_Burden_Adj                      OK         456          95  0.959852 0.897264   1.026805 2.336163e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h   3_PrevDur_Recovery_Adj                      OK         456          95  0.971643 0.905313   1.042833 4.252190e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h           4_ConvHist_Adj                      OK         456          95  1.041401 0.964761   1.124129 2.982735e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h 5_PatientStrat_BurdenAdj                      OK         418          58  1.097575 1.018112   1.183241 1.517727e-02 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h        7a_Mundlak_Within                      OK         456          95  1.052535 0.984097   1.125733 1.355284e-01          p_diff=0.0004637
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h       7b_Mundlak_Between                      OK         456          95  0.899299 0.816071   0.991016 3.218182e-02          p_diff=0.0004637
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h           1_Density_Only                      OK         456          95  0.955918 0.901129   1.014038 1.343704e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h             2_Burden_Adj                      OK         456          95  0.945006 0.880848   1.013837 1.148170e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h   3_PrevDur_Recovery_Adj                      OK         456          95  0.953859 0.887215   1.025510 2.011321e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h           4_ConvHist_Adj                      OK         456          95  0.981962 0.915666   1.053058 6.097689e-01 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h 5_PatientStrat_BurdenAdj                      OK         418          58  1.096239 1.016884   1.181787 1.654273e-02 IRIDIA|LTAFDB|SHDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h        7a_Mundlak_Within                      OK         456          95  1.056633 0.993550   1.123722 7.943401e-02           p_diff=3.75e-05
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h       7b_Mundlak_Between                      OK         456          95  0.880670 0.799860   0.969643 9.659347e-03           p_diff=3.75e-05
   95pct_ChronoNonAF     Matched_6h_vs_12h               6h   6_Joint_Short_and_Long                      OK         456          95  0.979507 0.924079   1.038259 4.859954e-01                     joint
   95pct_ChronoNonAF     Matched_6h_vs_12h              12h   6_Joint_Short_and_Long                      OK         456          95  0.937597 0.876905   1.002490 5.913843e-02                     joint
   95pct_ChronoNonAF Natural_Unmatched_12h              12h             2_Burden_Adj                      OK         483         108  0.941679 0.878121   1.009838 9.190668e-02               natural_pop
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h           1_Density_Only                      OK         175          27  0.891267 0.770744   1.030636 1.204459e-01      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h             2_Burden_Adj                      OK         175          27  0.903708 0.768717   1.062404 2.199615e-01      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h   3_PrevDur_Recovery_Adj                      OK         175          27  0.905736 0.770069   1.065306 2.317446e-01      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h           4_ConvHist_Adj                      OK         175          27  0.915241 0.787431   1.063797 2.484523e-01      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h 5_PatientStrat_BurdenAdj                      OK         166          19  1.030743 0.918675   1.156482 6.061292e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h        7a_Mundlak_Within                      OK         175          27  0.972246 0.882136   1.071561 5.705831e-01          p_diff=2.495e-05
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h       7b_Mundlak_Between                      OK         175          27  0.654680 0.509492   0.841243 9.284150e-04          p_diff=2.495e-05
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h           1_Density_Only                      OK         175          27  0.894849 0.805514   0.994091 3.841034e-02      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h             2_Burden_Adj                      OK         175          27  0.895329 0.804214   0.996766 4.347166e-02      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h   3_PrevDur_Recovery_Adj                      OK         175          27  0.898730 0.802024   1.007097 6.602534e-02      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h           4_ConvHist_Adj                      OK         175          27  0.895327 0.816976   0.981193 1.796428e-02      IRIDIA|LTAFDB|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h 5_PatientStrat_BurdenAdj                      OK         166          19  0.976681 0.881901   1.081647 6.505192e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h        7a_Mundlak_Within                      OK         175          27  0.985681 0.918817   1.057411 6.873825e-01           p_diff=0.006738
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h       7b_Mundlak_Between                      OK         175          27  0.811508 0.684511   0.962065 1.615563e-02           p_diff=0.006738
   95pct_ChronoNonAF     Matched_6h_vs_24h               6h   6_Joint_Short_and_Long                      OK         175          27  0.925727 0.811152   1.056485 2.522604e-01                     joint
   95pct_ChronoNonAF     Matched_6h_vs_24h              24h   6_Joint_Short_and_Long                      OK         175          27  0.886143 0.805813   0.974482 1.266138e-02                     joint
   95pct_ChronoNonAF Natural_Unmatched_24h              24h             2_Burden_Adj                      OK         203          36  0.868213 0.784501   0.960857 6.297129e-03               natural_pop
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h           1_Density_Only                      OK         135          21  0.909235 0.764350   1.081582 2.826246e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h             2_Burden_Adj                      OK         135          21  0.922716 0.760546   1.119466 4.147109e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h   3_PrevDur_Recovery_Adj                      OK         135          21  0.925913 0.763817   1.122408 4.330718e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h           4_ConvHist_Adj                      OK         135          21  0.930633 0.785358   1.102782 4.064333e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h 5_PatientStrat_BurdenAdj                      OK         130          16  1.071345 0.936482   1.225630 3.153965e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h        7a_Mundlak_Within                      OK         135          21  0.980837 0.866953   1.109681 7.586393e-01           p_diff=0.000368
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h       7b_Mundlak_Between                      OK         135          21  0.669668 0.481761   0.930866 1.701611e-02           p_diff=0.000368
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h           1_Density_Only                      OK         135          21  0.904658 0.832589   0.982966 1.799982e-02             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h             2_Burden_Adj                      OK         135          21  0.909868 0.824298   1.004321 6.087049e-02             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h   3_PrevDur_Recovery_Adj                      OK         135          21  0.910685 0.823905   1.006605 6.707887e-02             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h           4_ConvHist_Adj                      OK         135          21  0.917894 0.840159   1.002823 5.775358e-02             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h 5_PatientStrat_BurdenAdj                      OK         130          16  0.995673 0.918461   1.079375 9.161348e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h        7a_Mundlak_Within                      OK         135          21  0.941637 0.873099   1.015556 1.188417e-01             p_diff=0.4903
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h       7b_Mundlak_Between                      OK         135          21  0.890369 0.764073   1.037540 1.367995e-01             p_diff=0.4903
   95pct_ChronoNonAF     Matched_6h_vs_48h               6h   6_Joint_Short_and_Long                      OK         135          21  0.961021 0.798109   1.157188 6.748332e-01                     joint
   95pct_ChronoNonAF     Matched_6h_vs_48h              48h   6_Joint_Short_and_Long                      OK         135          21  0.885759 0.814730   0.962981 4.448025e-03                     joint
   95pct_ChronoNonAF Natural_Unmatched_48h              48h             2_Burden_Adj                      OK         163          33  0.880687 0.805456   0.962944 5.289860e-03               natural_pop
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h           1_Density_Only                      OK          98          15  0.948768 0.814626   1.105000 4.989101e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h             2_Burden_Adj                      OK          98          15  0.979938 0.849837   1.129957 7.803602e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h   3_PrevDur_Recovery_Adj                      OK          98          15  0.986722 0.860953   1.130862 8.476205e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h           4_ConvHist_Adj                      OK          98          15  0.985547 0.861559   1.127378 8.319284e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h 5_PatientStrat_BurdenAdj                      OK          95          12  1.104431 0.974994   1.251052 1.183318e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h        7a_Mundlak_Within                      OK          98          15  1.013671 0.895005   1.148070 8.307385e-01            p_diff=0.05245
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h       7b_Mundlak_Between                      OK          98          15  0.786434 0.560514   1.103413 1.643917e-01            p_diff=0.05245
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h           1_Density_Only                      OK          98          15  0.946619 0.872396   1.027158 1.879052e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h             2_Burden_Adj                      OK          98          15  0.934305 0.849801   1.027213 1.600522e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h   3_PrevDur_Recovery_Adj                      OK          98          15  0.923638 0.831111   1.026465 1.402191e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h           4_ConvHist_Adj                      OK          98          15  0.924669 0.836001   1.022740 1.278072e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h 5_PatientStrat_BurdenAdj                      OK          95          12  1.107755 0.958027   1.280883 1.672018e-01             IRIDIA|ZENODO
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h        7a_Mundlak_Within                      OK          98          15  0.989909 0.836249   1.171803 9.061864e-01             p_diff=0.4224
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h       7b_Mundlak_Between                      OK          98          15  0.911688 0.785968   1.057519 2.219816e-01             p_diff=0.4224
   95pct_ChronoNonAF     Matched_6h_vs_72h               6h   6_Joint_Short_and_Long                      OK          98          15  0.998687 0.876416   1.138017 9.842696e-01                     joint
   95pct_ChronoNonAF     Matched_6h_vs_72h              72h   6_Joint_Short_and_Long                      OK          98          15  0.838681 0.726475   0.968218 1.636128e-02                     joint
   95pct_ChronoNonAF Natural_Unmatched_72h              72h             2_Burden_Adj                      OK         117          24  0.880067 0.799007   0.969349 9.557257e-03               natural_pop
   95pct_ChronoNonAF    Matched_6h_vs_120h               6h           1_Density_Only              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h               6h             2_Burden_Adj              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h               6h   3_PrevDur_Recovery_Adj              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h               6h           4_ConvHist_Adj              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h               6h 5_PatientStrat_BurdenAdj                      OK          34           4  1.246251 1.007644   1.541361 4.233380e-02                    ZENODO
   95pct_ChronoNonAF    Matched_6h_vs_120h             120h           1_Density_Only              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h             120h             2_Burden_Adj              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h             120h   3_PrevDur_Recovery_Adj              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h             120h           4_ConvHist_Adj              INFEASIBLE          36           6       NaN      NaN        NaN          NaN                       NaN
   95pct_ChronoNonAF    Matched_6h_vs_120h             120h 5_PatientStrat_BurdenAdj                      OK          34           4  0.683696 0.256003   1.825919 4.480419e-01                    ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h           1_Density_Only                      OK         130          21  0.894749 0.738278   1.084383 2.568055e-01             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h             2_Burden_Adj                      OK         130          21  0.907947 0.736144   1.119846 3.668752e-01             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h   3_PrevDur_Recovery_Adj                      OK         130          21  0.910350 0.738085   1.122819 3.801544e-01             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h           4_ConvHist_Adj                      OK         130          21  0.913820 0.754829   1.106301 3.554278e-01             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h 5_PatientStrat_BurdenAdj                      OK         124          15  1.061275 0.918879   1.225738 4.184786e-01             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h        7a_Mundlak_Within                      OK         130          21  0.989931 0.857646   1.142621 8.900252e-01          p_diff=3.903e-06
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h       7b_Mundlak_Between                      OK         130          21  0.592644 0.480689   0.730674 9.708458e-07          p_diff=3.903e-06
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h           1_Density_Only                      OK         130          21  0.903833 0.830546   0.983588 1.910017e-02             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h             2_Burden_Adj                      OK         130          21  0.909993 0.822141   1.007232 6.862428e-02             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h   3_PrevDur_Recovery_Adj                      OK         130          21  0.909236 0.818972   1.009449 7.447291e-02             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h           4_ConvHist_Adj                      OK         130          21  0.918722 0.841287   1.003285 5.916061e-02             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h 5_PatientStrat_BurdenAdj                      OK         124          15  0.993658 0.914947   1.079140 8.798973e-01             IRIDIA|ZENODO
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h        7a_Mundlak_Within                      OK         130          21  0.947718 0.877650   1.023379 1.705978e-01             p_diff=0.4178
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h       7b_Mundlak_Between                      OK         130          21  0.886507 0.756751   1.038511 1.357011e-01             p_diff=0.4178
97.22pct_ChronoNonAF     Matched_6h_vs_48h               6h   6_Joint_Short_and_Long                      OK         130          21  0.948298 0.773541   1.162536 6.094744e-01                     joint
97.22pct_ChronoNonAF     Matched_6h_vs_48h              48h   6_Joint_Short_and_Long                      OK         130          21  0.889238 0.820472   0.963767 4.253136e-03                     joint
97.22pct_ChronoNonAF Natural_Unmatched_48h              48h             2_Burden_Adj                      OK         161          33  0.884185 0.809840   0.965354 6.016898e-03               natural_pop
       100pct_Strict     Matched_6h_vs_12h               6h           1_Density_Only                      OK         372          91  0.984381 0.936919   1.034248 5.323845e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h               6h             2_Burden_Adj                      OK         372          91  0.983656 0.928934   1.041601 5.725556e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h               6h   3_PrevDur_Recovery_Adj                      OK         372          91  0.996579 0.939523   1.057101 9.093055e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h               6h           4_ConvHist_Adj                      OK         372          91  1.084222 1.005359   1.169272 3.584304e-02 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h               6h 5_PatientStrat_BurdenAdj                      OK         335          54  1.163311 1.087995   1.243841 9.440313e-06 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h               6h        7a_Mundlak_Within                      OK         372          91  1.097660 1.037459   1.161353 1.204351e-03          p_diff=0.0004541
       100pct_Strict     Matched_6h_vs_12h               6h       7b_Mundlak_Between                      OK         372          91  0.919673 0.847833   0.997600 4.360091e-02          p_diff=0.0004541
       100pct_Strict     Matched_6h_vs_12h              12h           1_Density_Only                      OK         372          91  0.979736 0.932248   1.029642 4.193097e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h              12h             2_Burden_Adj                      OK         372          91  0.971970 0.913565   1.034110 3.685572e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h              12h   3_PrevDur_Recovery_Adj                      OK         372          91  0.984368 0.922627   1.050242 6.335595e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h              12h           4_ConvHist_Adj                      OK         372          91  1.025116 0.952701   1.103034 5.069139e-01 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h              12h 5_PatientStrat_BurdenAdj                      OK         335          54  1.131063 1.034817   1.236260 6.641848e-03 IRIDIA|LTAFDB|SHDB|ZENODO
       100pct_Strict     Matched_6h_vs_12h              12h        7a_Mundlak_Within                      OK         372          91  1.077934 1.003553   1.157828 3.966475e-02            p_diff=0.00174
       100pct_Strict     Matched_6h_vs_12h              12h       7b_Mundlak_Between                      OK         372          91  0.918745 0.846301   0.997391 4.314002e-02            p_diff=0.00174
       100pct_Strict     Matched_6h_vs_12h               6h   6_Joint_Short_and_Long                      OK         372          91  0.995180 0.936030   1.058069 8.771855e-01                     joint
       100pct_Strict     Matched_6h_vs_12h              12h   6_Joint_Short_and_Long                      OK         372          91  0.963842 0.899419   1.032881 2.967619e-01                     joint
       100pct_Strict Natural_Unmatched_12h              12h             2_Burden_Adj                      OK         395         103  0.968587 0.910477   1.030407 3.119713e-01               natural_pop
       100pct_Strict     Matched_6h_vs_24h               6h           1_Density_Only                      OK          68          19  0.973564 0.868201   1.091714 6.466262e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h               6h             2_Burden_Adj                      OK          68          19  0.986777 0.882218   1.103727 8.158074e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h               6h   3_PrevDur_Recovery_Adj                      OK          68          19  0.990107 0.883300   1.109829 8.644494e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h               6h           4_ConvHist_Adj                      OK          68          19  0.936075 0.805436   1.087903 3.890226e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h               6h 5_PatientStrat_BurdenAdj                      OK          62          13  1.036978 0.877590   1.225315 6.697761e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h               6h        7a_Mundlak_Within                      OK          68          19  1.063126 0.968679   1.166781 1.971873e-01            p_diff=0.08586
       100pct_Strict     Matched_6h_vs_24h               6h       7b_Mundlak_Between                      OK          68          19  0.762307 0.583755   0.995471 4.622464e-02            p_diff=0.08586
       100pct_Strict     Matched_6h_vs_24h              24h           1_Density_Only                      OK          68          19  1.018422 0.944296   1.098367 6.358951e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h              24h             2_Burden_Adj                      OK          68          19  1.019965 0.942981   1.103233 6.215103e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h              24h   3_PrevDur_Recovery_Adj                      OK          68          19  1.062693 0.952929   1.185100 2.743152e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h              24h           4_ConvHist_Adj                      OK          68          19  1.058185 0.938180   1.193540 3.570999e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h              24h 5_PatientStrat_BurdenAdj                      OK          62          13  1.077485 0.944606   1.229057 2.664144e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_24h              24h        7a_Mundlak_Within                      OK          68          19  1.047658 0.929176   1.181249 4.470500e-01             p_diff=0.6155
       100pct_Strict     Matched_6h_vs_24h              24h       7b_Mundlak_Between                      OK          68          19  0.990591 0.870820   1.126835 8.856691e-01             p_diff=0.6155
       100pct_Strict     Matched_6h_vs_24h               6h   6_Joint_Short_and_Long                      OK          68          19  0.983113 0.877951   1.100872 7.679517e-01                     joint
       100pct_Strict     Matched_6h_vs_24h              24h   6_Joint_Short_and_Long                      OK          68          19  1.020807 0.938220   1.110665 6.323341e-01                     joint
       100pct_Strict Natural_Unmatched_24h              24h             2_Burden_Adj                      OK          87          27  0.963143 0.895874   1.035463 3.093378e-01               natural_pop
       100pct_Strict     Matched_6h_vs_48h               6h           1_Density_Only                      OK          15           9  0.997329 0.571201   1.741356 9.924951e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h               6h             2_Burden_Adj                      OK          15           9  0.966337 0.552401   1.690455 9.044748e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h               6h   3_PrevDur_Recovery_Adj                      OK          15           9  0.972777 0.450642   2.099880 9.439525e-01             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h               6h           4_ConvHist_Adj                      OK          15           9 16.026184 1.600481 160.475830 1.827004e-02             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h               6h 5_PatientStrat_BurdenAdj              INFEASIBLE          12           6       NaN      NaN        NaN          NaN                       NaN
       100pct_Strict     Matched_6h_vs_48h               6h        7a_Mundlak_Within                      OK          15           9  2.889310 1.593687   5.238236 4.735121e-04             p_diff=0.1236
       100pct_Strict     Matched_6h_vs_48h               6h       7b_Mundlak_Between                      OK          15           9  0.301252 0.049732   1.824835 1.917170e-01             p_diff=0.1236
       100pct_Strict     Matched_6h_vs_48h              48h           1_Density_Only                      OK          15           9  1.576608 1.021271   2.433920 3.987829e-02             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h              48h             2_Burden_Adj                      OK          15           9  3.072600 1.051793   8.975977 4.013826e-02             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h              48h   3_PrevDur_Recovery_Adj                      OK          15           9  2.915651 0.990397   8.583447 5.207851e-02             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h              48h           4_ConvHist_Adj                      OK          15           9  6.229084 1.343937  28.871499 1.939832e-02             IRIDIA|ZENODO
       100pct_Strict     Matched_6h_vs_48h              48h 5_PatientStrat_BurdenAdj              INFEASIBLE          12           6       NaN      NaN        NaN          NaN                       NaN
       100pct_Strict     Matched_6h_vs_48h              48h        7a_Mundlak_Within                      OK          15           9  2.862245 1.107144   7.399618 3.000412e-02              p_diff=0.919
       100pct_Strict     Matched_6h_vs_48h              48h       7b_Mundlak_Between                      OK          15           9  3.084093 1.084082   8.773904 3.474248e-02              p_diff=0.919
       100pct_Strict     Matched_6h_vs_48h               6h   6_Joint_Short_and_Long                      OK          15           9  1.254809 0.654158   2.406981 4.946192e-01                     joint
       100pct_Strict     Matched_6h_vs_48h              48h   6_Joint_Short_and_Long                      OK          15           9  2.718446 1.258991   5.869736 1.088289e-02                     joint
       100pct_Strict Natural_Unmatched_48h              48h             2_Burden_Adj                      OK          29          19  1.026838 0.818748   1.287817 8.186997e-01               natural_pop
       100pct_Strict     Matched_6h_vs_72h               72                      ALL INFEASIBLE_SMALL_SAMPLE           3           2       NaN      NaN        NaN          NaN                       NaN
```
