# Stage II — 15-Cohort-Subset Association Synthesis (`S0–S17`)

## 1. 4-Cohort Pooled vs 3-Cohort Reference vs Zenodo Alone (Strict `gap = 10 s`)
- **4-Cohort `S2_BurdenAdj_Cox` (`n=553`, `117` pts):** HR = 0.939 (95% CI 0.892–0.987, `p = 0.0139`)
- **4-Cohort `S3_ConvHistoryAdj_Cox` (`n=553`):** HR = 1.022 (95% CI 0.957–1.092, `p = 0.5137`)
- **Zenodo Alone `S2_BurdenAdj_Cox` (`n=101`, `11` pts):** HR = 0.882 (95% CI 0.734–1.061, `p = 0.1824`)
- **Zenodo Alone `S3_ConvHistoryAdj_Cox` (`n=101`):** HR = 0.964 (95% CI 0.812–1.143, `p = 0.6723`)
- **4-Cohort `S8_Mundlak_BurdenAdj`:** Within-patient HR = 1.046 (`p = 0.0907`), Between-patient HR = 0.842 (`p = 0.0001`), difference `p = 0.0000`

## 2. All 15 Nonempty Subsets (`S2_BurdenAdj_Cox` & `S3_ConvHistoryAdj_Cox`, Strict)
```
                   subset              model_id  n_episodes  n_patients  effect_per_0p10    ci_lo    ci_hi  p_value
                   IRIDIA      S2_BurdenAdj_Cox          80          37         0.961584 0.836169 1.105809 0.582724
                   IRIDIA S3_ConvHistoryAdj_Cox          80          37         0.997798 0.803978 1.238344 0.984042
                   LTAFDB      S2_BurdenAdj_Cox         254          36         0.949595 0.888543 1.014841 0.127141
                   LTAFDB S3_ConvHistoryAdj_Cox         254          36         1.163186 1.073280 1.260622 0.000230
                     SHDB      S2_BurdenAdj_Cox         118          33         0.938145 0.853694 1.030951 0.184617
                     SHDB S3_ConvHistoryAdj_Cox         118          33         0.929256 0.834934 1.034233 0.179075
                   ZENODO      S2_BurdenAdj_Cox         101          11         0.882073 0.733511 1.060725 0.182366
                   ZENODO S3_ConvHistoryAdj_Cox         101          11         0.963777 0.812302 1.143498 0.672347
            IRIDIA+LTAFDB      S2_BurdenAdj_Cox         334          73         0.947686 0.892475 1.006312 0.079337
            IRIDIA+LTAFDB S3_ConvHistoryAdj_Cox         334          73         1.110983 1.026568 1.202339 0.009045
              IRIDIA+SHDB      S2_BurdenAdj_Cox         198          70         0.938865 0.860234 1.024683 0.157478
              IRIDIA+SHDB S3_ConvHistoryAdj_Cox         198          70         0.926150 0.843650 1.016719 0.107031
            IRIDIA+ZENODO      S2_BurdenAdj_Cox         181          48         0.900585 0.789237 1.027642 0.119932
            IRIDIA+ZENODO S3_ConvHistoryAdj_Cox         181          48         0.952801 0.836989 1.084639 0.464642
              LTAFDB+SHDB      S2_BurdenAdj_Cox         372          69         0.947386 0.897426 1.000128 0.050540
              LTAFDB+SHDB S3_ConvHistoryAdj_Cox         372          69         1.054449 0.974669 1.140759 0.186564
            LTAFDB+ZENODO      S2_BurdenAdj_Cox         355          47         0.939001 0.881034 1.000783 0.052875
            LTAFDB+ZENODO S3_ConvHistoryAdj_Cox         355          47         1.087181 0.999638 1.182391 0.050993
              SHDB+ZENODO      S2_BurdenAdj_Cox         219          44         0.917406 0.843484 0.997806 0.044301
              SHDB+ZENODO S3_ConvHistoryAdj_Cox         219          44         0.945252 0.862646 1.035768 0.227522
       IRIDIA+LTAFDB+SHDB      S2_BurdenAdj_Cox         452         106         0.946263 0.898974 0.996041 0.034714
       IRIDIA+LTAFDB+SHDB S3_ConvHistoryAdj_Cox         452         106         1.039035 0.964487 1.119345 0.313416
     IRIDIA+LTAFDB+ZENODO      S2_BurdenAdj_Cox         435          84         0.938360 0.884570 0.995420 0.034650
     IRIDIA+LTAFDB+ZENODO S3_ConvHistoryAdj_Cox         435          84         1.064238 0.986074 1.148598 0.109672
       IRIDIA+SHDB+ZENODO      S2_BurdenAdj_Cox         299          81         0.920584 0.852132 0.994536 0.035819
       IRIDIA+SHDB+ZENODO S3_ConvHistoryAdj_Cox         299          81         0.939720 0.864706 1.021241 0.142977
       LTAFDB+SHDB+ZENODO      S2_BurdenAdj_Cox         473          80         0.938983 0.890511 0.990092 0.019900
       LTAFDB+SHDB+ZENODO S3_ConvHistoryAdj_Cox         473          80         1.032408 0.963540 1.106199 0.365191
IRIDIA+LTAFDB+SHDB+ZENODO      S2_BurdenAdj_Cox         553         117         0.938594 0.892379 0.987202 0.013893
IRIDIA+LTAFDB+SHDB+ZENODO S3_ConvHistoryAdj_Cox         553         117         1.022201 0.957009 1.091832 0.513712
```

## 3. Cohort x Density Interaction Tests
```
                   subset  adjustment  df    p_lrt  p_robust_wald
            IRIDIA+LTAFDB   BurdenAdj   1 0.690460       0.694978
            IRIDIA+LTAFDB ConvHistAdj   1 0.665598       0.670833
              IRIDIA+SHDB   BurdenAdj   1 0.568020       0.575191
              IRIDIA+SHDB ConvHistAdj   1 0.651461       0.655912
            IRIDIA+ZENODO   BurdenAdj   1 0.239536       0.254599
            IRIDIA+ZENODO ConvHistAdj   1 0.415203       0.424530
              LTAFDB+SHDB   BurdenAdj   1 0.672773       0.671400
              LTAFDB+SHDB ConvHistAdj   1 0.113380       0.108137
            LTAFDB+ZENODO   BurdenAdj   1 0.123794       0.116416
            LTAFDB+ZENODO ConvHistAdj   1 0.032645       0.028450
              SHDB+ZENODO   BurdenAdj   1 0.272338       0.269960
              SHDB+ZENODO ConvHistAdj   1 0.477041       0.475983
       IRIDIA+LTAFDB+SHDB   BurdenAdj   2 0.824624       0.826688
       IRIDIA+LTAFDB+SHDB ConvHistAdj   2 0.269640       0.258834
     IRIDIA+LTAFDB+ZENODO   BurdenAdj   2 0.276724       0.264984
     IRIDIA+LTAFDB+ZENODO ConvHistAdj   2 0.107943       0.096416
       IRIDIA+SHDB+ZENODO   BurdenAdj   2 0.403440       0.406018
       IRIDIA+SHDB+ZENODO ConvHistAdj   2 0.705614       0.708094
       LTAFDB+SHDB+ZENODO   BurdenAdj   2 0.301323       0.287357
       LTAFDB+SHDB+ZENODO ConvHistAdj   2 0.088773       0.082496
IRIDIA+LTAFDB+SHDB+ZENODO   BurdenAdj   3 0.449408       0.435170
IRIDIA+LTAFDB+SHDB+ZENODO ConvHistAdj   3 0.175074       0.164451
```
