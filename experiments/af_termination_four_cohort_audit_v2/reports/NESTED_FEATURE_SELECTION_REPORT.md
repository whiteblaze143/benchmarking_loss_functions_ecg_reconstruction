# Nested LOCO Feature Selection & 64-Background Density Contrasts

## 1. Nested 4-Cohort LOCO Selection (Eliminating 128-Subset Optimism)
```
               model outer_cohort    selection_criterion selected_subset  n_families  has_F_density  has_T_termhist  inner_macro_auroc  outer_auroc_corrected  outer_brier_std_corrected
M03_RegDiscreteLogit       IRIDIA        Inner_Max_AUROC             C+D           2          False           False           0.728129               0.724149                   0.188766
M03_RegDiscreteLogit       IRIDIA     Inner_Min_StdBrier           C+T+F           3           True            True           0.723130               0.676660                   0.197836
M03_RegDiscreteLogit       IRIDIA Inner_1SE_Parsimonious               C           1          False           False           0.723209               0.664196                   0.230163
M03_RegDiscreteLogit       IRIDIA              Locked_A3       B+C+R+D+L           5          False           False           0.689490               0.719323                   0.189655
M03_RegDiscreteLogit       IRIDIA              Locked_A5     B+C+R+D+L+T           6          False            True           0.704400               0.718800                   0.185098
M03_RegDiscreteLogit       IRIDIA              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.686937               0.718062                   0.184953
M03_RegDiscreteLogit       LTAFDB        Inner_Max_AUROC       B+C+D+L+F           5           True           False           0.739305               0.661739                   0.169493
M03_RegDiscreteLogit       LTAFDB     Inner_Min_StdBrier       C+D+L+T+F           5           True            True           0.717887               0.675100                   0.170265
M03_RegDiscreteLogit       LTAFDB Inner_1SE_Parsimonious             C+D           2          False           False           0.732908               0.699694                   0.163397
M03_RegDiscreteLogit       LTAFDB              Locked_A3       B+C+R+D+L           5          False           False           0.735702               0.674016                   0.168974
M03_RegDiscreteLogit       LTAFDB              Locked_A5     B+C+R+D+L+T           6          False            True           0.718408               0.684000                   0.168367
M03_RegDiscreteLogit       LTAFDB              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.720237               0.670583                   0.173054
M03_RegDiscreteLogit         SHDB        Inner_Max_AUROC         B+C+D+F           4           True           False           0.733005               0.718045                   0.196448
M03_RegDiscreteLogit         SHDB     Inner_Min_StdBrier         C+D+T+F           4           True            True           0.719471               0.733584                   0.189135
M03_RegDiscreteLogit         SHDB Inner_1SE_Parsimonious               C           1          False           False           0.710049               0.702381                   0.205724
M03_RegDiscreteLogit         SHDB              Locked_A3       B+C+R+D+L           5          False           False           0.713914               0.696491                   0.203775
M03_RegDiscreteLogit         SHDB              Locked_A5     B+C+R+D+L+T           6          False            True           0.711164               0.718797                   0.194748
M03_RegDiscreteLogit         SHDB              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.702478               0.701253                   0.199357
M03_RegDiscreteLogit       ZENODO        Inner_Max_AUROC           C+D+T           3          False            True           0.725054               0.752681                   0.156272
M03_RegDiscreteLogit       ZENODO     Inner_Min_StdBrier         C+D+T+F           4           True            True           0.717908               0.741338                   0.152369
M03_RegDiscreteLogit       ZENODO Inner_1SE_Parsimonious           C+D+T           3          False            True           0.725054               0.752681                   0.156272
M03_RegDiscreteLogit       ZENODO              Locked_A3       B+C+R+D+L           5          False           False           0.676903               0.749501                   0.161402
M03_RegDiscreteLogit       ZENODO              Locked_A5     B+C+R+D+L+T           6          False            True           0.684529               0.754089                   0.153968
M03_RegDiscreteLogit       ZENODO              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.668123               0.745808                   0.154291
  M17_LogisticHazard       IRIDIA        Inner_Max_AUROC           R+D+T           3          False            True           0.762355               0.726805                   0.179952
  M17_LogisticHazard       IRIDIA     Inner_Min_StdBrier         R+D+T+F           4           True            True           0.762314               0.711571                   0.184131
  M17_LogisticHazard       IRIDIA Inner_1SE_Parsimonious               T           1          False            True           0.742313               0.561461                   0.307425
  M17_LogisticHazard       IRIDIA              Locked_A3       B+C+R+D+L           5          False           False           0.701729               0.718189                   0.191298
  M17_LogisticHazard       IRIDIA              Locked_A5     B+C+R+D+L+T           6          False            True           0.723400               0.704453                   0.196202
  M17_LogisticHazard       IRIDIA              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.709792               0.710317                   0.184714
  M17_LogisticHazard       LTAFDB        Inner_Max_AUROC         D+L+T+F           4           True            True           0.765775               0.697683                   0.165686
  M17_LogisticHazard       LTAFDB     Inner_Min_StdBrier       R+D+L+T+F           5           True            True           0.761557               0.711062                   0.161475
  M17_LogisticHazard       LTAFDB Inner_1SE_Parsimonious             D+T           2          False            True           0.759164               0.723250                   0.161909
  M17_LogisticHazard       LTAFDB              Locked_A3       B+C+R+D+L           5          False           False           0.688655               0.702885                   0.158401
  M17_LogisticHazard       LTAFDB              Locked_A5     B+C+R+D+L+T           6          False            True           0.733426               0.730322                   0.154349
  M17_LogisticHazard       LTAFDB              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.713740               0.692843                   0.165299
  M17_LogisticHazard         SHDB        Inner_Max_AUROC           C+L+T           3          False            True           0.752514               0.738596                   0.201224
  M17_LogisticHazard         SHDB     Inner_Min_StdBrier       B+R+L+T+F           5           True            True           0.733283               0.729073                   0.196683
  M17_LogisticHazard         SHDB Inner_1SE_Parsimonious               C           1          False           False           0.710410               0.702506                   0.191294
  M17_LogisticHazard         SHDB              Locked_A3       B+C+R+D+L           5          False           False           0.694248               0.671930                   0.226853
  M17_LogisticHazard         SHDB              Locked_A5     B+C+R+D+L+T           6          False            True           0.735529               0.741604                   0.195649
  M17_LogisticHazard         SHDB              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.706237               0.726316                   0.205308
  M17_LogisticHazard       ZENODO        Inner_Max_AUROC             D+T           2          False            True           0.746717               0.792205                   0.143282
  M17_LogisticHazard       ZENODO     Inner_Min_StdBrier           R+D+T           3          False            True           0.733942               0.793030                   0.139208
  M17_LogisticHazard       ZENODO Inner_1SE_Parsimonious             D+T           2          False            True           0.746717               0.792205                   0.143282
  M17_LogisticHazard       ZENODO              Locked_A3       B+C+R+D+L           5          False           False           0.684697               0.742883                   0.178642
  M17_LogisticHazard       ZENODO              Locked_A5     B+C+R+D+L+T           6          False            True           0.727992               0.781898                   0.144139
  M17_LogisticHazard       ZENODO              Locked_A6   B+C+R+D+L+T+F           7           True            True           0.698169               0.740604                   0.149386
```

## 2. All 64 Matched Non-Density Backgrounds (`X` vs `X + Density`)
- `M17_LogisticHazard` median `delta_loco_auroc` across 64 backgrounds: `-0.0005` (range `-0.0474` to `0.1549`, fraction `>0`: `0.469`).
- `M03_RegDiscreteLogit` median `delta_loco_auroc` across 64 backgrounds: `-0.0051` (fraction `>0`: `0.266`).
Note: Two of the top 5 exploratory subsets contained density, whereas prior duration (`D`) and prior termination history (`T`) anchored all 5 leading subsets.
