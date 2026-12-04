# Pre-onset AF history and one-hour termination prediction

The outcome is whether the annotated AF episode ends within an hour of onset. All predictors use rhythm observed before onset. Both comparisons use logistic models, leave one cohort out at a time, and use inverse probability of censoring weights. Paired 95% intervals resample patients within each cohort, re-estimate the censoring weights, and refit both models in each draw. These are exploratory comparisons on previously analyzed cohorts.

## Matched lookbacks

We compared 1-, 3-, and 6-hour histories on the same 2,918 episodes from 116 patients with defined density at all three lookbacks. At each lookback, we fit a model with AF burden, episode count, and time since the previous episode ended, then added density. We also compared the shorter windows directly with six hours, within each model type.

| Held-out cohort | Patients | Episodes | Ended within one hour | Observed beyond one hour |
|---|---:|---:|---:|---:|
| IRIDIA-AF | 32 | 85 | 65 | 18 |
| LTAFDB | 47 | 2,319 | 2,253 | 58 |
| SHDB | 37 | 514 | 483 | 31 |

## Expanded six-hour coverage

We compared the same two models on all 3,299 episodes with six hours of fully observed pre-onset rhythm, including the 244 episodes with zero preceding AF. Both models include a flag for no preceding AF. Recency contributes zero when that flag is set. The density term is centered at one for episodes with defined density and contributes zero when the flag is set. The flag lets both models assign a separate risk to episodes with no preceding AF.

| Held-out cohort | Patients | Episodes | No prior AF |
|---|---:|---:|---:|
| IRIDIA-AF | 125 | 303 | 163 |
| LTAFDB | 53 | 2,393 | 29 |
| SHDB | 56 | 603 | 52 |

## Results

Change in AUC after adding density, with paired 95% refit intervals from 500 patient bootstrap draws per cohort.

| Adding density to the corresponding history model | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| 1-hour lookback | +0.003 (-0.021 to +0.027) | +0.001 (-0.040 to +0.005) | -0.002 (-0.031 to +0.019) |
| 3-hour lookback | +0.008 (-0.016 to +0.038) | +0.002 (-0.040 to +0.015) | -0.007 (-0.044 to +0.008) |
| 6-hour lookback | +0.034 (-0.040 to +0.099) | +0.018 (-0.045 to +0.049) | -0.010 (-0.074 to +0.027) |
| 6-hour with expanded coverage | +0.012 (-0.026 to +0.048) | +0.018 (-0.015 to +0.053) | -0.004 (-0.044 to +0.022) |

Every interval for an incremental density comparison included zero for AUC and Brier score. For history alone, switching from six hours to one hour raised LTAFDB AUC by 0.0480 (95% CI 0.0007 to 0.1120). The change was +0.0469 in IRIDIA-AF and −0.0244 in SHDB, with both intervals spanning zero. Every Brier score interval for changing lookbacks also included zero. The LTAFDB result is one nominal comparison across several exploratory tests. These results provide little evidence that shortening the lookback or expanding coverage improves the contribution of density.

[Executable analysis](../ambulatory_history_ablation.py) · [Complete results](../tables/ambulatory_history_ablation.csv)

## Expanded-metric rerun

The reruns used the original study populations and model splits. The three external cohorts used paired patient-cluster refits with censoring weights re-estimated. Comparisons are exploratory and intervals are nominal. Classification uses a fixed 0.50 probability of termination, used here as a diagnostic threshold. An undefined result is shown as NA. Threshold intervals are shown only if at least 90% of paired draws define the metric.

[Full metrics, both model scores, paired changes and 95% intervals](../tables/ambulatory_history_extended_metrics.csv)

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| 1 h history and density vs 1 h history | None | None |
| 3 h history and density vs 3 h history | None | None |
| 6 h history and density vs 6 h history | None | None |
| 1 h history vs 6 h history | auc (LTAFDB) | None |
| 3 h history vs 6 h history | None | None |
| 1 h history and density vs 6 h history and density | None | None |
| 3 h history and density vs 6 h history and density | None | None |

Paired changes for **6 h history and density** versus **6 h history** (95% intervals).

| Metric | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| AUC | +0.03392 (-0.03976 to +0.09914) | +0.01824 (-0.04542 to +0.04914) | -0.00988 (-0.07407 to +0.02745) |
| brier | -0.00232 (-0.01043 to +0.00393) | -0.00019 (-0.00070 to +0.00235) | -0.00117 (-0.00388 to +0.00331) |
| log loss | -0.00954 (-0.04160 to +0.01430) | -0.00253 (-0.00865 to +0.01001) | -0.00103 (-0.00954 to +0.01801) |
| ap termination | +0.00912 (-0.01484 to +0.04310) | +0.00094 (-0.00367 to +0.00434) | -0.00023 (-0.01466 to +0.00595) |
| ap persistence | +0.05776 (-0.05717 to +0.15646) | +0.00555 (-0.04153 to +0.03668) | +0.06392 (-0.04063 to +0.11130) |
| abs calibration error | +0.00209 (-0.00672 to +0.01048) | -0.00185 (-0.00713 to +0.01108) | -0.00269 (-0.01136 to +0.01040) |
| ECE 5 | +0.00209 (-0.03062 to +0.02064) | -0.00385 (-0.00666 to +0.01076) | +0.00015 (-0.01528 to +0.01577) |
| accuracy | +0.00000 (+0.00000 to +0.00000) | +0.00043 (-0.00341 to +0.00118) | +0.00389 (-0.00174 to +0.01551) |
| balanced accuracy | +0.00000 (+0.00000 to +0.00000) | +0.00022 (-0.00766 to +0.02805) | +0.00207 (-0.03088 to +0.06518) |
| sensitivity | +0.00000 (+0.00000 to +0.00000) | +0.00044 (-0.00469 to +0.00105) | +0.00414 (+0.00000 to +0.01142) |
| specificity | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.01439 to +0.05660) | +0.00000 (-0.06787 to +0.13037) |
| PPV | +0.00000 (+0.00000 to +0.00000) | +0.00001 (-0.00037 to +0.00174) | +0.00022 (-0.00330 to +0.01112) |
| NPV | NA | NA | +0.50000 (interval NA) |
| MCC | NA | NA | +0.08313 (interval NA) |

### Expanded six-hour coverage

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| history and density vs history alone | None | None |

Paired changes for **history and density** versus **history alone** (95% intervals).

| Metric | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| AUC | +0.01199 (-0.02614 to +0.04796) | +0.01794 (-0.01536 to +0.05325) | -0.00358 (-0.04362 to +0.02177) |
| brier | -0.00039 (-0.00356 to +0.00198) | -0.00020 (-0.00069 to +0.00063) | -0.00127 (-0.00418 to +0.00405) |
| log loss | -0.00222 (-0.02020 to +0.01255) | -0.00252 (-0.00732 to +0.00298) | -0.00110 (-0.01070 to +0.01810) |
| ap termination | +0.01354 (-0.00969 to +0.04571) | +0.00097 (-0.00105 to +0.00484) | -0.00023 (-0.01290 to +0.00572) |
| ap persistence | +0.01832 (-0.01146 to +0.03005) | +0.00606 (-0.01058 to +0.01856) | +0.00376 (-0.01409 to +0.08308) |
| abs calibration error | +0.00114 (-0.00215 to +0.00502) | +0.00083 (-0.00374 to +0.00709) | -0.00116 (-0.00927 to +0.01439) |
| ECE 5 | +0.00114 (-0.00802 to +0.00579) | -0.00086 (-0.00565 to +0.00399) | -0.00116 (-0.01357 to +0.01522) |
| accuracy | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00248 to +0.00148) | +0.00829 (-0.00310 to +0.01661) |
| balanced accuracy | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.01897 to +0.02138) | +0.02541 (-0.02496 to +0.06794) |
| sensitivity | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00242 to +0.00123) | +0.00537 (-0.00496 to +0.01184) |
| specificity | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.03686 to +0.04362) | +0.04545 (-0.05556 to +0.13401) |
| PPV | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00134 to +0.00119) | +0.00379 (-0.00426 to +0.01418) |
| NPV | NA | +0.00000 (-0.05864 to +0.04908) | +0.03689 (-0.01986 to +0.08825) |
| MCC | NA | +0.00000 (-0.04882 to +0.04383) | +0.04549 (-0.03453 to +0.11413) |

## Longer pre-onset histories

A matched comparison of six hours with 12 and 18 hours found no reproducible improvement in one-hour Brier score. A 24-hour lookback left too few episodes for cross-cohort comparison. [Longer-lookback ablation and full results](AMBULATORY_LONGER_LOOKBACK_ABLATION.md)
