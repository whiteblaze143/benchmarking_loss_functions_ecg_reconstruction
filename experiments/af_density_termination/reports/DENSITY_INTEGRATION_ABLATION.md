# Adding pre-onset AF density to one-hour termination models

## Question

Does changing how density enters the model improve prediction of whether an AF episode ends within one hour of onset? The endpoint is the end of an annotated AF run. Density and all baseline predictors use the same six hours before onset. The baseline uses AF burden, the log of one plus the episode count, and the log of one plus time since the last episode ended.

## Comparisons

- Add density as a linear term to the logistic baseline.
- Add a squared density term to allow curvature. Compare with history alone and with linear density.
- Add a density-by-burden interaction to let the density association vary with burden. Compare with history alone and with linear density.
- Fit shallow boosted trees with the same settings and history features in both arms, adding density to one arm.

We used the original five patient-held-out folds for the 3,045 episodes with known one-hour outcomes in 134 patients. We also held out each cohort in turn and used the original inverse probability of censoring weights. No feature or model settings were chosen using holdout performance. These are exploratory comparisons on cohorts used in the earlier analysis. The cohort indicators in the pooled logistic model reproduce the earlier analysis. The tree comparisons use the same features, apart from density, in both arms and omit cohort indicators.

| Held-out cohort | Patients | Episodes | Ended within one hour | Observed beyond one hour | Censored by one hour |
|---|---:|---:|---:|---:|---:|
| IRIDIA-AF | 44 | 140 | 94 | 44 | 2 |
| LTAFDB | 48 | 2,364 | 2,298 | 58 | 8 |
| SHDB | 42 | 551 | 518 | 33 | 0 |

The pooled confidence intervals resample patients with fixed out-of-fold predictions. The cohort intervals use 500 paired patient bootstrap draws, resampling within cohort in training and in the held-out cohort, re-estimating censoring weights, and refitting all models. Intervals are nominal and do not adjust for multiple comparisons. Higher AUC reflects better ranking. Lower Brier score reflects smaller squared probability errors. We looked for improvement that recurred across held-out cohorts.

## Results

The pooled logistic baseline AUC was 0.8653. It rose to 0.8735 with linear density, 0.8723 with curvature, and 0.8726 with the burden interaction. The two more flexible logistic models each scored slightly below linear density. The boosted-tree AUC rose from 0.8297 to 0.8409 after adding density, with a paired change of 0.0112 (95% CI −0.0115 to 0.0386).

Change in one-hour AUC versus the history-only model in the same model family, with paired 95% refit intervals.

| Density integration | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| Linear density | +0.018 (-0.021 to +0.066) | +0.019 (-0.024 to +0.051) | -0.006 (-0.056 to +0.030) |
| Density with curvature | +0.008 (-0.041 to +0.059) | +0.002 (-0.067 to +0.043) | -0.004 (-0.054 to +0.029) |
| Density with burden interaction | +0.005 (-0.044 to +0.057) | +0.024 (-0.056 to +0.061) | -0.002 (-0.052 to +0.035) |
| Boosted trees with density | +0.036 (-0.078 to +0.092) | +0.003 (-0.092 to +0.103) | +0.002 (-0.063 to +0.061) |

Every cohort refit interval for AUC and Brier score included zero. The largest AUC increase was for boosted trees in IRIDIA-AF. Adding density also reduced the Brier score there by 0.0101 (change −0.0101, 95% CI −0.0208 to +0.0157). The tree AUC changes in LTAFDB and SHDB were close to zero. Direct comparisons of the quadratic and interaction models against linear density also had all cohort intervals include zero for both metrics. These tests do not establish that a different way of adding density improves one-hour prediction across cohorts.

[Executable analysis](../density_integration_ablation.py) · [Point estimates and fixed-prediction intervals](../tables/density_integration_ablation.csv) · [Cohort refit intervals](../tables/density_integration_external_refits.csv)

## Expanded-metric rerun

The reruns used the original study populations and model splits. The three external cohorts used paired patient-cluster refits with censoring weights re-estimated. Comparisons are exploratory and intervals are nominal. Classification uses a fixed 0.50 probability of termination, used here as a diagnostic threshold. An undefined result is shown as NA. Threshold intervals are shown only if at least 90% of paired draws define the metric.

The pooled patient intervals resample fixed out-of-fold predictions. External intervals refit models and censoring weights.

[Full metrics, both model scores, paired changes and 95% intervals](../tables/density_integration_extended_metrics.csv)

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| linear density vs history alone | None | None |
| quadratic density vs history alone | None | None |
| quadratic density vs linear density | None | None |
| density–burden interaction vs history alone | None | None |
| density–burden interaction vs linear density | None | None |
| tree with density vs tree with history | None | None |

Paired changes for **linear density** versus **history alone** (95% intervals).

| Metric | Pooled patients | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|---:|
| AUC | +0.00818 (-0.00291 to +0.02155) | +0.01783 (-0.02099 to +0.06584) | +0.01855 (-0.02389 to +0.05123) | -0.00579 (-0.05571 to +0.03016) |
| brier | -0.00026 (-0.00112 to +0.00045) | -0.00085 (-0.00642 to +0.00397) | -0.00021 (-0.00068 to +0.00091) | -0.00139 (-0.00514 to +0.00384) |
| log loss | -0.00165 (-0.00470 to +0.00135) | -0.00483 (-0.04368 to +0.02271) | -0.00255 (-0.00773 to +0.00418) | -0.00120 (-0.01220 to +0.01847) |
| ap termination | +0.00080 (-0.00005 to +0.00266) | +0.01214 (-0.00726 to +0.05063) | +0.00099 (-0.00179 to +0.00441) | -0.00027 (-0.01738 to +0.00559) |
| ap persistence | +0.00652 (-0.02874 to +0.03566) | +0.03110 (-0.02544 to +0.08211) | +0.00700 (-0.03248 to +0.03511) | +0.07443 (-0.01569 to +0.13825) |
| abs calibration error | +0.00032 (-0.00289 to +0.00280) | +0.00247 (-0.00468 to +0.00917) | -0.00084 (-0.00529 to +0.00688) | -0.00127 (-0.01060 to +0.01565) |
| ECE 5 | -0.00118 (-0.00587 to +0.00350) | +0.00247 (-0.01627 to +0.01084) | -0.00086 (-0.00545 to +0.00530) | -0.00070 (-0.01117 to +0.01803) |
| accuracy | +0.00033 (-0.00103 to +0.00204) | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00241 to +0.00132) | +0.01089 (-0.00565 to +0.02101) |
| balanced accuracy | +0.00724 (-0.00042 to +0.01864) | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.01719 to +0.01809) | +0.04835 (-0.03514 to +0.09492) |
| sensitivity | -0.00034 (-0.00161 to +0.00088) | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00237 to +0.00106) | +0.00579 (-0.00609 to +0.01056) |
| specificity | +0.01481 (+0.00000 to +0.03731) | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.03421 to +0.03762) | +0.09091 (-0.07026 to +0.18681) |
| PPV | +0.00062 (-0.00003 to +0.00179) | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00079 to +0.00082) | +0.00554 (-0.00360 to +0.01692) |
| NPV | +0.05288 (-0.12500 to +0.20000) | NA | +0.00000 (interval NA) | +0.33333 (-0.16667 to +1.00000) |
| MCC | +0.03057 (-0.01386 to +0.08068) | NA | +0.00000 (interval NA) | +0.18102 (-0.08975 to +0.34127) |
