# Longer pre-onset rhythm history

## Question and approach

Can 12, 18, or 24 hours of pre-onset rhythm history improve ambulatory AF termination forecasts? The longer windows end at the same annotated onset as the original six-hour window. All history comes from the same recording. The current episode and all later rhythm are excluded from the predictors.

We rebuilt interval features from the frozen rhythm and run ledgers. The six-hour statuses and densities matched the existing input, and the 12-hour rebuild matched the existing statuses and densities by episode. We compared six hours with each longer window on the same eligible episodes, then evaluated each window on its own eligible cohort as a coverage sensitivity. The primary prediction remains observed offset within one hour of onset. We also checked the original shorter and longer prediction horizons, repeated the analysis among episodes ongoing at 30 minutes, fit matched Cox models, and compared ordinary history, density, run lengths, and last completed episode duration. The last-duration comparison uses episodes with a qualifying completed prior run in each window being compared.

| History window | Defined density on its own eligible episodes | Same episodes also eligible at six hours | Patients in the matched comparison |
|---|---:|---:|---:|
| 6 hours | 3,055 | 3,055 | 134 |
| 12 hours | 1,936 | 1,900 | 105 |
| 18 hours | 955 | 914 | 69 |
| 24 hours | 65 | 45 | 14 |

The 24-hour comparison has 44 of its 45 matched episodes in IRIDIA-AF. We require each evaluated cohort to have at least ten known outcomes of each kind and at least five patients providing each kind, with at least two supported test cohorts for cross-cohort comparison. Models use the established leave-one-cohort-out design and censoring weights. The paired intervals resample patients in training and test cohorts and refit the models and weights 500 times. The metric tables retain the same 14-score panel. All intervals are exploratory.

[Eligibility](../tables/long_lookback_eligibility.csv)

## Matched one-hour forecast results

The following changes compare the same history-plus-density model using the longer window with that model using six hours. Each row uses the same episodes on both sides. Higher AUROC and lower Brier score favor the longer window.

| Longer history | Held-out cohort | Change in AUROC (95% interval) | Change in Brier (95% interval) |
|---|---|---:|---:|
| 12 hours | IRIDIA-AF | −0.022 (−0.094 to +0.057) | +0.0010 (−0.0189 to +0.0177) |
| 12 hours | LTAFDB | −0.064 (−0.185 to +0.007) | +0.0005 (−0.0024 to +0.0036) |
| 12 hours | SHDB | +0.021 (−0.055 to +0.086) | +0.0035 (−0.0041 to +0.0177) |
| 18 hours | IRIDIA-AF | +0.031 (−0.140 to +0.228) | −0.0435 (−0.0885 to +0.0124) |
| 18 hours | LTAFDB | −0.058 (−0.293 to +0.163) | −0.0009 (−0.0268 to +0.0052) |
| 18 hours | SHDB | +0.102 (−0.050 to +0.285) | −0.0012 (−0.0135 to +0.0235) |

All one-hour direct changes in Brier score included zero, including history-only, history-plus-density, and last-duration models. Among the many 14-metric contrasts, 18 hours improved absolute calibration error for the history-plus-density model in IRIDIA-AF, termination average precision for history alone in SHDB, and AUROC for the last-duration model in SHDB. The SHDB last-duration AUROC gain was +0.129 (95% CI +0.001 to +0.337), with a Brier change of +0.0001 (−0.0057 to +0.0074). The longer window did not reliably improve probability estimates.

Adding last duration to the 12-hour history baseline improved Brier in matched LTAFDB episodes with completed prior runs (−0.0019, 95% CI −0.0056 to −0.0001). This tests the added feature at 12 hours. The direct 12-versus-6-hour comparison for the last-duration model did not show a Brier improvement there. On each window's own eligible sample, adding last duration to the 12-hour baseline improved Brier in IRIDIA-AF and LTAFDB. The cohort mix and eligible episodes changed in those analyses.

[Matched results](../tables/long_lookback_prediction.csv) · [All 14 metrics](../tables/long_lookback_metrics.csv) · [Native-eligibility comparisons](../tables/long_lookback_native_prediction.csv) · [Native-eligibility metrics](../tables/long_lookback_native_metrics.csv)

## Other checks

- **Density measurement.** Median absolute change was 0.110 for 12 versus 6 hours and 0.092 for 18 versus 6 on matched episodes. The rank correlations were 0.81 and 0.72. The windows capture different histories even where forecast gains are uncertain. [Density change](../tables/long_lookback_density_change.csv)
- **Association and endpoint definitions.** Fully adjusted onset hazard ratios per 0.10 higher density were 1.093 for six hours and 1.104 for 12 hours on their shared sample, and 1.103 for six hours and 1.136 for 18 hours on theirs. These are separate estimates, with no paired test of the difference. The association was weaker after restricting to episodes ongoing for six minutes, and the 30-minute estimates included 1. Source annotations, non-sinus bridging, and documented sinus offsets have separate eligibility. [Matched Cox estimates](../tables/long_lookback_cox.csv) · [Alternate rhythm endpoints](../tables/long_lookback_rhythm_sensitivity.csv)
- **Other prediction times.** The two matched six-versus-longer analyses supported 6- and 30-minute onset forecasts. Two-hour forecasts were evaluable across cohorts for 12 hours of history only. Six-hour forecasts failed the support gate for both longer windows. No supported direct longer-history change in AUROC or Brier excluded zero at these other horizons. [Results](../tables/long_lookback_other_horizons_prediction.csv) · [14-metric results](../tables/long_lookback_other_horizons_metrics.csv) · [Support](../tables/long_lookback_other_horizons_support.csv)
- **At 30 minutes into AF.** The 12-hour match contained 130 ongoing episodes. The 18-hour match contained 74, and only IRIDIA-AF and LTAFDB met the outcome threshold for evaluation. The added last-duration comparison at 18 hours lacked enough outcome support in two cohorts. None of the direct supported longer-window changes in AUROC or Brier excluded zero. [Counts and gates](../tables/long_lookback_support.csv) · [Evaluation gates](../tables/long_lookback_gates.csv)
- **Model form.** Linear, quadratic, interaction, and shallow tree variants showed gains and losses in individual cohorts with held-out patient resampling. These supplementary intervals hold trained models and censoring weights fixed. The main results above include refitting and guide the choice of lookback. [Model-form checks](../tables/long_lookback_model_forms.csv)

Six hours remains the best-supported primary window. Twelve and eighteen hours are useful sensitivity analyses. The 24-hour data support an eligibility report. The separate recurrence study measures history at the offset of an episode and asks whether AF returns, so its exposure and outcome differ from this pre-onset ablation.

[Main analysis code](../ambulatory_long_lookback_ablation.py) · [Other horizons](../ambulatory_long_lookback_other_horizons.py) · [Native samples](../ambulatory_long_lookback_native.py) · [Rhythm endpoints](../ambulatory_long_lookback_rhythm.py) · [Model forms](../ambulatory_long_lookback_model_forms.py)

## Within-IRIDIA 24-hour sensitivity

We compared six and 24 hours in the **same 44 episodes from 13 IRIDIA-AF patients**, with 21 observed endings within one hour and 23 episodes observed continuing past one hour. This was a separate within-cohort evaluation. All episodes from a patient were held out together. We used logistic models with fixed L2 regularization (C=1) and predictor scaling fit inside each training split. This choice limits unstable coefficients in the small sample. Both lookbacks used the same procedure and no tuning. The 500 patient bootstrap draws repeated the full leave-one-patient-out procedure, keeping duplicated draws of the same patient together. A second analysis deleted each patient and refit the cross-validation comparison to assess sensitivity to individual patients.

The median absolute density change across paired episodes was 0.095, with rank correlation 0.043. Median six-hour density was 1 in both outcome groups. Median 24-hour density was approximately 0.907 in both. Density alone had descriptive AUROC of 0.487 at six hours and 0.490 at 24 hours for observed one-hour ending. Those unadjusted scores are calculated within the sample.

| Evaluation | Histories compared | Change in AUROC | Change in Brier |
|---|---|---:|---:|
| At onset, 44 episodes / 13 patients | History alone, 24 h minus 6 h | −0.021 (−0.363 to +0.524) | +0.026 (−0.122 to +0.152) |
| At onset, 44 episodes / 13 patients | History plus density, 24 h minus 6 h | +0.058 (−0.338 to +0.546) | +0.001 (−0.151 to +0.126) |
| At onset, 36 episodes / 11 patients with a completed prior run at both widths | History plus last duration, 24 h minus 6 h | −0.244 (−0.457 to +0.405) | +0.071 (−0.123 to +0.178) |
| At minute 30, 27 episodes / 12 patients | History alone, 24 h minus 6 h | +0.550 | −0.072 |
| At minute 30, 27 episodes / 12 patients | History plus density, 24 h minus 6 h | +0.293 | −0.041 |

At onset, neither window gave strong discrimination. Adding density to 24-hour history improved the Brier point estimate by 0.018, with a 95% interval spanning both benefit and harm. For the direct lookback comparison of history plus density, refitting after deleting each patient gave Brier changes from −0.041 to +0.023. In the completed-prior subset the last-duration model got worse at 24 hours on the point estimates, with wide intervals.

The minute-30 subset had only seven next-hour endings from four patients. The stronger 24-hour point estimate for history alone was driven partly by the very low six-hour AUROC (0.171 versus 0.721). The direction held across single-patient deletions, but only 438/500 patient draws had both outcome classes in every training split, so the 95% intervals were withheld under the 90% usability rule. The landmark gain is exploratory and needs more independent episodes. Adding density to the 24-hour landmark model changed AUROC by +0.014 and worsened Brier by +0.002 on the point estimates.

[All 14 point scores, bootstrap support and patient-deletion ranges](../tables/long_lookback_24h_iridia_metrics.csv) · [Within-cohort analysis code](../ambulatory_24h_iridia_sensitivity.py)
