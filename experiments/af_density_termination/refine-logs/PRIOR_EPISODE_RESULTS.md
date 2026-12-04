# Prior AF episode duration and one-hour termination

## At onset

On the original 3,055 episodes from 134 patients, the last fully observed prior episode was available for 3,022 episodes. We matched all six-hour onset rows to the frozen run ledger, verified the episode times and offset status, and reproduced the previous holdout AUC, Brier score, and risk estimates to numerical tolerance. Timestamp edge tests covered the exact lookback limit, unknown or unavailable prior offsets, horizon ties, and removal of future rows.

Adding log duration of the last completed run to the history model with the same availability flag improved the Brier score point estimate in all three held-out cohorts. Changes below use 500 paired patient refits per cohort. Negative Brier changes favor the new model.

| Cohort | Episodes / patients | Change in Brier (95% interval) | Change in AUC (95% interval) |
|---|---:|---:|---:|
| IRIDIA-AF | 140 / 44 | −0.0330 (−0.0624 to −0.0066) | +0.0359 (−0.0540 to +0.1851) |
| LTAFDB | 2,364 / 48 | −0.0012 (−0.0026 to +0.0001) | +0.0400 (−0.0123 to +0.0995) |
| SHDB | 551 / 42 | −0.0061 (−0.0120 to −0.0011) | +0.0511 (+0.0063 to +0.1123) |

The equal-cohort averages were −0.0134 in Brier and +0.0423 in AUC. The original model with the availability flag predicted an average 90.1% termination risk in IRIDIA-AF. Last duration reduced that to 83.1%, versus 67.4% observed with censoring adjustment. Calibration improved, with substantial overprediction remaining. Adding density after last duration gave no clear incremental gain in any cohort. The fraction of prior completed episodes lasting longer than an hour also gave uncertain Brier improvements in all three cohorts.

This crossed the planned exploratory threshold for the 30-minute follow-up. It reuses three repeatedly analyzed cohorts, so it supports external testing of the feature.

[Onset model results](../tables/ambulatory_prior_episode_ablation.csv) · [Feature coverage](../tables/ambulatory_prior_episode_coverage.csv) · [Model lock and validation protocol](PRIOR_EPISODE_EXTERNAL_VALIDATION_PROTOCOL.md)

## Update at 30 minutes

Among the 196 episodes in 92 patients with matched pre-onset features, 91 ended over the next hour, 100 were observed persisting beyond it, and 5 were censored before the outcome could be determined. All models used the same episode rows. Last duration changed Brier score by −0.0014 in IRIDIA-AF, +0.0073 in LTAFDB, and −0.0010 in SHDB. Every paired AUC and Brier interval included zero. Adding density after last duration also gave no clear gain. One IRIDIA-AF bootstrap draw lacked a full-rank training design and was discarded from all paired comparisons, leaving 499 of 500 draws. The remaining cohorts retained all 500.

The evidence favors testing last duration again at onset. It provides little support for an updated forecast at 30 minutes in this matched subset. The frozen external comparison is ready once a cohort meets independence and annotation requirements. These analyses concern annotation-defined rhythm offset and do not establish treatment value.

[Landmark results](../tables/ambulatory_prior_episode_landmark.csv) · [Observed and predicted persistence by cohort](../figures/ambulatory_prior_episode_landmark_calibration.png)

## Expanded-metric rerun

The reruns used the original study populations and model splits. The three external cohorts used paired patient-cluster refits with censoring weights re-estimated. Comparisons are exploratory and intervals are nominal. Classification uses a fixed 0.50 probability of termination, used here as a diagnostic threshold. An undefined result is shown as NA. Threshold intervals are shown only if at least 90% of paired draws define the metric.

[Full metrics, both model scores, paired changes and 95% intervals](../tables/ambulatory_prior_episode_extended_metrics.csv)

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| history and density vs history alone | None | None |
| last completed duration vs history and availability | brier (IRIDIA-AF), log loss (IRIDIA-AF), abs calibration error (IRIDIA-AF), ece 5 (IRIDIA-AF), auc (SHDB), brier (SHDB), log loss (SHDB), ap termination (SHDB), ap persistence (SHDB) | None |
| last duration and density vs last completed duration | None | None |
| prior persistence fraction vs history and completed count | log loss (SHDB) | None |

Paired changes for **last completed duration** versus **history and availability** (95% intervals).

| Metric | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| AUC | +0.03593 (-0.05405 to +0.18514) | +0.04003 (-0.01230 to +0.09951) | +0.05107 (+0.00625 to +0.11226) |
| brier | -0.03305 (-0.06243 to -0.00664) | -0.00116 (-0.00262 to +0.00014) | -0.00607 (-0.01196 to -0.00105) |
| log loss | -0.13000 (-0.26730 to -0.03308) | -0.00827 (-0.02016 to +0.00134) | -0.02308 (-0.03975 to -0.00481) |
| ap termination | +0.03256 (-0.02947 to +0.11415) | +0.00157 (-0.00127 to +0.00651) | +0.00558 (+0.00091 to +0.01616) |
| ap persistence | +0.02767 (-0.06785 to +0.14614) | +0.04513 (-0.00814 to +0.10802) | +0.07014 (+0.00704 to +0.15832) |
| abs calibration error | -0.06978 (-0.12012 to -0.02972) | -0.00049 (-0.00665 to +0.00685) | -0.01153 (-0.02321 to +0.00386) |
| ECE 5 | -0.05865 (-0.11301 to -0.00481) | -0.00532 (-0.00809 to +0.00644) | -0.01111 (-0.02319 to +0.01184) |
| accuracy | -0.00714 (-0.03610 to +0.02544) | -0.00003 (-0.00261 to +0.00244) | +0.00544 (-0.00652 to +0.02217) |
| balanced accuracy | -0.00530 (-0.01735 to +0.05735) | -0.00840 (-0.04584 to +0.03620) | +0.07383 (-0.01240 to +0.13258) |
| sensitivity | -0.01059 (-0.11441 to +0.00000) | +0.00043 (-0.00317 to +0.00267) | -0.00386 (-0.01303 to +0.00844) |
| specificity | +0.00000 (+0.00000 to +0.19540) | -0.01724 (-0.09218 to +0.07576) | +0.15152 (-0.01544 to +0.27271) |
| PPV | -0.00234 (-0.00771 to +0.02853) | -0.00043 (-0.00246 to +0.00204) | +0.00857 (-0.00142 to +0.02054) |
| NPV | NA | -0.26257 (interval NA) | +0.21429 (-0.11085 to +0.54724) |
| MCC | NA | -0.06620 (interval NA) | +0.19152 (-0.03700 to +0.35372) |

### At the 30-minute landmark

[Full metrics, both model scores, paired changes and 95% intervals](../tables/ambulatory_prior_episode_landmark_extended_metrics.csv)

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| history and availability vs training-cohort rate | None | None |
| last completed duration vs history and availability | None | None |
| last duration and density vs last completed duration | None | None |
