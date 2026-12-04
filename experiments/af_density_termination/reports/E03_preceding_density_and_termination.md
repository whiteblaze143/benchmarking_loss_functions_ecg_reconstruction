# E03 · Pre-onset history and subsequent termination

Six hours of prior density were defined for 3,055 index episodes in 134 patients. Per 0.10 higher density, the subsequent offset HR was 1.01 with density alone, 0.96 after burden adjustment and 1.07 after adding prior count and recency. The 1-hour held-out AUC gain over conventional history was 0.008 (paired interval −0.004 to 0.021). Cohort-held-out improvements were inconsistent and calibration was poor in IRIDIA. These results support a model-dependent association and leave incremental predictive value uncertain.

[Eligibility](../tables/onset_support.csv) · [Cox models](../tables/termination_survival_models.csv) · [Rhythm and delayed-entry sensitivities](../tables/onset_rhythm_sensitivity.csv) · [External validation](../tables/leave_one_cohort_out_ipcw.csv)

The cohort-held-out models used inverse probability of censoring weights at 6 minutes, 30 minutes, 1 hour and 2 hours. Each model was fitted separately at each horizon. Six-hour evaluation was withheld because every test cohort had fewer than ten observed controls at that horizon. Adding density to conventional history changed AUC by +0.013 to +0.034 in IRIDIA, +0.013 to +0.019 in LTAFDB and −0.010 to +0.015 in SHDB across the supported horizons. The Brier score integrated by trapezoid over the four-point grid changed by less than 0.0013 in every cohort. This score summarizes separate horizon models over 6 minutes to 2 hours. It does not evaluate an entire fitted survival curve. The external results are point estimates. Calibration groups are descriptive.

[Horizon-specific support and results](../tables/leave_one_cohort_out_ipcw_by_horizon.csv) · [Calibration groups](../tables/external_calibration_by_risk_group.csv) · [Integrated grid scores](../tables/external_integrated_brier_grid.csv)

The paired external patient bootstrap held the fitted models and censoring weights fixed. At one hour, adding density to conventional history changed AUC by +0.018 in IRIDIA (95% interval −0.019 to +0.051), +0.019 in LTAFDB (+0.004 to +0.038), and −0.006 in SHDB (−0.050 to +0.029). The intervals quantify variation among patients in each evaluation cohort. They exclude uncertainty from training and estimating censoring weights. [Paired bootstrap results](../tables/external_paired_patient_bootstrap.csv)

A second paired bootstrap resampled patients in both training cohorts and the held-out cohort, re-estimated cohort-specific censoring weights, and refit both models in each draw. All 1,000 replicates per held-out cohort were usable. One-hour AUC changes were +0.018 (95% interval −0.020 to +0.066) in IRIDIA, +0.019 (−0.019 to +0.050) in LTAFDB, and −0.006 (−0.060 to +0.028) in SHDB. All Brier-change intervals also crossed zero. The earlier fixed-model LTAFDB interval excluded zero. Including training and censoring variability weakened that evidence. [Refit bootstrap](../tables/external_refit_bootstrap_one_hour.csv) · [External calibration plot](../figures/external_calibration_by_horizon.pdf)

In the adjusted Cox analysis split by elapsed duration, the HR was 1.08 (95% CI 1.02–1.14) during the first six minutes. Estimates from six minutes through two hours were close to one, with wider intervals and far fewer events. This is a descriptive time-dependence check. [Elapsed-duration estimates](../tables/density_effect_by_elapsed_duration.csv)

The pooled termination association was sensitive to who contributed the most episodes. The prespecified influence check excluded the top 5% of contributors by eligible episode count within each cohort, rounding up and retaining ties in the exclusion. This removed nine patients and 1,158 episodes (37.9% of eligible episodes). The adjusted HR per 0.10 higher density fell from 1.07 to 1.03 (95% CI 0.98–1.08). Excluding LTAFDB alone gave 1.04 (0.92–1.17). The episode-weighted mean density in LTAFDB was 0.618 compared with 0.802 when patients contributed equally. These comparisons explain why patient-clustered intervals alone do not address episode concentration. [Influence fits](../tables/onset_patient_influence.csv) · [Episode concentration](../tables/onset_patient_concentration.csv)

The cohort-stratified baseline and all five nested models used the same 3,055 six-hour episodes in the main comparison. Density alone increased in-sample partial log likelihood by 0.61 over the baseline. Burden alone increased it by 126.68. Adding density to burden increased it by 13.04, and adding density to conventional history increased it by 25.89. These are in-sample fit differences. Patient-level dependence and the external results limit their interpretation as evidence of predictive value. [Nested model comparisons](../tables/onset_nested_model_comparison.csv)

Adding longest-run share to the conventional predictors reduced the density HR to 1.05 per 0.10 (95% CI 1.00–1.10, unrounded lower limit 1.004). The density variance inflation factor was 2.22 and longest-run share was 3.18 when both were included. The two measures overlap, and including longest-run share weakens the density coefficient. [Longest-run sensitivity](../tables/longest_run_model_sensitivity.csv) · [Collinearity](../tables/onset_predictor_collinearity.csv)

The strongest conventional comparator included the share of prior AF time in the longest run as well as burden, count and recency. Adding density to that comparator changed one-hour external AUC by −0.0001 in IRIDIA, +0.0036 in LTAFDB and −0.0511 in SHDB. All three 95% refit-bootstrap intervals included zero (IRIDIA −0.034 to +0.067, LTAFDB −0.040 to +0.032, SHDB −0.115 to +0.001). Every cohort had 1,000 usable refits with both model and censoring uncertainty. The augmented model may be worse in SHDB, but the refit interval does not resolve the direction conclusively. [Longest-run refits](../tables/external_refit_longest_one_hour.csv)

## Expanded-metric rerun

The reruns used the original study populations and model splits. The three external cohorts used paired patient-cluster refits with censoring weights re-estimated. Comparisons are exploratory and intervals are nominal. Classification uses a fixed 0.50 probability of termination, used here as a diagnostic threshold. An undefined result is shown as NA. Threshold intervals are shown only if at least 90% of paired draws define the metric.

The original one-hour comparison reproduced the pooled and cohort-level headline estimates. Adding density to a baseline with longest-run share was also rescored.

[Full metrics, both model scores, paired changes and 95% intervals](../tables/ambulatory_longest_share_extended_metrics.csv)

| Model comparison | Nominal gains | Nominal losses |
|---|---:|---:|
| history with longest-run share and density vs history with longest-run share | None | None |

Paired changes for **history with longest-run share and density** versus **history with longest-run share** (95% intervals).

| Metric | IRIDIA-AF | LTAFDB | SHDB |
|---|---:|---:|---:|
| AUC | -0.00006 (-0.02943 to +0.06697) | +0.00355 (-0.04038 to +0.03295) | -0.05113 (-0.11387 to +0.00007) |
| brier | -0.00071 (-0.00676 to +0.00515) | -0.00003 (-0.00036 to +0.00068) | +0.00178 (-0.00297 to +0.01138) |
| log loss | -0.00879 (-0.04288 to +0.02837) | -0.00042 (-0.00468 to +0.00603) | +0.01371 (-0.00401 to +0.05770) |
| ap termination | +0.01596 (-0.00745 to +0.05960) | +0.00019 (-0.00350 to +0.00222) | -0.00980 (-0.03164 to +0.00130) |
| ap persistence | -0.00678 (-0.05499 to +0.04906) | +0.00044 (-0.02269 to +0.02440) | +0.00275 (-0.05850 to +0.09471) |
| abs calibration error | -0.00054 (-0.00861 to +0.00658) | -0.00006 (-0.00260 to +0.00421) | +0.00176 (-0.01014 to +0.02162) |
| ECE 5 | -0.00054 (-0.01615 to +0.01242) | -0.00015 (-0.00370 to +0.00430) | +0.00176 (-0.01084 to +0.03632) |
| accuracy | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00158 to +0.00126) | +0.00544 (-0.00769 to +0.01681) |
| balanced accuracy | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00874 to +0.01880) | +0.03127 (-0.05078 to +0.07576) |
| sensitivity | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00187 to +0.00092) | +0.00193 (-0.01022 to +0.01243) |
| specificity | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.01740 to +0.03872) | +0.06061 (-0.10968 to +0.15152) |
| PPV | +0.00000 (+0.00000 to +0.00000) | +0.00000 (-0.00050 to +0.00106) | +0.00358 (-0.00576 to +0.01130) |
| NPV | NA | +0.00000 (interval NA) | +0.19444 (-0.21418 to +1.00000) |
| MCC | NA | +0.00000 (interval NA) | +0.11159 (-0.12213 to +0.29761) |
