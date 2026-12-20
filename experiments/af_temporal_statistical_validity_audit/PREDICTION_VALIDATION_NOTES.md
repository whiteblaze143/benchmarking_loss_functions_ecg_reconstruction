# Prediction validation table

`PREDICTION_VALIDATION.csv` collects 560 metric rows: eight completed endpoint, population, clock and horizon settings; two model families; seven feature sets; and five scopes. Cohort-specific, pooled and equal-cohort macro rows are explicitly labeled. Patient and episode denominators were checked against each private saved held-out prediction file. Source paths identify the audit outputs. The 30-minute setting was newly refit for this audit; its bootstrap holds those fitted predictions fixed.

For the whole-trajectory sustained-30-second endpoint, logistic history-plus-outcomes model and one-hour horizon after the six-minute landmark, the three held-out cohorts have the following results:

| Cohort | Episodes / patients | AUROC | Standard IPCW Brier | Observed-to-expected ratio | Calibration slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| IRIDIA-AF | 200 / 117 | 0.714 | 0.172 | 0.871 | 1.183 |
| SHDB-AF | 117 / 42 | 0.749 | 0.204 | 1.233 | 0.867 |
| LTAFDB | 72 / 28 | 0.720 | 0.221 | 0.891 | 0.651 |
| Pooled | 389 / 187 | 0.776 | 0.191 | 1.006 | 0.954 |

The calibration intercept and slope are estimated together in a weighted logistic calibration fit. The intercept is not a calibration-in-the-large estimate with slope fixed at 1. The `MACRO` calibration values are arithmetic averages of the cohort-specific estimates, not a calibration fit to a pooled population. The ratio compares weighted observed and predicted event probabilities; values below 1 indicate overprediction on average in that scope.

The outcome is annotated rhythm transition, not necessarily spontaneous conversion. Fixed-prediction patient bootstrap intervals are supplied for AUROC and Brier but do not include model retraining. All saved metrics had 999 or 1,000 valid draws out of 1,000 requested. Calibration uncertainty, flexible calibration curves, duration-stratified validation and full-refit comparisons are not included in this table and remain to be assessed. The six-hour clock means the original onset plus six minutes, followed by six hours of prediction, not six hours after onset.

The 30-minute sustained-endpoint analysis refit the models on 389 episodes from 187 patients using the staged raw rhythm intervals. All episodes, outcomes and non-horizon historical features matched the one-hour dataset; prior outcome counts were recomputed for the 30-minute horizon. The equal-cohort mean logistic AUROC was 0.702 for conventional history, 0.722 with prior outcomes and 0.708 after adding density. The paired fixed-prediction bootstrap change for prior outcomes was +0.020 (95% interval -0.024 to 0.063), and for density was -0.014 (-0.024 to -0.001). These are exploratory comparisons subject to multiplicity and do not establish clinical benefit or harm. All 1,000 draws were valid. Per-cohort discrimination, Brier and calibration values are in the table. The fitted prediction data remain private under `outputs/audit_v2/sustained_30min`.

`CALIBRATION_IN_LARGE.csv` adds offset-based calibration-in-the-large estimates for the conventional-history, history-plus-outcomes, and history-plus-density models in each cohort, for both logistic and Cox prediction families at the five available all-episode settings. For the one-hour sustained endpoint and logistic history-plus-outcomes model, weighted observed versus predicted rates were 0.273 versus 0.313 in IRIDIA, 0.652 versus 0.529 in SHDB, and 0.600 versus 0.674 in LTAFDB. The corresponding logit calibration-in-the-large estimates were -0.218, 0.668 and -0.427. These are point estimates without uncertainty intervals.

`CALIBRATION_BINS.csv` supplies descriptive within-cohort quantile bins using censoring weights. Tied predictions can result in fewer than five bins. Of 412 bins, 118 have summary probabilities suppressed because fewer than ten distinct patients contributed known outcomes. This threshold is a privacy choice for aggregate reporting, not a statistical validity threshold. Binned summaries are not flexible calibration curves and remain subject to small-sample and censoring assumptions.

Generate the aggregate table with `/home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/collect_prediction_validation.py outputs/audit_v2 experiments/af_temporal_statistical_validity_audit/PREDICTION_VALIDATION.csv` from the rigorous-audit checkout.

The table now also includes 20 M7 rows for the one-hour immediate and sustained-30-second analyses, bringing the total to 580. Run `collect_m7_comparisons.py outputs/audit_v2 experiments/af_temporal_statistical_validity_audit` after the original collector to append these rows and generate `M7_MATCHED_COMPARISONS.csv`. The latter includes all four requested paired comparisons, both families, all three cohorts, the pooled scope and the equal-cohort macro scope. Its paired intervals use 1,000 patient-cluster draws with censoring weights recomputed and predictions held fixed. Brier differences are augmented minus reference, so negative values favor the augmented model.
