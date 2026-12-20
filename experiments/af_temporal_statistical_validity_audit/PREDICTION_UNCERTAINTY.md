# Prediction uncertainty — existing full-refit evidence

The earlier four-cohort leave-one-cohort-out analysis includes IRIDIA, LTAFDB, SHDB and Zenodo. Its published aggregate results include a 2,000-draw fixed-prediction patient bootstrap with censoring weights recomputed within each resample, and a separate 1,000-draw patient-resampled model-refit bootstrap. These are distinct from the new raw-annotation three-cohort analysis and its fixed-prediction intervals.

For M17 LogisticHazard, the previously saved comparisons were:

| Feature comparison | Fixed-prediction change in macro AUROC, 95% interval | Full-refit bootstrap mean change, 95% interval |
| --- | --- | --- |
| Prior outcomes added to conventional history | +0.043 (0.015 to 0.076) | +0.039 (0.001 to 0.085) |
| Density added to history plus prior outcomes | −0.017 (−0.039 to 0.003) | −0.012 (−0.040 to 0.014) |
| Density added to conventional history | +0.003 (−0.012 to 0.019) | −0.007 (−0.031 to 0.016) |

The fixed-prediction value is the change in the original held-out predictions. The refit point shown is the mean across bootstrap refits, rather than the original fit's point estimate. Both summaries use equal-cohort macro AUROC and corrected censoring weights. Results are in `experiments/af_termination_four_cohort_audit_v2/results/corrected_paired_contrasts.csv` and `levelC_refit_bootstrap_1000.csv`.

Inspection of `experiments/af_termination_four_cohort_audit_v2/scripts/01c_levelC_refit_bootstrap_1000.py` shows patients sampled with replacement within each cohort, leave-one-cohort-out model fitting, and censoring-weight estimation on each resampled held-out cohort. The shared `fit_model_state` fits empirical-Bayes hyperparameters, imputation and standardization on the resampled training frame. The stored table reports 1,000 valid of 1,000 attempts for both M03 and M17. The script suppresses warnings and catches fit exceptions by returning a failed replicate without retaining a reason, so the aggregate success count does not document numerical warnings or the provenance of individual failures. Hyperparameters and the neural training seed were fixed rather than reselected within each replicate.

The refit interval for added history is wider than the fixed-prediction interval in this four-cohort analysis. The density-added intervals include zero. These results do not validate calibration, address the small Zenodo patient count, or provide full-refit intervals for the newer three-cohort raw-annotation sustained-endpoint models. The new three-cohort full-refit analysis is reported below; it retains the original fixed penalty rather than reselecting it.

## New sustained-endpoint three-cohort refit

A new patient-resampled refit used the 389 all-episode raw-annotation cases with whole-trajectory 30-second termination, predicting one hour after the six-minute landmark. It refit standardization and the three logistic models in each training sample, recomputed censoring weights in each training and held-out cohort, and evaluated the equal-cohort macro AUROC and standard Brier score. Patients were resampled within cohort. The unresampled refit reproduced the saved history-plus-outcomes predictions to within 2.3e-16. The logistic penalty was fixed at the original C=0.5 rather than retuned. The prior-rate shrinkage is the original fixed convention rather than an estimated empirical-Bayes prior.

| Contrast | Fixed-prediction change in macro AUROC, 95% interval | Full-refit bootstrap mean change, 95% interval |
| --- | --- | --- |
| Add prior outcomes to conventional history | +0.041 (−0.014 to 0.087) | +0.030 (−0.040 to 0.108) |
| Add density to history plus outcomes | −0.003 (−0.011 to 0.004) | −0.004 (−0.029 to 0.016) |

All 1,000 requested refits produced valid results and the failure file was empty. The full-refit mean is not the original fitted model's point estimate. Fixed-prediction and refit intervals differ in their sources of variation; both are exploratory and neither captures cohort sampling uncertainty beyond these three cohorts. The saved output and script are `FULL_REFIT_BOOTSTRAP_SUMMARY.csv` and `full_refit_bootstrap.py`. Detailed bootstrap draws, failure logs and the command log are in the private `outputs/audit_v2/full_refit_sustained` directory.
