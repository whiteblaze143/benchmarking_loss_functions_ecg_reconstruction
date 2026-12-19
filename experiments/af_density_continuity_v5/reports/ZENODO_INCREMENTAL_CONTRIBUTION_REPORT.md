# Incremental contribution of Zenodo training data

**Status:** exploratory matched test-set comparison and patient-cluster refit bootstrap completed for the prespecified M03 regularized discrete-logistic model. This is not confirmatory evidence.

## Design

For each original cohort in turn, the test cohort was held fixed. The training comparison used the other two original cohorts, then added Zenodo to those same two cohorts. The original-cohort test episodes and patients were identical between training conditions. Existing cross-cohort prediction outputs confirm matched denominators across all 132 available model/arm/cohort pairs. The held-out sets were 226 episodes/121 patients for IRIDIA, 255/37 for LTAFDB, and 137/43 for SHDB.

The refit analysis used M03_RegDiscreteLogit with the same preprocessing, bins, features, regularization, training procedure, and seed. For each of 100 bootstrap draws, patients were sampled with replacement within cohort; training and evaluation were repeated with and without Zenodo on the same held-out patient draw. The six feature arms were burden only (A1), burden+density (A2), conventional history (A3), conventional history+density (A4), personalized history (A5), and personalized history+density (A6). Reported 95% intervals are percentile intervals across the 100 paired patient-cluster refits. Original outcomes have been examined, so the comparison is retrospective/exploratory.

## Patient-cluster refit results

The prespecified primary refit model was M03_RegDiscreteLogit. It used 100 paired patient-cluster refits per held-out cohort and feature arm. Each draw resampled patients within each cohort and used the same held-out patient draw with and without Zenodo. All six feature arms are shown; positive ΔAUROC is favorable and negative ΔBrier is favorable. The reported intervals are percentile intervals over paired refits, not a correction for trying multiple arms. Original outcomes were previously viewed, so these results are retrospective/exploratory.

| Held-out cohort | Arm | Test patients | ΔAUROC (95% interval) | ΔBrier (95% interval) | ΔECE (95% interval) |
|---|---|---:|---:|---:|---:|
| IRIDIA | Burden | 121 | +0.005 (-0.050, +0.086) | -0.033 (-0.107, +0.011) | -0.068 (-0.153, +0.003) |
| IRIDIA | Burden + density | 121 | +0.005 (-0.026, +0.055) | -0.033 (-0.108, +0.010) | -0.067 (-0.153, +0.002) |
| IRIDIA | Conventional history | 121 | +0.075 (-0.010, +0.333) | -0.031 (-0.099, +0.017) | -0.049 (-0.128, +0.053) |
| IRIDIA | Conventional history + density | 121 | +0.084 (-0.010, +0.339) | -0.033 (-0.100, +0.016) | -0.053 (-0.137, +0.045) |
| IRIDIA | Personalized history | 121 | +0.078 (-0.020, +0.312) | -0.030 (-0.092, +0.016) | -0.049 (-0.132, +0.029) |
| IRIDIA | Personalized history + density | 121 | +0.085 (-0.018, +0.313) | -0.032 (-0.095, +0.015) | -0.054 (-0.142, +0.037) |
| LTAFDB | Burden | 37 | -0.000 (-0.130, +0.126) | -0.013 (-0.086, +0.013) | -0.037 (-0.162, +0.068) |
| LTAFDB | Burden + density | 37 | +0.017 (-0.053, +0.175) | -0.024 (-0.181, +0.018) | -0.048 (-0.297, +0.090) |
| LTAFDB | Conventional history | 37 | +0.017 (-0.025, +0.112) | -0.001 (-0.054, +0.022) | +0.004 (-0.104, +0.055) |
| LTAFDB | Conventional history + density | 37 | +0.024 (-0.032, +0.145) | -0.006 (-0.101, +0.025) | -0.005 (-0.182, +0.072) |
| LTAFDB | Personalized history | 37 | +0.026 (-0.046, +0.129) | -0.008 (-0.057, +0.018) | -0.008 (-0.113, +0.066) |
| LTAFDB | Personalized history + density | 37 | +0.024 (-0.059, +0.142) | -0.010 (-0.062, +0.024) | -0.012 (-0.110, +0.064) |
| SHDB | Burden | 43 | +0.003 (+0.000, +0.063) | -0.007 (-0.029, +0.007) | -0.035 (-0.117, +0.046) |
| SHDB | Burden + density | 43 | +0.004 (-0.064, +0.069) | -0.008 (-0.030, +0.006) | -0.030 (-0.093, +0.037) |
| SHDB | Conventional history | 43 | +0.011 (-0.019, +0.050) | -0.008 (-0.027, +0.007) | -0.017 (-0.097, +0.042) |
| SHDB | Conventional history + density | 43 | +0.017 (-0.015, +0.058) | -0.013 (-0.036, +0.006) | -0.025 (-0.093, +0.046) |
| SHDB | Personalized history | 43 | +0.020 (-0.026, +0.074) | -0.011 (-0.032, +0.007) | -0.025 (-0.098, +0.035) |
| SHDB | Personalized history + density | 43 | +0.028 (-0.022, +0.078) | -0.017 (-0.045, +0.005) | -0.034 (-0.116, +0.040) |

All AUROC and Brier intervals include zero for every arm/cohort comparison. ECE intervals also include zero. Calibration-in-the-large and calibration-slope changes, patient-weighted AUROC, and all paired 100-draw estimates are in `experiments/af_density_longitudinal_phenotype/results/zenodo_incremental_refit_bootstrap_summary.csv`. Calibration-slope changes are not interpreted by sign alone because the preferred direction depends on the no-Zenodo slope. The full existing paired-metric table covers nine model families and all 132 available model/arm/cohort combinations, but only M03 has refit intervals. The held-out episode and patient denominators are unchanged between training conditions: IRIDIA 226/121, LTAFDB 255/37, and SHDB 137/43.

## Density-specific contribution of Zenodo

To separate a general training-cohort change from the density-specific change, we calculated a paired difference-in-differences from the existing M03 patient-cluster refit draws. For each held-out cohort and bootstrap draw, the density increment with Zenodo was AUROC(A4 conventional history + density, Zenodo added) minus AUROC(A3 conventional history, Zenodo added). The corresponding density increment without Zenodo used the same arms with Zenodo excluded. The reported contrast is the first increment minus the second. All four metrics were required from the same held-out patient bootstrap draw. No models were refit for this calculation.

| Held-out cohort | Complete paired refits | Density increment without Zenodo (95% draw interval) | Density increment with Zenodo (95% draw interval) | Density-specific Zenodo difference-in-differences (95% draw interval) |
|---|---:|---:|---:|---:|
| IRIDIA | 100 | -0.013 (-0.094, +0.017) | -0.004 (-0.028, +0.008) | +0.009 (-0.032, +0.088) |
| LTAFDB | 100 | -0.019 (-0.102, +0.009) | -0.012 (-0.054, +0.010) | +0.006 (-0.031, +0.076) |
| SHDB | 100 | -0.029 (-0.116, +0.017) | -0.023 (-0.093, +0.013) | +0.006 (-0.023, +0.039) |

All three difference-in-differences intervals include zero. The positive point estimates are uncertain and do not show that Zenodo improves density-specific discrimination. The density increment itself is negative on average within both training conditions in these refit draws. This contrast is distinct from the change in AUROC from adding Zenodo to an individual feature arm, which also reflects a general change in the training cohort. Aggregate output: `experiments/af_density_longitudinal_phenotype/results/zenodo_density_specific_increment_did_v1.csv`.

## Interpretation and limits

Adding Zenodo changed the training population and cohort mix at the same time; these comparisons do not isolate monitoring duration as the cause of any change. Point estimates vary across held-out cohorts. The paired refits do not establish a consistent performance benefit from adding density or Zenodo. Other existing model families have matched point estimates only, without patient-refit uncertainty.

The analysis uses the empirically confirmed Zenodo AF-label mapping: `AF_annotation` 0=non-AF and 1=AF, one-based QRS indices at nominal 500 Hz, with labels assigned between adjacent QRS indices. NaN labels/ECG overlap, recording edges, and RR intervals over 10 seconds remain unknown. AFL/AT taxonomy, some finite noisy non-AF periods, and multiday clock drift remain unresolved. No Zenodo record was used in an original-cohort test set. DENSITY-AF-LONG synthetic qualification and independent review gates remain in force.

Aggregate paired existing metrics are in `experiments/af_density_longitudinal_phenotype/results/zenodo_incremental_existing_matched_metrics.csv`; refit summaries are in `zenodo_incremental_refit_bootstrap_summary.csv`. The bootstrap draw-level rows and patient-level inputs remain outside Git. Reproduction scripts are `07_incremental_zenodo_metric_pairs.py` and `08_incremental_zenodo_refit_bootstrap.py`.
