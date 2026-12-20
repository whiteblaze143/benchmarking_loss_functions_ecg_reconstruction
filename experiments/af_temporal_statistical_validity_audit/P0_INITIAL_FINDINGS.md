# Initial P0 findings

Status: investigation in progress. These checks do not establish overall model validity. Existing analyses and their primary estimands remain locked.

## Density representation in the actual analysis tables

In the frozen canonical manifest (618 episodes), 452 rows have defined six-hour density and positive burden. The remaining 166 have undefined density, zero burden, and `w6h_zero=1`. All 618 `w6h_density_fill` values match density with missing values filled with zero. In this eligible table, the indicator separates zero-AF histories from measured density. This does not establish how histories with inadequate coverage or unknown rhythm are handled before inclusion. Source: `experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet` and `experiments/af_termination_four_cohort_extension/scripts/common_survival.py:33-38`.

The separate raw-annotation analysis contains 670 eligible rows. All 153 undefined densities have `prior_af_present=0`, and all 517 defined densities have `prior_af_present=1`. No included row has a positive unknown-rhythm fraction. Its prediction feature sets include the presence indicator alongside zero-filled density (`experiments/af_density_rigorous_audit_v2/run_real_data_audit.py:541-570` in the separate rigorous-audit checkout). This is an observed property of these eligible tables, not a test of every exclusion pathway or preprocessing fold.

The earlier history comparator includes both `w6h_density_fill` and `w6h_zero` in its density-augmented arms (`experiments/af_density_estimand_validity_audit/scripts/history_comparators.py:26`).

## Literature correction

The [Rosman correction](https://doi.org/10.1093/eurheartj/ehag771) identifies a decimal error in the reported observed and simulated one-year stroke risks. The corrected values are 0.73% and 0.70% for the VHA cohort, and 0.49% and 0.50% for the UNC cohort. The correction text identifies these risk figures, not a change in the density definition. The primary article and supplements still require review before comparing methods.

## Remaining work

Complete the 28-part specification, including source-to-analysis inventory, transformations, temporal eligibility, leakage, model assumptions, patient dependence, censoring, calibration, uncertainty, simulations, literature, all 15 deliverables, and a requirement-by-requirement completion audit. These preliminary checks are not a final conclusion.

## Canonical feature and landmark arithmetic

`check_canonical_features.py` independently recomputed the stored transformations for all 618 canonical episodes. `w6h_log_runs=log1p(w6h_runs)`, `w6h_log_recency=log1p(w6h_recency_sec)` with 21,600 seconds substituted when unavailable, and `log_exact_last_dur=log1p(exact_last_af_dur_sec)` with zero substituted when unavailable. `has_prior_af` equals the availability of the preceding duration. There were no mismatches or missing comparisons at tolerance 1e-8. Both `landmark_sec=onset_sec+360` and `remaining_sec=dur_sec-360` held within 4e-12 seconds. See `CANONICAL_FEATURE_CHECK.csv`.

These are arithmetic checks against columns in the same saved manifest. They do not independently establish that the source annotations or past-episode duration are correct, that missing-value conventions are clinically appropriate, or that the transformations have an adequate functional form. The recency fallback represents the lookback window length, not a measured termination time. The episode-level source timelines still need independent verification.

Command: `/home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/check_canonical_features.py /home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet experiments/af_temporal_statistical_validity_audit/CANONICAL_FEATURE_CHECK.csv`, run from the rigorous-audit checkout.

## Independent timeline comparison and prior-onset limitation

`check_timeline_history.py` reconstructed the most recent AF segment and the last AF offset within the six-hour window from the separate saved canonical rhythm timeline. All 618 stored previous-duration values, including missing values, and all 618 recency values agreed within 1e-4 seconds. The check does not inspect ECG waveforms or independently validate the annotations.

Seventeen of the 508 episodes with a recorded prior duration have an unconfirmed prior onset in the canonical timeline: 10 IRIDIA, 3 LTAFDB, and 4 SHDB. Their recorded duration measures the observed AF segment and may be shorter than the true prior episode. The original feature builder checks for unknown rhythm between the prior offset and the index onset but does not require the prior onset to be observed (`experiments/density_af_hrs2027/00_build_canonical_dataset.py:175-181`). Therefore calling every such value an exact complete episode duration is not justified. The existing separate boundary audit reported the same 17 left-censored prior onsets in `experiments/spitaler_aligned_af_entrenchment/reports/PRIOR_EPISODE_BOUNDARY_VALIDITY_REPORT.md`. Magnitude and impact on fitted models remain to be tested.

The per-cohort aggregate is `TIMELINE_HISTORY_CHECK.csv`. Patient-level data were read locally and not exported. Command: `/home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/check_timeline_history.py /home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet /data/mithunmanivannan/datasets/zenodo_23921320/final_clinical_inference_local/canonical_timelines.parquet experiments/af_temporal_statistical_validity_audit/TIMELINE_HISTORY_CHECK.csv`.

## Prior-onset sensitivity in the original Cox models

The boundary audit flags 17 eligible episodes with a prior AF segment whose onset follows unknown rhythm. Seven are density-defined and therefore enter the original density models. A new exploratory sensitivity excludes those seven episodes, using the same original cohort-stratified Cox specifications, Efron ties, ridge penalty 1e-6, and patient-clustered standard errors. Source and results are in `prior_boundary_sensitivity.py` and `PRIOR_BOUNDARY_COX_SENSITIVITY.csv`.

| Population | Episodes | Patients | Burden-adjusted density HR (95% CI) | History-adjusted density HR (95% CI) |
| --- | ---: | ---: | --- | --- |
| All density-defined | 452 | 106 | 0.946 (0.899–0.996) | 1.039 (0.964–1.119) |
| Prior onset confirmed | 445 | 103 | 0.955 (0.904–1.008) | 1.041 (0.965–1.123) |

The full-population estimates reproduce the earlier locked models. Exclusion changes the study population, and no paired test of the coefficient difference was performed. This sensitivity does not recover the unknown true duration or establish that truncated prior duration caused any change in the estimates. It also does not address prediction-model performance after retraining.

## Feature registry and redundant history counts

An initial machine-readable registry of the 13 features in locked A1–A6 is in `FEATURE_DICTIONARY.csv`. It records formulas, time windows, missingness conventions, model arms and verification status. This covers those locked feature arms only; the requested registry across all model families, raw-audit features, ECG features, demographics and treatment variables remains incomplete.

The old feature dictionary describes `has_prior_af` as a prior run in the six-hour window. The actual implementation in `experiments/density_af_hrs2027/04_multiscale_history.py:77-79` defines it as availability of `exact_last_af_dur_sec`, which can refer to an earlier episode in the same recording beyond six hours. In the 618-row canonical table, 56 episodes have `w6h_zero=1` and `has_prior_af=1`; 110 have `w6h_zero=1` and `has_prior_af=0`. The implemented and documented meanings therefore differ. The six-hour recency fallback for both groups is a convention and does not encode actual recovery beyond six hours.

In all 618 canonical episodes, `f4_n_prior_resolved_60m` equals `f4_n_prior_term_60m + f4_n_prior_nonterm_60m`. The locked A5/A6 models contain all three, creating exact linear dependence before penalization. Their regularized prediction models can fit, but individual coefficients cannot be interpreted as independently identified effects for those three counts. This is a structural property of the feature design, not evidence that the predictions are invalid. Coefficient stability, alternative representations and cross-cohort performance still require evaluation.
