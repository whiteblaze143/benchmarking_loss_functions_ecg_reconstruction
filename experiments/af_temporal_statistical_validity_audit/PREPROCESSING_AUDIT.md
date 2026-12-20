# Prediction preprocessing and person-period audit

Status: partial. The checks below concern the committed three-cohort benchmark and shared four-cohort code. The complete model inventory, numerical fold-isolation tests, prior-outcome timestamp verification, and investigation of alternative time representations remain pending.

## Training and held-out separation

In `experiments/af_termination_survival_benchmark/scripts/03_predictive_benchmark.py:345-390`, leave-one-cohort-out splits are formed by cohort, and the fivefold patient analysis uses `GroupKFold` with patient IDs. The frozen canonical manifest has no patient ID assigned to more than one cohort. Reconstructing the patient folds gave zero overlapping patient IDs between training and test sets in every fold. This verifies the grouping on this manifest, not cross-dataset identity across separately sourced cohorts.

Within `run_model_on_split` at lines 235-239, median imputation and standardization are fit on the supplied training matrix and applied to the test matrix. The empirical-Bayes prior in the benchmark's split loop is estimated from training counts before it is applied to the test counts. `experiments/af_termination_four_cohort_extension/scripts/common_survival.py:245-255` similarly fits the imputer and scaler on its training frame. This is a code-path inspection, not yet a mechanical test of every model or a verification of the availability of the underlying counts.

## Five-minute person-period construction

Both the original benchmark (`03_predictive_benchmark.py:114-145`) and shared extension (`common_survival.py:210-235`) build bins of 300 seconds from the six-minute landmark to one hour. A termination at a bin's upper boundary is assigned as an event in that bin. An episode censored strictly inside a bin contributes no outcome for that incomplete bin, but earlier complete bins contribute survival observations. Censoring at a bin boundary contributes a survival observation through that boundary. A seven-case deterministic check covering these boundary rules passed in `check_person_period.py`.

In the 618-episode canonical manifest, 12 episodes were censored within the first hour and within a five-minute bin. Three were censored in the first bin and contribute no complete person-period to this likelihood. Six such episodes were from IRIDIA and six from LTAFDB; none were from SHDB. See `PERSON_PERIOD_CHECK.csv`. This count alone does not establish noninformative censoring or quantify the effect on fitted predictions.

M17 feeds normalized bin index as a single numeric input to a 32-unit ReLU network and trains binary cross-entropy with AdamW for 100 iterations (`common_survival.py:390-405`). Cumulative survival is built from the product of conditional survival probabilities. A flexible input-output mapping does not establish that the learned baseline hazard represents duration dependence adequately. Assessing time flexibility, convergence and calibration remains necessary.

## Known censoring issue

The earlier shared `compute_ipcw_weights` truncates follow-up times at the prediction horizon before fitting the censoring Kaplan–Meier estimator (`common_survival.py:95-118`). An existing later audit identified and corrected this evaluator. Historical results must be labeled by evaluator and standard versus normalized Brier definition. Correct formula implementation alone does not establish independent censoring.

## Prior-outcome availability

`check_prior_outcome_timing.py` independently reconstructed prior one-hour termination and nontermination counts from the earlier rows of the frozen canonical manifest, grouped by cohort, patient, and recording. The current episode is excluded. A previous termination is counted only when its observed offset is within its own 66-minute onset clock and no later than the current six-minute landmark. A previous nontermination is counted only when its observed follow-up and the current landmark both extend to that prior 66-minute clock. All three stored count columns agreed for all 618 episodes (`PRIOR_OUTCOME_TIMING.csv`). The analysis reproduced 2,890 prior resolved counts summed over index episodes. This sum repeats the same prior event when it is available to multiple later index episodes and is not a count of unique AF episodes.

This check uses saved eligible manifest rows as candidate history. It does not independently inspect every source rhythm transition, validate spontaneous conversion, or verify sustained-endpoint confirmation. The original history deliberately omits previous episodes that failed six-hour eligibility. An earlier expanded-history analysis examined known-onset prior episodes lasting beyond six minutes without imposing the prior episode's six-hour eligibility. Its aggregate table reports additional resolved history for 267 of 618 Holter index episodes across 45 patients (`experiments/af_density_estimand_validity_audit/results/prior_history_availability.csv`). That earlier result remains a separate exploratory definition and needs code and outcome review before it is treated as a replacement for the locked feature.

Command: `/home/mithunmanivannan/.venv/bin/python experiments/af_temporal_statistical_validity_audit/check_prior_outcome_timing.py /home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet experiments/af_temporal_statistical_validity_audit/PRIOR_OUTCOME_TIMING.csv`, run from the rigorous-audit checkout.

## Raw-annotation prior segment boundaries

For all 670 raw immediate-transition eligible episodes, `check_raw_prior_boundaries.py` independently matched the saved previous-AF duration to the staged rhythm timeline. Of 566 episodes with a recorded prior AF segment, 23 had no observed non-AF-to-AF transition at the start of that prior segment. In 13 IRIDIA episodes, unknown rhythm occurred between the end of the last observed prior AF segment and the current onset. A complete six-hour pre-onset window does not rule out an unknown interval earlier in the same recording.

The raw feature extractor calculates previous duration and time since last observed AF offset across the same recording without excluding intervening unknown rhythm (`experiments/af_density_rigorous_audit_v2/af_audit/metrics.py:380-391`). Those features are computable from past observations, but the last observed segment is not necessarily the true most recent AF episode when the intervening rhythm is unknown. A duration with an unobserved start may also be truncated. These are measurement and representation limitations, not demonstrated future-data leakage. The effect on model coefficients and prediction has not yet been evaluated. This check concerns the tau=0 raw analysis; whole-trajectory bridging can change prior segments and needs separate verification. Aggregate counts are in `RAW_PRIOR_BOUNDARY_CHECK.csv`.

The raw logistic models use minutes in `log1p_prev_dur_min` and `log1p_iei_min`; the locked benchmark uses seconds inside the corresponding logarithms. These transforms are not equivalent up to a constant because `log1p(seconds/60)` is not a linear rescaling of `log1p(seconds)`. Their fitted coefficients and predictions should therefore not be compared as if only display units changed. The expanded `FEATURE_DICTIONARY.csv` documents 13 locked-arm and 12 raw-model definitions; complete coverage of ECG features, demographics and alternative models remains pending.

### Sensitivity to uncertain prior boundaries

In the raw immediate-transition population, 10 of the 517 density-defined episodes had a previous AF segment with an unconfirmed onset or unknown rhythm between that segment and the index episode. Excluding them left 507 episodes from 110 patients. The cohort-stratified burden-adjusted density HR changed from 0.911 (patient-clustered 95% CI 0.870–0.954) to 0.922 (0.879–0.967). The history-adjusted density HR changed from 0.989 (0.936–1.045) to 0.992 (0.939–1.049). `RAW_BOUNDARY_COX_SENSITIVITY.csv` and `raw_boundary_sensitivity.py` contain the aggregate results and code. The full-population estimates reproduce the existing raw audit.

This sensitivity changes the analyzed episodes and did not compute a paired coefficient-difference interval. It does not correct unknown true prior durations or assess effects on prediction. It concerns tau=0 raw annotations only; the sustained whole-trajectory definition needs its own boundary analysis.

## Mechanical training-isolation checks

`check_training_isolation.py` refit the shared four-cohort prediction implementation of M03 and M17 on each pair of the three canonical Holter cohorts, holding out the third. The A5 history-plus-prior-outcomes feature set was used. Across all six fits, training and held-out patient IDs were disjoint. The fitted imputer medians and scaler means matched independently calculated training-only values exactly. The empirical-Bayes prior parameters matched the training-frame calculation.

Changing every held-out episode's observed remaining time and termination label left the fitted model's held-out predictions and survival curves unchanged to numerical precision. All predicted discrete survival curves were non-increasing. Aggregate results are in `TRAINING_ISOLATION_CHECK.csv`.

This tests the shared implementation on one feature arm and three cohort splits. It does not prove that historical covariates were measured correctly, assess hyperparameter selection over earlier analyses, test every model family, or guarantee no information was used during dataset construction. The loaded shared module globally suppresses warnings, so these checks do not establish absence of training warnings. The timestamp reconstruction and source-boundary limitations above remain relevant. This was a new refit check, not a claim that the previously saved original models were generated by these exact new fits.
