# Conditional temporal specificity of AF density

**Status:** corrected exploratory surrogate and held-out-patient prediction analysis completed on the strictly observed subset. Results are sparse at the patient level and do not establish independent prognostic information. The v2 rerun supersedes the v1 event counts and estimates below; v1 files remain in the repository as the historical result.

## Question and definitions

The analysis asked whether Charitos density in the six hours before an AF episode starts improves prediction of that episode's annotated duration until the next non-AF interval, beyond burden and conventional episode-history summaries. The 6 h history was fully known, contained at least two AF episodes, and had defined density. Target episodes were counted only when the annotation immediately after the AF run was non-AF; right-censored episodes were excluded. These choices define a retrospective exploratory endpoint, not a clinical risk endpoint.

## Surrogate reference model

For each history, 250 layouts were generated using a symmetric Dirichlet distribution over non-AF gaps. Episode durations were randomly ordered, while observation duration, total AF time, episode count, individual duration multiset, and longest duration were preserved. Episodes could not overlap or cross the window boundaries. The primary set included only fully observed histories, so no unknown interval was moved, filled, or relabeled.

Two restrictive versions were evaluated separately: (1) preserve whether AF occupied the left window edge; and (2) fix the immediately preceding AF episode's original start and duration, thereby preserving its recovery gap to the target onset. The surrogate mean and standard deviation define a conditional residual and standardized score only when variance is positive. This declared distribution is a reference model, not a permutation test.

Independent synthetic tests verified preservation of AF episode count, total and individual episode durations, longest episode, nonoverlap, window bounds, left-edge state when constrained, and the fixed preceding-episode/recovery gap when constrained. Two additional tests cover immediate successor matching, including a nonadjacent start that falls within NumPy's default relative tolerance: **5 tests passed**.

## Episode-boundary correction

The v1 target-outcome code used `np.isclose(start_sec, offset, atol=1e-6)` without setting `rtol=0`, then selected the first matching interval. At 144 hours, the default relative tolerance can admit starts about 5.18 seconds from the AF offset; because it matches on both sides of the offset, the first match may be the final AF interval itself. The corrected code locates the immediately succeeding sorted interval and requires its start to be within 1 microsecond of the AF offset and its label to be non-AF. A fresh comparison against the saved v1 event keys found 34 additional qualifying histories; in all 34, the old first close match was an AF row while the immediate adjacent successor was non-AF. No v1 history was excluded. The corrected sample is 528 histories from the same 11 patients. This changes the prediction summaries, so the old values below are superseded by v2.

## Observed density against the surrogate reference

The corrected 528 six-hour histories had higher Charitos density than the declared gap-placement surrogate expectation on average. Patient means were calculated first, then patients were resampled for percentile intervals; repeated event histories were not treated as independent. The primary surrogate showed a mean patient-level observed-minus-surrogate density of 0.184 (95% patient-bootstrap interval, 0.098–0.271) and mean standardized score of 1.687 (0.951–2.465); 9 of 11 patient means were positive. Preserving the left-edge state gave a residual of 0.194 (0.111–0.276), standardized score 1.785 (1.063–2.534), and 10/11 positive patients. Anchoring the immediately preceding episode and recovery interval gave 0.223 (0.139–0.309), standardized score 2.107 (1.283–2.926), and 10/11 positive patients. All 528 histories had scores under all three surrogate variants.

These are comparisons with a specified symmetric-Dirichlet gap-placement model, not permutation-test p-values. The result says observed arrangements are more concentrated than these reference layouts in this small Zenodo sample. It does not establish unique information beyond conventional history or generalize to the original Holter cohorts. The aggregate patient-bootstrap summary is `experiments/af_density_longitudinal_phenotype/results/zenodo_conditional_surrogate_null_summary.csv`.

## Support and results

There were 528 fully observed eligible pre-onset histories, but they came from only 11 patients. Each patient contributed repeated event histories, so all validation splits were grouped by patient and summary errors were first calculated within patient. All 528 primary, edge-constrained, and anchored histories had nonzero surrogate variance with 250 feasible surrogate draws. There were only 11 independent patient groups; the event count does not make the clinical evidence large.

Five-fold patient-grouped cross-validation compared a conventional-history ridge model (burden, episode count, longest-episode share, immediately preceding episode duration, recovery interval) with models adding the observed density or standardized surrogate score. The outcome was log target-episode duration. Uncertainty intervals are paired patient-bootstrap 95% intervals for the mean change in patient-level RMSE; negative values indicate lower error.

| Model | Events / patients | Mean patient-level CV RMSE, log seconds | RMSE change vs conventional (95% patient-bootstrap CI) |
|---|---:|---:|---:|
| Conventional history | 528 / 11 | 2.125 | Reference |
| Add canonical density | 528 / 11 | 2.134 | +0.009 (-0.055, 0.079) |
| Add primary surrogate z-score | 528 / 11 | 2.121 | -0.004 (-0.071, 0.068) |
| Add left-edge-preserving z-score | 528 / 11 | 2.117 | -0.008 (-0.078, 0.065) |
| Add preceding-episode/recovery-preserving z-score | 528 / 11 | 2.120 | -0.005 (-0.065, 0.052) |

The intervals span improvement and worsening. With only 11 patients and histories from one mapped cohort, the estimates are too imprecise to distinguish useful incremental signal from noise. In the corrected run, cubic burden terms had a patient-macro CV RMSE of 2.400; adding density×burden or surrogate-z×burden increased it to 2.538 and 2.451. Relative to that cubic-burden model, the paired patient-bootstrap RMSE changes were +0.138 (95% CI -0.005, 0.339) for density and +0.051 (-0.045, 0.152) for surrogate z. The former flexible-burden reduction reported in v1 did not persist after the event correction. Age/sex adjustment was not fit. No original Holter cohort-specific estimate is available from this Zenodo-only mapped analysis.

To check patient influence, grouped-CV contrasts were recomputed after omitting each patient in turn. The density-added model's RMSE change versus conventional history ranged from -0.013 to +0.089 across omissions; the primary surrogate z-score change ranged from -0.034 to +0.070. Against the cubic-burden model, the density interaction change ranged from +0.004 to +0.156, and the surrogate interaction from +0.017 to +0.087. These ranges show that the estimates depend on which patients are included and do not support a stable incremental effect. Corrected aggregate influence results are in `zenodo_conditional_surrogate_influence_v2.csv`.

## Limits and interpretation

The observed histories tended to exceed the declared surrogate density reference, but the primary predictive result does not show that density adds predictive value beyond the included conventional summaries. The restrictive z-score comparisons are also inconclusive. Episode-duration composition was fixed exactly in each surrogate, but the predictive adjustment uses a compact set of episode-history summaries rather than entering the entire duration multiset as model covariates. Outcomes in these Zenodo recordings have been examined previously; this remains retrospective/exploratory. The AF-label mapping (`0=non-AF`, `1=AF`) is empirically confirmed. AFL/AT taxonomy, finite noisy non-AF time, and multiday clock drift remain separate interpretation limits. No association here establishes a mechanism or an independent biomarker.

Patient-level histories remain outside Git. The corrected aggregate tables are `experiments/af_density_longitudinal_phenotype/results/zenodo_conditional_surrogate_prediction_v2.csv`, `zenodo_conditional_surrogate_strata_v2.csv`, `zenodo_conditional_surrogate_null_summary_v2.csv`, and `zenodo_conditional_surrogate_influence_v2.csv`. The earlier unversioned tables are retained as the v1 historical result and should not be used for current claims. Reproduction code and tests are `experiments/af_density_longitudinal_phenotype/06_conditional_surrogate.py` and `test_conditional_surrogate.py`.
