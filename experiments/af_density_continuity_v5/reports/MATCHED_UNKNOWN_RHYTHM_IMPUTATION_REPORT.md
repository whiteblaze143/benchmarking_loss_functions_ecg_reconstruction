# Matched unknown-rhythm imputation sensitivity for AF density

**Status:** exploratory paired sensitivity completed on disjoint windows from the mapped 39-record Zenodo timeline. The analysis measures how two point assumptions about unknown time change density on identical eligible windows; it does not make either assumption a bound or preferred clinical estimate.

## Design

At 6, 12, 24, 48, and 72 hours, the analysis evaluated consecutive nonoverlapping windows beginning at the start of each record. Unknown intervals were separately assigned to non-AF and AF. A window entered the paired comparison only if both assumptions passed the same 95% known-time coverage rule and Charitos density was defined under both. The matching key was record, window index, and horizon. Eligibility counts are shown for each scenario before restriction to the shared set.

For each shared window, the contrast was density under unknown→AF minus density under unknown→non-AF. Windows were stratified as complete-known or partial-unknown. Within each stratum, window contrasts were first averaged within patient; percentile intervals resampled patients (5,000 draws). Complete-known windows have a zero contrast by construction. These intervals describe the patient-level paired difference in this cohort.

## Eligibility

| Window (h) | Candidate windows | Eligible windows: unknown→non-AF | Eligible windows: unknown→AF | Matched windows | Patients eligible: non-AF / AF | Patients with matched windows | Strict complete-coverage density-defined windows / patients |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1,046 | 202 | 433 | 180 | 37 / 39 | 36 | 91 / 27 |
| 12 | 514 | 151 | 283 | 138 | 36 / 39 | 35 | 50 / 23 |
| 24 | 243 | 100 | 170 | 94 | 35 / 38 | 35 | 18 / 13 |
| 48 | 111 | 65 | 90 | 62 | 35 / 37 | 35 | 4 / 4 |
| 72 | 72 | 50 | 60 | 49 | 34 / 37 | 34 | 1 / 1 |

At each horizon, the AF imputation made more windows eligible. Among patients, two to three additional records had an eligible AF-imputed window at 6–72 hours; no patient was uniquely eligible under non-AF imputation. The matched patient comparison therefore excludes AF-only windows and should be read alongside the eligibility differences above.

## Paired density differences

| Window (h) | Shared-window stratum | Windows / patients | Mean patient-level difference, AF minus non-AF (95% patient-bootstrap interval) |
|---:|---|---:|---:|
| 6 | All matched | 180 / 36 | -0.060 (-0.102, -0.025) |
| 6 | Complete-known | 91 / 27 | 0.000 (0.000, 0.000) |
| 6 | Partial-unknown | 89 / 25 | -0.125 (-0.191, -0.064) |
| 12 | All matched | 138 / 35 | -0.082 (-0.135, -0.040) |
| 12 | Complete-known | 50 / 23 | 0.000 (0.000, 0.000) |
| 12 | Partial-unknown | 88 / 28 | -0.127 (-0.191, -0.076) |
| 24 | All matched | 94 / 35 | -0.090 (-0.151, -0.036) |
| 24 | Complete-known | 18 / 13 | 0.000 (0.000, 0.000) |
| 24 | Partial-unknown | 76 / 30 | -0.111 (-0.183, -0.048) |
| 48 | All matched | 62 / 35 | -0.121 (-0.191, -0.061) |
| 48 | Complete-known | 4 / 4 | 0.000 (not estimable) |
| 48 | Partial-unknown | 58 / 33 | -0.129 (-0.203, -0.065) |
| 72 | All matched | 49 / 34 | -0.130 (-0.199, -0.070) |
| 72 | Complete-known | 1 / 1 | 0.000 (not estimable) |
| 72 | Partial-unknown | 48 / 34 | -0.130 (-0.201, -0.070) |

The paired estimates show that the imputation choice changes the measured density in windows containing unknown time. The contrast is near zero in every complete-known window, as it should be. At longer durations, almost all matched windows contain some unknown time; strict complete-coverage support is very small at 48–72 hours. The result does not indicate which imputation is correct, and eligibility changes remain part of the sensitivity rather than being hidden by matching.

## Limits and reproducibility

Only 39 Zenodo records are represented. Windows repeat within patient, so patient resampling and equal patient weighting were used. The density definition is undefined at zero or complete AF burden; such windows remain in candidate and eligibility flow but not in the density-paired comparison. This is an exploratory point-imputation sensitivity, not a missing-data model, worst-case bound, or confirmatory analysis.

Aggregate outputs are `experiments/af_density_longitudinal_phenotype/results/zenodo_matched_imputation_eligibility_v1.csv` and `zenodo_matched_imputation_density_difference_v1.csv`. Reproduction script: `experiments/af_density_longitudinal_phenotype/12_matched_imputation_windows.py`.
