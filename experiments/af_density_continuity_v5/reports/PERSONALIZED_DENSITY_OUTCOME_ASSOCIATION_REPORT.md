# Within-patient recent AF density and subsequent rhythm outcomes

**Status:** exploratory lagged associations completed under two 95%-coverage unknown-time assumptions. The strict complete-coverage analysis had no eligible baseline densities. These are retrospective results on one 39-patient Zenodo cohort, not confirmatory evidence.

## Frozen design and corrected estimand

The first 48 hours were retained as a baseline eligibility/reference descriptor. Nonoverlapping 24-hour recent-density windows began at hour 48; each was followed by a separate nonoverlapping 24-hour outcome window. A pair required defined first-48-hour and recent density and the coverage rule to pass in all three windows. The corrected fixed-effects model uses recent 24-hour density directly, adjusts for recent-window AF burden, weights patients equally, and uses patient-cluster bootstrap intervals (2,000 resamples). The coefficient describes within-patient changes in recent density. It does not estimate the added value of a patient-specific baseline: subtracting a fixed baseline density from every recent value cancels exactly when the exposure is centered within patient. The baseline-disagreement moderation uses the absolute difference between the two baseline 24-hour densities as a noisy disagreement proxy; it is not a calibrated reliability estimate.

For initiation/termination rates, only directly adjacent, observed AF↔non-AF transitions were counted; no transition was inferred across an unknown interval. Rates used known source-state hours. A fully observed episode required known non-AF before and after the AF run. Episodes crossing a window boundary were excluded from the completed-episode summary. The ≥6-hour episode count is descriptive because it occurred in very few patients.

## Support

| Unknown-time scenario | Patients with defined 48-hour baseline | Patients with baseline 24-hour disagreement measure | Eligible predictor/outcome windows | Patients with ≥2 eligible windows in burden model |
|---|---:|---:|---:|---:|
| 95% coverage; unknown→AF | 34 | 23 | 76 | 22 |
| 95% coverage; unknown→non-AF | 22 | 10 | 38 | 12 |
| Strict complete coverage | 0 | 0 | 0 | 0 |

Only 17 patients contributed 38 eligible windows under unknown→non-AF and 31 patients contributed 76 under unknown→AF. With the additional requirement of at least two observations per patient, the burden models used 12 and 22 patients, respectively. The moderation models used 7 and 16.

Observed transition exposure was uneven across windows. Median known AF exposure (IQR) was 0.95 (0.00–4.92) hours under unknown→non-AF and 0.004 (0.00–2.69) hours under unknown→AF; median known non-AF exposure was 22.98 (18.75–23.94) and 23.74 (21.12–23.99) hours. The paired windows contained 235/240 directly observed initiations/terminations under unknown→non-AF and 336/335 under unknown→AF. These repeated window counts are summarized from 17 and 31 patients, respectively. The small and imputation-dependent AF exposure explains the unstable termination-rate estimates.

## Within-patient recent-density associations

Effects are changes in the outcome per 0.1-unit within-patient increase in recent 24-hour density, conditional on recent-window burden and patient fixed effects. Intervals are percentile patient-cluster bootstrap 95% intervals. These are associations, not out-of-sample predictions.

| Outcome | Unknown→non-AF: effect (95% interval); patients/windows | Unknown→AF: effect (95% interval); patients/windows |
|---|---|---|
| Next-window AF burden (imputed) | -0.110 (-0.165, -0.007); 12/33 | -0.014 (-0.053, +0.016); 22/67 |
| Next-window AF fraction of observed known time | -0.110 (-0.164, -0.002); 12/33 | -0.015 (-0.055, +0.015); 22/67 |
| AF initiation rate per known non-AF hour | -0.060 (-0.214, +0.004); 12/32 | -0.037 (-0.106, +0.020); 22/66 |
| AF termination rate per known AF hour | +77.428 (-1.381, +323.455); 8/23 | -22.927 (-103.807, +4.263); 13/33 |
| Longest fully observed AF episode (hours) | -0.262 (-1.110, -0.049); 12/33 | +0.107 (-0.332, +0.494); 22/67 |

For next-window AF burden, the unknown→non-AF estimate was negative and its interval excluded zero, whereas the unknown→AF estimate was smaller and its interval included zero. Longest completed-episode duration showed the same assumption sensitivity. Initiation-rate intervals included zero in both scenarios. Termination-rate estimates were extremely unstable: median known AF exposure per outcome window was 0.95 hours under unknown→non-AF and 0.004 hours under unknown→AF. The resulting rate coefficients should not be interpreted as physiological termination effects.

Only one patient/window under unknown→non-AF and two patients/windows under unknown→AF had a fully observed episode lasting at least 6 hours. The threshold association was therefore not fitted; counts are in `zenodo_patient_density_outcome_support.csv`.

## Baseline-disagreement moderation

The interaction asks whether the within-patient density-deviation association changes with one standard deviation greater disagreement between the two baseline 24-hour densities. Every interval crossed zero; the 7–16-patient support and noisy proxy do not establish effect modification.

| Outcome | Unknown→non-AF: interaction (95% interval); patients/windows | Unknown→AF: interaction (95% interval); patients/windows |
|---|---|---|
| Next-window AF burden (imputed) | -0.098 (-0.134, +0.136); 7/21 | -0.032 (-0.062, +0.004); 16/50 |
| Next-window AF fraction of observed known time | -0.098 (-0.137, +0.184); 7/21 | -0.033 (-0.061, +0.005); 16/50 |
| AF initiation rate per known non-AF hour | +0.163 (-0.126, +0.195); 7/20 | +0.005 (-0.153, +0.047); 16/49 |
| AF termination rate per known AF hour | -49.532 (-1266.306, +323.639); 6/18 | +10.364 (-38.182, +278.692); 11/28 |
| Longest fully observed AF episode (hours) | +0.158 (-2.608, +4.924); 7/21 | +0.035 (-0.214, +0.159); 16/50 |

## Parameterization audit

The previous report labeled this exposure as recent-minus-baseline density and described it as a personalized deviation. Under the fitted patient fixed effects, that subtraction is removed by within-patient centering. The corrected code now uses recent density directly. In the same eligible windows, all 20 estimable comparisons (two imputations × five outcomes × with/without the reliability interaction) matched within 2.5×10⁻¹⁴; the ten strict complete-coverage fits remained non-estimable. The comparison is in `zenodo_patient_density_parameterization_equivalence_v2.csv`. This analysis therefore does not test whether a personalized baseline improves prognosis.

## Interpretation and limits

The strict analysis was not estimable. Relaxed results changed with unknown-time imputation, and within-patient associations were supported by only 12–22 patients. Baseline-disagreement interactions were imprecise, and the completed 6-hour episode outcome was too rare for an association analysis. This does not establish a stable personal density phenotype or show that a change in density predicts future AF. No threshold or alert is supported. Age/sex-adjusted models were not fit.

The confirmed annotation mapping was used: `AF_annotation` 0=non-AF and 1=AF. NaN labels/ECG overlap, recording edges, and RR intervals over 10 seconds remain unknown. AFL/AT taxonomy, finite noisy non-AF periods, and multiday clock drift remain separate limitations. Prior outcomes have been examined; these findings are retrospective and exploratory and do not release the DENSITY-AF-LONG confirmatory gates.

The original v1 outputs are retained as the historical result. Corrected aggregate results are in `experiments/af_density_longitudinal_phenotype/results/zenodo_patient_density_outcome_associations_v2.csv`, `zenodo_patient_density_outcome_flow_v2.csv`, and `zenodo_patient_density_outcome_support_v2.csv`. Patient-level paired windows and flow remain outside Git. The parameterization check is `zenodo_patient_density_parameterization_equivalence_v2.csv`. Reproduction code: `experiments/af_density_longitudinal_phenotype/11_density_deviation_future_associations.py`.
