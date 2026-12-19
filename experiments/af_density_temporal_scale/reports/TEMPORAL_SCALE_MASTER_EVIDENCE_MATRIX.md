# Temporal-scale master evidence matrix

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

| Question | Main evidence | Key qualification |
| --- | --- | --- |
| Window eligibility and density saturation | `measurement_audit.csv`; Figure T1 | Longer windows select fewer patients; 15 min is feasibility only. |
| Density association by window | `natural_matched_associations.csv`, `direct_window_coefficient_contrasts.csv`; T2 | Refit bootstrap is exploratory and unadjusted for multiplicity. |
| Within/between and patient influence | `patient_stratified_robustness.csv`, `patient_influence.csv`; T3, T7 | Retrospective means; LTAFDB and small Zenodo subsets affect interpretation. |
| Incremental prediction | `timeframe_prediction_m03_m17.csv`, `matched_window_prediction.csv`, `three_holter_paired_uncertainty.csv`; T4 | Fixed-prediction intervals are not full training uncertainty. |
| Landmark and horizon | `landmark_kaplan_meier.csv`, `dynamic_density_interaction.csv`, `timeframe_prediction_m03_m17.csv`; T5–T6 | Different risk sets at landmarks; zero controls at strict density-defined H=24h. |
| Multiscale | `multiscale_associations.csv`, `multiscale_prediction.csv`, `zenodo_internal_multiday.csv` | Multiday findings depend on small internal Zenodo samples. |
| Nested window selection | `nested_loco_selection.csv` | 502 episodes/172 patients; selection uses training folds only. |
| Coverage and missing rhythm | `coverage_assignment_sensitivity.csv`, `agreement_bridging_sensitivity.csv`, `nonaf_gap_merging.csv` | Alternate assignments and bridging are sensitivity assumptions; gap merging uses confirmed non-AF only. |
| Refit uncertainty | `refit_prediction_bootstrap.csv`, `refit_48h_zenodo.csv` | Limited bootstrap replication; inspect valid draw counts. |
| SurvivalPFN and other existing models | [Zenodo model results](ZENODO_SURVIVAL_MODEL_RESULTS.md) | Reference setup only; Zenodo outcomes were examined previously. |

See [HRS interpretation update](HRS_2027_INTERPRETATION_UPDATE.md) for answers to the nine study questions, and [risk-set integrity audit](DATA_INTEGRITY_AUDIT.md) for structural checks.
