# Multiscale density

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

Models compare conventional history plus matched window burdens against the same baseline plus the listed density measures. Multi-day models below use internal patient-grouped Zenodo validation.

| scale_set | validation | model | n_episodes | n_patients | pooled_auroc | delta_auc | delta_ci_lo | delta_ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1h_6h | four_cohort_LOCO | M03_RegDiscreteLogit | 541 | 101 | 0.658 | -0.014 | -0.040 | 0.010 |
| 1h_6h | four_cohort_LOCO | M17_LogisticHazard | 541 | 101 | 0.681 | -0.009 | -0.036 | 0.015 |
| 3h_24h | ZENODO_internal_patient_grouped | M03_RegDiscreteLogit | 134 | 12 | 0.546 | 0.080 | 0.011 | 0.312 |
| 3h_24h | ZENODO_internal_patient_grouped | M17_LogisticHazard | 134 | 12 | 0.502 | 0.076 | -0.015 | 0.316 |
| 6h_48h | ZENODO_internal_patient_grouped | M03_RegDiscreteLogit | 121 | 13 | 0.523 | 0.133 | 0.036 | 0.394 |
| 6h_48h | ZENODO_internal_patient_grouped | M17_LogisticHazard | 121 | 13 | 0.472 | 0.115 | 0.011 | 0.323 |
| all_five | ZENODO_internal_patient_grouped | M03_RegDiscreteLogit | 109 | 11 | 0.510 | 0.106 | 0.021 | 0.335 |
| all_five | ZENODO_internal_patient_grouped | M17_LogisticHazard | 109 | 11 | 0.434 | -0.041 | -0.172 | 0.029 |

Several small Zenodo-only comparisons have positive fixed-prediction increments, including 3h/24h and 6h/48h. Their patient counts are 12–13, their validation is internal, and model-refitting uncertainty can be wider than intervals conditional on fixed predictions. Results vary by model and scale; they do not establish a generalizable multiscale benefit. The five-scale 95%-coverage Zenodo sample has 109 episodes from 11 patients. Pairwise and five-scale Cox models are in `multiscale_associations.csv`.
