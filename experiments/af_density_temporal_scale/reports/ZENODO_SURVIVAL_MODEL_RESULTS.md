# Zenodo held-out survival model results

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

These are the previously completed reference-setting results: the original three Holter cohorts trained the model and Zenodo was held out. There were 116 Zenodo episodes from 16 patients, with 84 terminations by 60 minutes. A5 is conventional history plus prior outcomes; A6 adds density. AUROC measures discrimination; Brier measures probability error, with lower values better. The AUROC, Brier and bootstrap intervals below use the corrected untruncated censoring weights; Harrell C-index and integrated Brier score are from the original model evaluation. Patient bootstrap intervals are wide.

| model | arm | n_episodes | n_patients | n_events_60m | auroc_corrected | levelB_auroc_ci_lo | levelB_auroc_ci_hi | brier_std_corrected | harrell_c_index | ibs_5m_60m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M01_CoxPH | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.728 | 0.529 | 0.961 | 0.160 | 0.636 | 0.198 |
| M01_CoxPH | A6_Pers_Density | 116 | 16 | 84 | 0.719 | 0.534 | 0.953 | 0.161 | 0.625 | 0.202 |
| M03_RegDiscreteLogit | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.754 | 0.568 | 0.959 | 0.154 | 0.645 | 0.195 |
| M03_RegDiscreteLogit | A6_Pers_Density | 116 | 16 | 84 | 0.746 | 0.572 | 0.961 | 0.154 | 0.633 | 0.199 |
| M06_WeibullAFT | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.721 | 0.522 | 0.959 | 0.157 | 0.633 | 0.201 |
| M06_WeibullAFT | A6_Pers_Density | 116 | 16 | 84 | 0.711 | 0.523 | 0.952 | 0.158 | 0.620 | 0.204 |
| M12_XGBoost_Cox | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.757 | 0.580 | 0.974 | 0.150 | 0.665 | 0.188 |
| M12_XGBoost_Cox | A6_Pers_Density | 116 | 16 | 84 | 0.776 | 0.637 | 0.975 | 0.146 | 0.666 | 0.187 |
| M14_LightGBM_Discrete | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.768 | 0.624 | 0.968 | 0.140 | 0.650 | 0.185 |
| M14_LightGBM_Discrete | A6_Pers_Density | 116 | 16 | 84 | 0.766 | 0.634 | 0.963 | 0.141 | 0.656 | 0.186 |
| M16_DeepSurv | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.814 | 0.693 | 0.970 | 0.146 | 0.671 | 0.188 |
| M16_DeepSurv | A6_Pers_Density | 116 | 16 | 84 | 0.792 | 0.661 | 0.969 | 0.146 | 0.663 | 0.189 |
| M17_LogisticHazard | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.774 | 0.649 | 0.964 | 0.146 | 0.639 | 0.202 |
| M17_LogisticHazard | A6_Pers_Density | 116 | 16 | 84 | 0.744 | 0.568 | 0.959 | 0.152 | 0.643 | 0.200 |
| M23_SurvivalPFN | A5_ConvHistory_Pers | 116 | 16 | 84 | 0.806 | 0.665 | 0.966 | 0.146 | 0.664 | 0.191 |
| M23_SurvivalPFN | A6_Pers_Density | 116 | 16 | 84 | 0.788 | 0.648 | 0.962 | 0.144 | 0.649 | 0.192 |

SurvivalPFN A5 achieved AUROC 0.806 (95% patient-bootstrap CI 0.665–0.966) on Zenodo; adding density gave 0.788. This pair does not demonstrate an improvement from density. The earlier A6 implementation encoded undefined density with a zero-filled feature; the new paired analyses restrict both arms to density-defined episodes. Zenodo outcomes had already been examined, so these are retrospective held-out results. SurvivalPFN was not refit for every alternative timeframe; the new sweeps use M03 and M17.
