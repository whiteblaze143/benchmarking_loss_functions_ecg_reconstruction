# Training-selected historical window

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

The five candidates were 1, 2, 3, 6 and 12 hours. Each outer cohort was held out while a patient-grouped inner split selected W using training data only. The common eligible population contains 502 episodes from 172 patients; it is not restricted to density-defined windows because this selection compares the A5 history model.

| model | held_out_cohort | selected_W_min | n_episodes | n_patients | selected_auroc | fixed6h_auroc | delta_auroc | delta_ci_lo | delta_ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M03_RegDiscreteLogit | IRIDIA | 60 | 178 | 102 | 0.678 | 0.716 | -0.038 | — | — |
| M03_RegDiscreteLogit | LTAFDB | 360 | 165 | 27 | 0.710 | 0.710 | 0.000 | — | — |
| M03_RegDiscreteLogit | SHDB | 60 | 87 | 29 | 0.748 | 0.756 | -0.007 | — | — |
| M03_RegDiscreteLogit | ZENODO | 60 | 72 | 14 | 0.745 | 0.746 | -0.001 | — | — |
| M03_RegDiscreteLogit | equal_cohort_macro | — | 502 | 172 | 0.720 | 0.732 | -0.012 | -0.036 | 0.014 |
| M17_LogisticHazard | IRIDIA | 720 | 178 | 102 | 0.693 | 0.709 | -0.016 | — | — |
| M17_LogisticHazard | LTAFDB | 120 | 165 | 27 | 0.755 | 0.765 | -0.010 | — | — |
| M17_LogisticHazard | SHDB | 720 | 87 | 29 | 0.733 | 0.758 | -0.025 | — | — |
| M17_LogisticHazard | ZENODO | 60 | 72 | 14 | 0.759 | 0.728 | 0.031 | — | — |
| M17_LogisticHazard | equal_cohort_macro | — | 502 | 172 | 0.735 | 0.740 | -0.005 | -0.034 | 0.018 |

Macro intervals resample patients within each cohort and recompute the censoring weights while holding predictions fixed. The selected window did not improve equal-cohort macro AUROC over fixed six-hour history for either model; both intervals include zero. This does not identify a biologically optimal window.
