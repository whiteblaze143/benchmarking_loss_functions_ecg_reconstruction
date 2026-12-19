# Patient-clustered within–between density contrast

The frozen fit used a patient-clustered variance for the individual coefficient summaries but a model-based covariance matrix for their difference. The replay retains the cohort-stratified Efron Cox fit and computes the full sandwich from patient-level derivatives of the Efron score. A synthetic test independently differentiates a weighted partial likelihood with tied events and verifies the resulting contrast variance.

The replay reproduced all 16 frozen hazard ratios in the 24- and 48-hour matched analyses at the original penalty. It also reports fits at a higher penalty, patient support, and condition numbers. The coefficients are on the log hazard scale per 0.1 increase in density. The difference subtracts the between-patient coefficient from the within-patient coefficient.

| Density window in 48-hour matched sample with 95% coverage | Difference | Frozen model-based SE | Clustered SE | Patient-refit 95% interval |
| --- | ---: | ---: | ---: | --- |
| 6 hours | 0.382 | 0.107 | 0.156 | [−0.211, 0.708] |
| 48 hours | 0.056 | 0.081 | 0.087 | [−0.127, 0.307] |

Both intervals used 399 finite patient-level refits across 135 episodes from 21 patients. The 6-hour contrast ranged from 0.101 to 0.512 when one patient was removed. The 48-hour contrast ranged from −0.016 to 0.121. Both refit intervals include zero.

The strict 48-hour sample has 15 episodes from nine patients. Its estimates and the normal-reference p-values in the CSV are diagnostics. The replay retains the original single burden adjustment, and the refits use the original fitting routine. A separate implementation in R, full convergence diagnostics, and the within–between decomposition of burden remain pending.
