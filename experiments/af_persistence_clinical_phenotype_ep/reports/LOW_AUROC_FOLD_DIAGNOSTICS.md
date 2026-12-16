# Low AUROC in the 48-hour matched internal validation

The frozen 95%-coverage sample contains 135 episodes from 21 patients. The replay reproduced all six selected frozen AUROCs to 1e-12 using the original patient-grouped folds. Predictions were checked against one minus the model's survival probability at 60 minutes. Each fold kept training and test patients separate.

| Model and predictors | Pooled episode AUROC | Patient-balanced AUROC | Mean within-fold AUROC | Pair-weighted within-fold AUROC |
| --- | ---: | ---: | ---: | ---: |
| M03 population-only | 0.474 | 0.581 | 0.500 | 0.500 |
| M03 six-hour burden and density | 0.274 | 0.301 | 0.305 | 0.309 |
| M03 48-hour burden and density | 0.597 | 0.516 | 0.619 | 0.602 |
| M17 six-hour burden and density | 0.339 | 0.409 | 0.345 | 0.370 |
| M17 conventional history and persistence | 0.451 | 0.438 | 0.393 | 0.389 |

The six-hour model's low discrimination is present within folds as well as in pooled predictions. It is not explained solely by mixing predictions from different fitted folds. The M03 population-only model has constant predictions within each fold, giving a within-fold AUROC of 0.5. Its pooled AUROC differs because the fitted population probability varies across folds.

The first test fold contains one patient and 38 episodes, including 29 observed 60-minute terminations. The other folds contain three to six test patients. The fold table records counts, probability ranges, Brier scores, calibration diagnostics and warning categories. The M03 fits emitted a scikit-learn deprecation warning about the penalty argument. No convergence-warning category was observed in this replay.

These are internal patient-grouped results. Cohort-macro values in the CSV average cohort-specific scores from the same internal predictions; they are not held-out-cohort validation. The checks establish prediction orientation and fold indexing, but do not identify the cause of poor discrimination. Training-fold imbalance, model regularization, history reconstruction, and patient influence warrant further investigation. Predictions were not reversed.
