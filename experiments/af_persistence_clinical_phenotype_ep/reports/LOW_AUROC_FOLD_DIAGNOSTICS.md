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

## Leave-two-patients-out comparison

For each eligible pair of patients, both were held out and a model was fit on the other patients. Case–control episode pairs from different held-out patients were scored with that common model. Within-patient case–control pairs were excluded. Censoring weights came from the full evaluation sample. The pair-weighted result weights patient pairs by their eligible inverse-censoring-weighted case–control comparisons. The patient-pair macro result gives each eligible pair equal weight.

| Model | Six-hour burden and density | 48-hour burden and density |
| --- | ---: | ---: |
| M03, patient-pair macro | 0.343 | 0.559 |
| M03, comparison-weighted | 0.314 | 0.630 |
| M17, patient-pair macro | 0.420 | 0.524 |
| M17, comparison-weighted | 0.380 | 0.575 |

All four analyses used 155 eligible patient pairs, representing 2,407 cross-patient case–control episode comparisons from 21 patients. The six-hour model remained below 0.5 under both patient-pair aggregations. Pair estimates share patients and training samples, so the comparison count is not the number of independent observations. These estimates have no confidence interval and do not determine the cause of poor discrimination.

## Regularization and patient influence

The M03 model was refit using inverse-regularization strengths C of 0.01, 0.1, 1, 10 and 100. Smaller C means stronger regularization. Using the original 135 episodes and folds, the six-hour model's pooled AUROC ranged from 0.274 to 0.295. The original C = 10 fit reproduced the frozen score.

Removing the patient with the most episodes left 97 episodes from 20 patients and raised the six-hour pooled AUROC from 0.274 to 0.355. Removing the top two left 79 episodes and gave 0.395. Removing the top three left 64 episodes and gave 0.315. These fits retained the original patient-to-fold assignments for the remaining patients. The first exclusion emptied a test fold, so the resulting estimates use four folds.

These are descriptive sensitivity analyses on different populations. They indicate sensitivity to the most prolific patients without identifying a single cause of the low AUROC. The full table includes the 48-hour model, Brier scores, patient-balanced AUROC, fold scores and training event counts.
