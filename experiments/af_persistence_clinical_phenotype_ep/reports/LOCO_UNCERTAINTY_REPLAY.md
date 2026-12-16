# Matched 24-hour leave-one-cohort-out uncertainty

The frozen analysis used equal-cohort AUROC for the point estimates and pooled episode AUROC for the confidence intervals. The replay uses equal-cohort AUROC throughout. It samples patients within each cohort, keeps their episodes together, and recomputes censoring weights in each sampled cohort. If either cohort lacks a defined AUROC, the whole draw is invalid.

All seven arm AUROCs and five paired contrasts per model matched the frozen values within 1e-12. The sample comprised 68 episodes from 19 patients across two cohorts. Each contrast had 2,170 valid draws out of 2,200. Intervals condition on the original held-out predictions.

| Model | 24h minus 6h AUROC | Frozen pooled 95% CI | Corrected equal-cohort 95% CI |
| --- | ---: | --- | --- |
| Regularized discrete logistic | −0.050 | [−0.160, 0.110] | [−0.439, 0.243] |
| Logistic hazard | −0.017 | [−0.145, 0.187] | [−0.352, 0.178] |

The direct comparison did not establish a benefit for the longer window in either model. The CSV reports all ten contrasts, including the density additions to the conventional persistence baseline. The four-cohort and other validation regimes were subsequently replayed in [multiscale AUROC uncertainty](PREDICTIVE_UNCERTAINTY_REPLAY.md). The model-refitting analysis for one comparison follows below.

## Patient resampling with model refitting

For the regularized discrete logistic model, the 24-hour versus 6-hour comparison was repeated with both models refit in every patient bootstrap draw. Patients were sampled independently within each cohort, complete episode clusters remained together, and each held-out cohort was scored using censoring weights recomputed in that cohort. The original point estimate reproduced the frozen value.

The 24-hour minus 6-hour equal-cohort AUROC difference was −0.050. The 95% refitting interval was −0.438 to +0.351, compared with −0.439 to +0.243 when the original predictions were held fixed. Of 2,200 draws, 2,170 were valid and 30 lacked both outcome classes in a held-out cohort. The interval remains wide in this sample of 68 episodes from 19 patients and two cohorts. Refitting uncertainty for the other model and comparisons remains pending.
