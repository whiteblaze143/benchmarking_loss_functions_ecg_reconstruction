# Fixed-baseline prediction with density-free comparators

Study B now compares B00–B14 on the same episodes within each baseline window. The analysis uses chronological AF burden and density on the full elapsed window at 95% coverage. Conventional history includes AF run count and mean exact duration among baseline runs with confirmed onset and offset that passed six minutes. Termination history uses the cutoff-corrected resolved count, empirical rate, and smoothed rate. The beta-binomial prior uses development records only, with one total unit of weight per patient across informative records. A fixed Beta(1,1) prior is used when the development sample has no informative baseline history.

Every density addition is measured against its matched density-free arm. The table shows the most comprehensive baseline-only contrast, B14 minus B13. Higher AUROC and lower Brier favor the density addition.

| Baseline | Validation | Episodes / patients | AUROC change (95% CI) | Brier change (95% CI) |
| --- | --- | ---: | --- | --- |
| 24 h | Internal patient-grouped CV | 162 / 31 | +0.015 [−0.020, +0.071] | +0.001 [−0.007, +0.009] |
| 48 h | Internal patient-grouped CV | 126 / 26 | +0.045 [−0.024, +0.151] | −0.028 [−0.070, +0.007] |
| 48 h | Held-out cohort | 126 / 26 | −0.046 [−0.290, +0.244] | +0.081 [−0.030, +0.199] |
| 72 h | Internal patient-grouped CV | 90 / 20 | +0.129 [+0.013, +0.364] | −0.074 [−0.172, −0.030] |

At 48 hours the internal and held-out estimates pointed in opposite directions, with wide intervals. The 72-hour increment is an internal result on a different episode population. The 24- and 72-hour sets each include a cohort without both known horizon classes, so equal-cohort AUROC for the full set is undefined. Equal-cohort validation was estimable at 6, 12, 18, 36 and 48 hours.

The intervals condition on the original held-out predictions. This replay uses one prediction model and the baseline-only comparisons. Rolling arms B15–B25 and a shared target sample for baseline-length comparison were subsequently evaluated; see [matched baseline and rolling](MATCHED_BASELINE_ROLLING.md). Calibration is summarized in that replay; alternative priors and comprehensive refitting uncertainty remain pending.
