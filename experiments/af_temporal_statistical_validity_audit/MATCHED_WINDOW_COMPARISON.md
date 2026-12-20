# Matched history-window comparisons

The earlier exploratory analysis intersected episode IDs with defined density and complete coverage in the alternative window and six-hour window. It asserted identical remaining follow-up and termination status within each pair. The six-minute landmark and immediate annotated non-AF endpoint were held fixed. Each model adjusts for burden measured over its own window, so the contrast changes both density and burden definitions. The results are not a causal effect of changing monitoring time and do not isolate density from its window-specific burden adjustment.

`MATCHED_WINDOW_COMPARISON.csv` collects the previously saved strict-coverage Holter results. HRs are per 0.10 higher density. Model intervals are patient-clustered. The paired ratio is exp(beta_alternative − beta_6h), with 500 patient-within-cohort bootstrap draws. Each comparison has its own matched population; do not compare across rows as if all episodes were the same.

| Alternative history | Episodes / patients | Alternative HR | Six-hour HR on same episodes | Paired HR ratio (95% bootstrap interval) |
| --- | ---: | ---: | ---: | ---: |
| 30 minutes | 393 / 82 | 0.896 | 0.942 | 0.951 (0.897–1.005) |
| 1 hour | 406 / 89 | 0.882 | 0.941 | 0.937 (0.883–0.976) |
| 2 hours | 425 / 94 | 0.903 | 0.951 | 0.950 (0.906–0.994) |
| 4 hours | 441 / 103 | 0.928 | 0.947 | 0.980 (0.951–1.012) |
| 12 hours | 308 / 81 | 0.970 | 0.979 | 0.991 (0.950–1.040) |
| 24 hours | 36 / 13 | 0.984 | 0.898 | 1.096 (0.759–1.430) |

The one-hour comparison shows a stronger inverse association under that particular definition, but it does not establish an optimal window. The sustained-endpoint and individual-history-adjusted sensitivities are needed to interpret it. The 24-hour result has limited patient support. The different count of 89 24-hour eligible episodes in the new selection matrix includes episodes without density defined in both windows; this matched comparison requires density to be defined under both definitions.

The underlying implementation is `experiments/af_density_estimand_validity_audit/scripts/matched_windows.py`, with original outputs `matched_history_window_models.csv` and `matched_history_window_contrasts.csv`. It uses a fast Cox implementation for the paired bootstrap and a separate clustered Cox fit for model intervals. All listed contrasts had 500 valid draws. The confidence intervals are exploratory and not adjusted for comparisons across windows. The current pass collates and verifies the stored estimates and code path; it does not rerun every model or prove independent clinical endpoint validity. Matched analyses for 8, 48 and 72 hours, varying landmarks, and raw annotation or whole-trajectory endpoints remain incomplete.
