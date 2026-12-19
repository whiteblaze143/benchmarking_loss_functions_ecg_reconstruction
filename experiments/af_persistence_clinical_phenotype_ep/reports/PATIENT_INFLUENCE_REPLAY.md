# Patient influence on the multiday comparisons

The frozen influence analysis replaced six-hour burden with long-window burden inside A5. This replay compares the original six-hour A5 with four alternatives that add long-window density, replace six-hour burden, add long-window burden, or add both long-window burden and density. All five arms use the same episodes and patient-grouped folds within each exclusion. Fold assignments come from the full sample and remain fixed after exclusions. Models are refitted on the remaining training patients.

| Monitoring window | Episodes and patients | AUROC change from adding density | Patient-balanced AUROC change | AUROC change after dropping top three |
| --- | --- | ---: | ---: | ---: |
| Strict 24 hours | 68 episodes, 19 patients | −0.128 | −0.077 | +0.080 |
| 48 hours with at least 95% coverage | 162 episodes, 33 patients | +0.047 | +0.0004 | +0.005 |

These are internal patient-grouped cross-validation estimates. Patient balancing divides each episode's censoring weight by that patient's retained episode count. The 48-hour analysis uses the original influence sample and its eligibility rules.

All 52 single-patient association refits returned a finite density coefficient. In the 48-hour sample, removing the top three patients moved the burden-adjusted density log hazard ratio from −0.123 to −0.032 per 0.1 density. In the strict 24-hour sample, the same exclusion moved it from +0.020 to −0.094. The CSV includes the leave-one-patient-out coefficient distribution and all prespecified exclusions.

The frozen multiday influence CSV contains a participant-linked identifier field. The two replacement tables report only anonymous exclusion ranks and aggregate results. The local Zenodo license is labeled CC BY-NC-SA 4.0. The frozen CSV remains in the historical branch and the review of other tracked participant-linked outputs and cohort terms is pending.
