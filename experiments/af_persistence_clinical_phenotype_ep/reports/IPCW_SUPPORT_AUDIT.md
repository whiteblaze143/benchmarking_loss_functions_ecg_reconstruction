# Censoring support in the strict six-hour sample

The audit covers 734 episodes across four cohorts. It evaluates censoring support at 1, 6, and 24 hours with floors of 0, 0.01, 0.025, 0.05, and 0.10. Each row in the aggregate CSV includes the full follow-up termination count, the horizon-specific case and control counts, the count censored before the horizon, and the effective weighted episode count, calculated as the squared weight sum divided by the sum of squared weights.

At one hour, all four cohorts had cases and controls. At six hours, known controls fell to 6 in LTAFDB and 7 in Zenodo. At 24 hours, LTAFDB and SHDB had zero known controls, so cohort-specific AUROC and a four-cohort macro AUROC are undefined at that horizon. Zenodo had one known control at 24 hours. Effective weighted episode count alone does not diagnose sparse case or control support.

None of the four positive floors changed the weights at the three audited horizons.

The hand-calculated tests cover tied termination and censoring, administrative censoring at the horizon, case and control weights, both Brier denominators, and flooring. Both frozen censoring estimators reproduced the tied-time example. The test includes a missing prediction on an episode with zero evaluation weight. Missing predictions on eligible episodes and covariate-dependent censoring still need separate evaluation.

## Additional requested horizons

The support table now covers 5, 15, and 30 minutes and 1, 2, 4, 6, 12, and 24 hours after the six-minute landmark. It includes the number of distinct patients with at least one known case or control; these patient groups can overlap. Previously reported values at 1, 6, and 24 hours reproduced the original table.

At five minutes, Zenodo has 24 observed terminations from six patients and 90 known control episodes from 16 patients. At 12 hours, LTAFDB has no known controls, making its cohort-specific AUROC undefined; Zenodo has three known controls from three patients. At 24 hours, SHDB also has no known controls, and Zenodo has one. These counts indicate whether horizon-specific metrics can be estimated, not that a metric is stable or clinically transportable. This support audit does not train models at the additional horizons or fit horizon-specific prediction models. A separate source reconstruction of prior-outcome support is documented in `PRIOR_OUTCOME_HORIZON_SUPPORT.md`.
