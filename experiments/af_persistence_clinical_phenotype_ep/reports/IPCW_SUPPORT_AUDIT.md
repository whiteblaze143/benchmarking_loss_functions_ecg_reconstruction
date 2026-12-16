# Censoring support in the strict six-hour sample

The audit covers 734 episodes across four cohorts. It evaluates censoring support at 1, 6, and 24 hours with floors of 0, 0.01, 0.025, 0.05, and 0.10. Each row in the aggregate CSV includes the full follow-up termination count, the horizon-specific case and control counts, the count censored before the horizon, and the effective weighted episode count, calculated as the squared weight sum divided by the sum of squared weights.

At one hour, all four cohorts had cases and controls. At six hours, known controls fell to 6 in LTAFDB and 7 in Zenodo. At 24 hours, LTAFDB and SHDB had zero known controls, so cohort-specific AUROC and a four-cohort macro AUROC are undefined at that horizon. Zenodo had one known control at 24 hours. Effective weighted episode count alone does not diagnose sparse case or control support.

None of the four positive floors changed the weights at the three audited horizons.

The hand-calculated tests cover tied termination and censoring, administrative censoring at the horizon, case and control weights, both Brier denominators, and flooring. Both frozen censoring estimators reproduced the tied-time example. The test includes a missing prediction on an episode with zero evaluation weight. Missing predictions on eligible episodes and covariate-dependent censoring still need separate evaluation.
