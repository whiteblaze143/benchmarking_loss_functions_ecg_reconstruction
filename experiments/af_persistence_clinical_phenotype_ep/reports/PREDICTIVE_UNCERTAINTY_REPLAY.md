# Multiscale AUROC uncertainty replay

The replay covers all 70 paired contrasts in the frozen multiscale benchmark. Every point estimate matched the corresponding frozen value within 1e-12. The two leave-one-cohort-out regimes use the mean of cohort-specific AUROCs for both the point estimate and the interval. The five internal patient-grouped cross-validation regimes use pooled episode AUROC throughout. All intervals condition on the original held-out predictions.

In each draw, both models use the same patient sample and censoring weights. For the equal-cohort metric, sampling and censoring-weight estimation take place within cohorts. A draw is invalid if any required cohort lacks an estimable AUROC. The matched 24-hour contrasts each had 2,170 valid draws. All other contrasts had 2,200.

In the four-cohort analysis of 734 episodes from 217 patients, the density additions to the conventional persistence baseline changed 60-minute AUROC by −0.021 to +0.006 across the six model and feature comparisons. All six corrected 95% intervals included zero. The held-out predictions used the frozen feature definitions, including the original availability encoding.

Fold-macro, pair-weighted fold, and patient-balanced evaluations and model-refitting uncertainty remain separate work. The replay preserves the original point-estimate definitions and allows the old intervals to be audited alongside the replacements.
