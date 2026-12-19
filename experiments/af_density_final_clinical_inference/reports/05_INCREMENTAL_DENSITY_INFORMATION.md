# Incremental density information

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

All ten models and sixteen history subsets use the same 452 density-defined episodes from 106 Holter patients. The continuous density coefficient is per 0.10. Burden is measured on the same window. N is log(1 + preceding AF run count); L the logarithm of one plus the measured immediately preceding AF duration in seconds; R log(1 + time between previous AF end and the index onset within the window); S the fraction of preceding AF time in its longest run. T uses resolved earlier episode counts, centered resolved termination rate and history availability. All covariates are available at the prediction landmark.

| model | variables | hr | lo | hi | boot_lo | boot_hi | valid | coefficient_change_from_burden | AIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | d10 | 0.9539 | 0.9147 | 0.9948 | 0.9172 | 0.9997 | 2000 | 0.00805 | 3610 |
| B | d10 + b10 | 0.9463 | 0.899 | 0.996 | 0.9015 | 1.003 | 2000 | 0 | 3612 |
| C | d10 + b10 + w6h_log_runs | 1.027 | 0.972 | 1.086 | 0.9781 | 1.098 | 2000 | 0.08218 | 3578 |
| D | d10 + b10 + log_exact_last_dur | 0.9607 | 0.9128 | 1.011 | 0.9155 | 1.019 | 2000 | 0.01518 | 3601 |
| E | d10 + b10 + w6h_log_recency | 0.9441 | 0.8964 | 0.9944 | 0.899 | 1.001 | 2000 | -0.002249 | 3612 |
| F | d10 + b10 + w6h_longest_share_fill | 1.034 | 0.9553 | 1.119 | 0.9593 | 1.126 | 2000 | 0.08881 | 3592 |
| G | d10 + b10 + log_exact_last_dur + w6h_log_recency | 0.959 | 0.9109 | 1.01 | 0.9132 | 1.018 | 2000 | 0.01338 | 3602 |
| H | d10 + b10 + w6h_log_runs + log_exact_last_dur + w6h_log_recency | 1.024 | 0.9688 | 1.082 | 0.9759 | 1.096 | 2000 | 0.07888 | 3579 |
| I | d10 + b10 + w6h_log_runs + log_exact_last_dur + w6h_log_recency + w6h_longest_share_fill | 1.039 | 0.9645 | 1.119 | 0.9722 | 1.131 | 2000 | 0.09353 | 3580 |
| J | d10 + b10 + w6h_log_runs + log_exact_last_dur + w6h_log_recency + w6h_longest_share_fill + prior_count_log + prior_resolved_rate + prior_history_known | 1.055 | 0.9808 | 1.135 | 0.9857 | 1.147 | 2000 | 0.1091 | 3569 |

Across all addition orders, run count and longest-run share produce the largest average shifts in density coefficient. They encode aspects of the rhythm structure from which density is computed. Adjustment tests whether density provides incremental information given those conventional features. The shift does not establish a causal mechanism.

| feature | coefficient_change | lo | hi | valid |
| --- | --- | --- | --- | --- |
| N | 0.04166 | 0.02257 | 0.07023 | 2000 |
| L | 0.004816 | -0.001308 | 0.01607 | 2000 |
| R | -0.002122 | -0.01226 | 0.00617 | 2000 |
| S | 0.04917 | 0.01276 | 0.0907 | 2000 |

[All 16 subsets and extra models](../results/all_history_subsets.csv), [correlations and VIF](../results/history_collinearity.csv), [progressive figure](../figures/FIG4_PROGRESSIVE_ADJUSTMENT.pdf).
