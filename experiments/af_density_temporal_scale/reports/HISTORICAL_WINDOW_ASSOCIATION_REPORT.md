# Historical-window associations

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

Each model uses only past rhythm history and caps follow-up at 60 minutes. A hazard ratio (HR) below 1 means a lower instantaneous termination rate, per 0.10 higher density. Natural and matched population estimates are listed in `natural_matched_associations.csv`; cohort-specific burden-only, density-only, combined, prior-duration/recovery-adjusted, and conventional-history-adjusted models are in `timeframe_associations_cox.csv`. The five nested B0–B4 specifications, fitted on the same density-defined sample for a given window, are in `matched_nested_cox.csv`.

Joint models on the same episodes include both window burdens and both density values. The table reports the direct difference between the two density log-HRs, with 300 patient-resampled model refits:

| W_min | n_episodes | n_patients | n_events | corr_density | hr_6h | hr_alt | log_hr_difference_alt_minus_6h | difference_ci_lo | difference_ci_hi | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | 503 | 100 | 374 | 0.371 | 0.964 | 0.869 | -0.105 | -0.192 | -0.024 | fit |
| 120 | 525 | 105 | 386 | 0.553 | 0.981 | 0.885 | -0.103 | -0.221 | -0.014 | fit |
| 180 | 531 | 107 | 388 | 0.663 | 0.995 | 0.881 | -0.122 | -0.266 | -0.007 | fit |
| 720 | 372 | 91 | 260 | 0.725 | 1.012 | 0.971 | -0.041 | -0.167 | 0.135 | fit |
| 1440 | 68 | 19 | 39 | 0.191 | 1.076 | 1.103 | 0.025 | -0.231 | 0.404 | fit |
| 2880 | 15 | 9 | 7 | -0.106 | — | — | — | — | — | unsupported |

The 1–3-hour coefficients were lower than the 6-hour coefficients in these joint, burden-adjusted models. This association does not establish a causal mechanism or improved prediction. The contrasts were selected as part of a large exploratory family, and the reported intervals do not correct for multiplicity. Long-window samples are selective and much smaller.

As a separate sensitivity, confirmed non-AF interruptions up to the listed duration were merged into the adjacent AF runs. Unknown gaps were never merged by this rule. Counts and estimates at the 6-hour reference window were:

| gap_sec | n_episodes | n_patients | n_events | hr_density10 | lo_density10 | hi_density10 | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 553 | 117 | 396 | 0.943 | 0.883 | 1.007 | fit |
| 5 | 501 | 114 | 352 | 0.960 | 0.889 | 1.037 | fit |
| 10 | 425 | 108 | 293 | 0.931 | 0.863 | 1.004 | fit |
| 30 | 324 | 101 | 211 | 0.905 | 0.833 | 0.985 | fit |
| 60 | 287 | 93 | 191 | 0.888 | 0.816 | 0.967 | fit |
| 120 | 275 | 92 | 182 | 0.895 | 0.821 | 0.976 | fit |

Gap merging changes episode boundaries and eligibility. These rows therefore describe changing analysis populations; differences between them cannot be attributed solely to a change in the fitted coefficient. Selected 1-, 3-, 6- and 48-hour results and cohort exclusions are in `nonaf_gap_merging.csv`.
