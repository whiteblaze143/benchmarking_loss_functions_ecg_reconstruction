# Absolute termination probabilities

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

At equal preceding burden, model-standardized termination by minute 66 was 74.0% at density 0.50 and 66.4% at 0.90. The paired difference was −7.61 percentage points (5,000 patient refits, 95% interval −14.35 to +0.43). The same contrast after conventional history adjustment was +4.68 points (−3.91 to +13.25). Neither paired interval excludes zero. The model averages over the observed cohort and covariate distribution, retaining the baseline hazard fitted within each cohort. Each patient resample includes all eligible episodes and duplicate draws receive distinct cluster labels. All 5,000 principal replicates completed in both populations. The accelerated Efron/Breslow implementation was checked numerically against the original lifelines model for coefficients, likelihood, standardized survival and capped models.

| model | density | estimate | lo | hi | valid |
| --- | --- | --- | --- | --- | --- |
| M3 | 0.5 | 0.7404 | 0.6565 | 0.7858 | 5000 |
| M3 | 0.9 | 0.6643 | 0.5751 | 0.7313 | 5000 |
| M5 | 0.5 | 0.6763 | 0.5889 | 0.7286 | 5000 |
| M5 | 0.9 | 0.7232 | 0.645 | 0.7737 | 5000 |

### Difference in percentage points, 0.90 minus 0.50

| population | model | horizon_sec | estimate | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| holter | M3 | 900 | -7.338 | -13.59 | 0.4078 | 5000 |
| holter | M3 | 1800 | -7.748 | -14.43 | 0.4377 | 5000 |
| holter | M3 | 3240 | -7.663 | -14.41 | 0.4272 | 5000 |
| holter | M3 | 3600 | -7.606 | -14.35 | 0.4259 | 5000 |
| holter | M3 | 7200 | -6.469 | -12.77 | 0.3697 | 5000 |
| holter | M3 | 14400 | -4.286 | -8.703 | 0.2385 | 5000 |
| holter | M5 | 900 | 4.727 | -3.779 | 13.61 | 5000 |
| holter | M5 | 1800 | 4.871 | -4.017 | 13.92 | 5000 |
| holter | M5 | 3240 | 4.735 | -3.961 | 13.37 | 5000 |
| holter | M5 | 3600 | 4.684 | -3.905 | 13.25 | 5000 |
| holter | M5 | 7200 | 3.915 | -3.28 | 11.25 | 5000 |
| holter | M5 | 14400 | 2.757 | -2.216 | 8.848 | 5000 |
| zenodo | M3 | 900 | -18.16 | -53.66 | 4.077 | 5000 |
| zenodo | M3 | 1800 | -17.66 | -48.61 | 4.617 | 5000 |
| zenodo | M3 | 3240 | -13.03 | -31.82 | 4.19 | 5000 |
| zenodo | M3 | 3600 | -12.59 | -31.82 | 4.068 | 5000 |
| zenodo | M3 | 7200 | -7.724 | -24.09 | 2.656 | 5000 |
| zenodo | M3 | 14400 | -4.347 | -18.14 | 1.469 | 5000 |
| zenodo | M5 | 900 | -5.086 | -43.56 | 15.68 | 5000 |
| zenodo | M5 | 1800 | -5.077 | -40.71 | 18.07 | 5000 |
| zenodo | M5 | 3240 | -4.056 | -25.26 | 17.57 | 5000 |
| zenodo | M5 | 3600 | -3.947 | -25.26 | 17.44 | 5000 |
| zenodo | M5 | 7200 | -2.661 | -18.76 | 13.89 | 5000 |
| zenodo | M5 | 14400 | -1.647 | -15.54 | 10.55 | 5000 |

### Relative probability ratios, 0.90 versus 0.50

| population | model | horizon_sec | estimate | lo | hi | valid |
| --- | --- | --- | --- | --- | --- | --- |
| holter | M3 | 3240 | 0.8949 | 0.8024 | 1.006 | 5000 |
| holter | M3 | 3600 | 0.8973 | 0.8069 | 1.006 | 5000 |
| holter | M5 | 3240 | 1.071 | 0.944 | 1.223 | 5000 |
| holter | M5 | 3600 | 1.069 | 0.9462 | 1.219 | 5000 |
| zenodo | M3 | 3240 | 0.8597 | 0.6616 | 1.055 | 5000 |
| zenodo | M3 | 3600 | 0.8654 | 0.6616 | 1.052 | 5000 |
| zenodo | M5 | 3240 | 0.9523 | 0.7265 | 1.3 | 5000 |
| zenodo | M5 | 3600 | 0.9541 | 0.7265 | 1.288 | 5000 |

The original and administratively capped models are exported separately. All six horizons, competing density contrasts, paired relative probability ratios and the fixed versus resampled target population are in [the contrast table](../results/paired_probability_contrasts.csv). The [curve table](../results/standardized_probabilities.csv), [Holter follow-up counts](../results/holter_probability_followup_support.csv) and [Vilnius follow-up counts](../results/zenodo_probability_followup_support.csv) specify support at every cutoff. Paired differences were computed within each replicate. Histograms of the paired differences are exported by population, and the fit-failure tables contain no failed principal replicates.

### Covariate support

| population | strata | episodes | patients | supported_episodes | supported_patients | extrapolated_fraction | near_lower_patients | near_upper_patients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holter | burden | 452 | 106 | 452 | 106 | 0 | 12 | 31 |
| holter | burden_count | 452 | 106 | 344 | 68 | 0.2389 | 12 | 31 |
| holter | burden_count_share | 452 | 106 | 273 | 47 | 0.396 | 12 | 31 |
| holter | burden_count_share_and_exact_bound | 452 | 106 | 261 | 44 | 0.4226 | 12 | 31 |
| holter | exact_longest_share_bound | 452 | 106 | 306 | 61 | 0.323 | — | — |
| holter | full_history | 452 | 106 | 103 | 26 | 0.7721 | 12 | 31 |
| holter | one_run_mathematical | 452 | 106 | 387 | 80 | 0.1438 | — | — |
| zenodo | burden | 101 | 11 | 82 | 10 | 0.1881 | 2 | 4 |
| zenodo | burden_count | 101 | 11 | 64 | 6 | 0.3663 | 2 | 4 |
| zenodo | burden_count_share | 101 | 11 | 32 | 4 | 0.6832 | 2 | 4 |
| zenodo | burden_count_share_and_exact_bound | 101 | 11 | 32 | 4 | 0.6832 | 2 | 4 |
| zenodo | exact_longest_share_bound | 101 | 11 | 68 | 6 | 0.3267 | — | — |
| zenodo | full_history | 101 | 11 | 4 | 4 | 0.9604 | 2 | 4 |
| zenodo | one_run_mathematical | 101 | 11 | 87 | 7 | 0.1386 | — | — |

For Holter 273 of 452 episodes (47 patients) have empirical range support for both density values within the chosen burden, run-count and longest-share strata. Adding the exact lower bound leaves 261 episodes from 44 patients, with a burden-adjusted difference of −7.65 points (−14.57 to +0.43). At density 0.50, 146 episodes (32.3%) violate the longest-share lower bound when that feature is held fixed. Full-history strata retain only 103 episodes from 26 patients. The paired change in the full model contrast from adding conventional history is +12.29 points (6.49 to 18.14), a statistical shift across models. The shortest interval that contains x seconds of AF has length x for all x up to the longest AF run. The integral over that range implies the exact lower bound density ≥ longest-run share squared. A single run gives density 1. The tighter within-support sensitivity intersects the empirical burden/count/share range with this bound. The full-history stratification additionally includes previous-duration and recency quartiles. Coarse observed strata and the mathematical lower bound are necessary support checks; joint support may be narrower. The figure shows model-derived curves, with the observed density frequency underneath. Empirical quartile and decile comparisons and averaged marginal increments are also provided.

[Probability figure](../figures/FIG2_ADJUSTED_TERMINATION_PROBABILITY.pdf). See the [paired Holter model differences](../results/holter_paired_model_probability_differences.csv) and [paired Vilnius model differences](../results/zenodo_paired_model_probability_differences.csv).
