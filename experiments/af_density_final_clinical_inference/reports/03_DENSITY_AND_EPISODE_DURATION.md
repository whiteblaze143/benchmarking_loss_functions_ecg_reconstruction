# Density and episode duration

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

The cohort-specific heatmaps report counts in density and logarithmic remaining-duration bins, with observed termination and censoring in separate panels. The Kaplan–Meier estimates retain censored episodes up to their last observed AF time. Density groups are empirical tertiles and quartiles, fixed clinical categories, equal-to-one versus lower, and higher/lower density within burden bins. The full [risk table](../results/km_density_groups.csv) reports episode and patient denominators, observed events, at-risk counts, median and uncertainty.

Restricted mean remaining AF duration is the area under the survival curve up to the indicated horizon. The full-follow-up M3 model predicts 4.27 additional minutes of AF within the first hour for density 0.90 versus 0.50 (95% refit interval −0.31 to 7.80). This is a descriptive model contrast; its interval covers zero.

| population | model | horizon_min | contrast | estimate_min | lo | hi | valid | episodes | patients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holter | M3 | 60 | difference_0.90_minus_0.50 | 4.268 | -0.3095 | 7.803 | 1000 | 452 | 106 |
| holter | M3 | 120 | difference_0.90_minus_0.50 | 8.521 | -0.6185 | 15.77 | 1000 | 452 | 106 |
| holter | M3 | 240 | difference_0.90_minus_0.50 | 14.72 | -1.036 | 27.97 | 1000 | 452 | 106 |
| holter | M5 | 60 | difference_0.90_minus_0.50 | -2.705 | -7.921 | 1.982 | 1000 | 452 | 106 |
| holter | M5 | 120 | difference_0.90_minus_0.50 | -5.301 | -15.43 | 3.946 | 1000 | 452 | 106 |
| holter | M5 | 240 | difference_0.90_minus_0.50 | -9.16 | -26.95 | 6.554 | 1000 | 452 | 106 |
| holter | KM | 60 | high_vs_low | 10.48 | 4.93 | 15.64 | 1000 | 452 | 106 |
| holter | KM | 120 | high_vs_low | 19.55 | 9.5 | 29.2 | 1000 | 452 | 106 |
| holter | KM | 240 | high_vs_low | 30 | 13.98 | 44.92 | 1000 | 452 | 106 |
| zenodo | M3 | 60 | difference_0.90_minus_0.50 | 9.112 | -2.082 | 23.62 | 1000 | 101 | 11 |
| zenodo | M3 | 120 | difference_0.90_minus_0.50 | 14.75 | -3.729 | 36.82 | 1000 | 101 | 11 |
| zenodo | M3 | 240 | difference_0.90_minus_0.50 | 20.87 | -5.303 | 57.38 | 1000 | 101 | 11 |
| zenodo | M5 | 60 | difference_0.90_minus_0.50 | 2.652 | -9.757 | 20.25 | 1000 | 101 | 11 |
| zenodo | M5 | 120 | difference_0.90_minus_0.50 | 4.517 | -19.02 | 31 | 1000 | 101 | 11 |
| zenodo | M5 | 240 | difference_0.90_minus_0.50 | 6.771 | -31.62 | 48.85 | 1000 | 101 | 11 |
| zenodo | KM | 60 | high_vs_low | 11.08 | -0.7024 | 22.21 | 989 | 101 | 11 |
| zenodo | KM | 120 | high_vs_low | 15.83 | -3.084 | 38.68 | 989 | 101 | 11 |
| zenodo | KM | 240 | high_vs_low | 23.83 | -0.2221 | 64.78 | 989 | 101 | 11 |

[Holter duration heatmap](../figures/FIG3_DENSITY_AND_TERMINATION_TIME.pdf), [Vilnius duration heatmap](../figures/FIG_S5_VILNIUS_DURATION.pdf), [Kaplan–Meier curve](../figures/FIG_S2_KM_DENSITY.pdf) and [paired RMST comparisons within burden strata](../results/rmst_burden_matched_groups.csv).
