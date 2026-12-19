# Patient heterogeneity, influence and measurement validity

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

The burden-adjusted inverse association is evident between patients, whereas episode-to-episode deviations have the opposite direction. Excluding LTAFDB gives the within-patient HR of 0.999. Patient-stratified estimates are imprecise. Retrospective means summarize available episodes across the recording and are used solely for descriptive inference. A past-only reference is reported separately.

| population | analysis | feature | episodes | patients | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| holter | overall | d10 | 452 | 106 | 0.9463 | 0.899 | 0.996 |
| holter | within_between | dmean | 452 | 106 | 0.8436 | 0.772 | 0.9219 |
| holter | within_between | dw | 452 | 106 | 1.076 | 1.015 | 1.14 |
| holter | within_between_history | dmean | 452 | 106 | 0.9087 | 0.8063 | 1.024 |
| holter | within_between_history | dw | 452 | 106 | 1.148 | 1.054 | 1.25 |
| holter | patient_stratified | d10 | 401 | 57 | 1.082 | 0.9974 | 1.174 |
| holter | past_only | past_dev | 343 | 58 | 1.075 | 0.9945 | 1.163 |
| holter | exclude_IRIDIA | dmean | 372 | 69 | 0.8469 | 0.773 | 0.9279 |
| holter | exclude_IRIDIA | dw | 372 | 69 | 1.079 | 1.015 | 1.146 |
| holter | exclude_LTAFDB | dmean | 198 | 70 | 0.8921 | 0.7829 | 1.016 |
| holter | exclude_LTAFDB | dw | 198 | 70 | 0.9986 | 0.9485 | 1.051 |
| holter | exclude_SHDB | dmean | 334 | 73 | 0.8006 | 0.7134 | 0.8985 |
| holter | exclude_SHDB | dw | 334 | 73 | 1.117 | 1.043 | 1.196 |
| zenodo | overall | d10 | 101 | 11 | 0.8821 | 0.7335 | 1.061 |
| zenodo | within_between | dmean | 101 | 11 | 0.6247 | 0.5088 | 0.7668 |
| zenodo | within_between | dw | 101 | 11 | 1.083 | 1.011 | 1.161 |
| zenodo | within_between_history | dmean | 101 | 11 | 0.7417 | 0.4535 | 1.213 |
| zenodo | within_between_history | dw | 101 | 11 | 1.096 | 1.019 | 1.179 |
| zenodo | patient_stratified | d10 | 96 | 7 | 1.111 | 1.053 | 1.173 |
| zenodo | past_only | past_dev | 90 | 8 | 1.001 | 0.9156 | 1.095 |

| population | episodes | patients | events | controls | censored | observed_terminations | repeated_patients | varying_patients | median_within_range | max_within_range | between_range | mean_density_vs_episode_count | max_share | top3_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holter | 452 | 106 | 314 | 129 | 9 | 428 | 59 | 57 | 0.0308 | 8.245 | 6.082 | -0.6333 | 0.09292 | 0.1947 |
| zenodo | 101 | 11 | 82 | 16 | 3 | 98 | 8 | 7 | 0.1063 | 7.033 | 3.999 | -0.4062 | 0.4455 | 0.7327 |

Vilnius contributes only seven patients with within-person density variation. Its three highest contributors account for 73.3% of defined episodes. Dropping the single largest contributor gives HR 0.735 (0.649–0.832), and dropping the top two gives 0.801 (0.625–1.026). Holter dropping the top five gives 0.937 (0.882–0.996); its equal-patient-weighted estimate is 0.916 (0.851–0.987). The strict support rule marks very small remaining samples unsupported; an explicitly sparse descriptive top-three result is exported where ten observed terminations and five patients remain. Leave-one-patient-out estimates are exported as aggregate quantiles; exclusion, equal weighting, first/random episode, caps and non-overlap checks are in the influence table. Random-one-episode intervals summarize variability over 1,000 episode selections.

The mathematical ceiling matters. Restricting to multiple preceding AF runs removes the apparent overall association in Holter.

| population | subset | episodes | patients | status | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| holter | all | 452 | 106 | fit | 0.9463 | 0.899 | 0.996 |
| holter | at_least_two | 387 | 80 | fit | 0.9751 | 0.9195 | 1.034 |
| holter | at_least_three | 349 | 65 | fit | 0.9883 | 0.9271 | 1.053 |
| holter | at_least_five | 293 | 44 | fit | 1.001 | 0.9283 | 1.08 |
| holter | below_one | 387 | 80 | fit | 0.9751 | 0.9195 | 1.034 |
| holter | below_0.99 | 327 | 64 | fit | 0.9804 | 0.9204 | 1.044 |
| zenodo | all | 101 | 11 | fit | 0.8821 | 0.7335 | 1.061 |
| zenodo | at_least_two | 87 | 7 | unsupported | — | — | — |
| zenodo | at_least_three | 81 | 6 | unsupported | — | — | — |
| zenodo | at_least_five | 66 | 6 | unsupported | — | — | — |
| zenodo | below_one | 87 | 7 | unsupported | — | — | — |
| zenodo | below_0.99 | 66 | 6 | unsupported | — | — | — |
| holter | prior_boundary_observed | 445 | 103 | fit | 0.9547 | 0.904 | 1.008 |
| zenodo | prior_boundary_observed | 101 | 11 | fit | 0.8821 | 0.7335 | 1.061 |

Segmentation sensitivity varies minimum historical AF duration (0–360 sec) and known non-AF interruption merging (0–300 sec). The historical-only strategy preserves outcome windows and original index episodes; full reconstruction changes eligibility and the index event definition. Unknown intervals are kept distinct. Complete previous-run boundary flags derive from the earlier validated Spitaler-aligned manifest.

[Per-cohort duration, repetition and density ceiling support](../results/patient_cohort_support.csv), [matched six-/24-hour ceiling sensitivity](../results/vilnius_matched_ceiling_sensitivity.csv), [Influence summary](../results/patient_influence_summary.csv), [segmentation results](../results/segmentation_sensitivity.csv), [heterogeneity figure](../figures/FIG6_PATIENT_HETEROGENEITY.pdf).
