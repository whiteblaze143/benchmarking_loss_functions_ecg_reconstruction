# Patient heterogeneity

Post-hoc methodological extension of the locked HRS analysis. All confidence intervals are exploratory and are not adjusted for multiple comparisons.

The full Holter burden-adjusted decomposition of both density and burden gives a between-patient HR of 0.844 (0.772–0.922) and a within-patient HR of 1.076 (1.015–1.140). Removing LTAFDB gives within-patient HR 0.999 (0.949–1.051). LTAFDB contributes 254 of 452 episodes from 36 people, and 26 patients have measurable within-patient density variation. It has more repeated eligible episodes and lower density-ceiling prevalence than IRIDIA. The strongest within-patient result is therefore cohort dependent. After adding conventional history to the decomposition of both burden and density, the between-patient HR was 0.905 (0.818–1.002), and the within-patient HR was 1.151 (1.058–1.251).

| subset | episodes | patients | patients_repeated | patients_varying | median_episodes | max_episodes | top3_share | median_recording_hours | ceiling_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IRIDIA+LTAFDB+SHDB | 452 | 106 | 59 | 57 | 2.000 | 42 | 0.195 | 24.000 | 0.144 |
| IRIDIA+LTAFDB | 334 | 73 | 43 | 42 | 2.000 | 42 | 0.263 | 24.417 | 0.156 |
| IRIDIA+SHDB | 198 | 70 | 33 | 31 | 1.000 | 19 | 0.227 | 24.000 | 0.283 |
| LTAFDB+SHDB | 372 | 69 | 42 | 41 | 2.000 | 42 | 0.237 | 24.000 | 0.059 |
| IRIDIA | 80 | 37 | 17 | 16 | 1.000 | 6 | 0.225 | 47.999 | 0.537 |
| LTAFDB | 254 | 36 | 26 | 26 | 2.500 | 42 | 0.346 | 24.417 | 0.035 |
| SHDB | 118 | 33 | 16 | 15 | 1.000 | 19 | 0.381 | 24.000 | 0.110 |

The patient-stratified analysis here explicitly restricts strata to observed density variation (401 episodes, 57 patients). The locked patient-stratified analysis retained all 59 repeated-episode patients (405 episodes) and reported HR 1.082 (0.997–1.174). The results agree to three decimals. Retrospective patient means are descriptive; the past-only reference uses density means from earlier eligible episodes in the same recording.

| subset | model | feature | episodes | patients | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IRIDIA+LTAFDB+SHDB | overall | d10 | 452 | 106 | 0.946 | 0.899 | 0.996 |
| IRIDIA+LTAFDB+SHDB | history_adjusted | d10 | 452 | 106 | 1.039 | 0.964 | 1.119 |
| IRIDIA+LTAFDB+SHDB | within_between_both | d10_mean | 452 | 106 | 0.844 | 0.772 | 0.922 |
| IRIDIA+LTAFDB+SHDB | within_between_both | d10_within | 452 | 106 | 1.076 | 1.015 | 1.140 |
| IRIDIA+LTAFDB+SHDB | within_between_history | d10_mean | 452 | 106 | 0.920 | 0.830 | 1.019 |
| IRIDIA+LTAFDB+SHDB | within_between_history | d10_within | 452 | 106 | 1.146 | 1.054 | 1.245 |
| IRIDIA+LTAFDB+SHDB | within_between_both_history | d10_mean | 452 | 106 | 0.905 | 0.818 | 1.002 |
| IRIDIA+LTAFDB+SHDB | within_between_both_history | d10_within | 452 | 106 | 1.151 | 1.058 | 1.251 |
| IRIDIA+LTAFDB+SHDB | patient_stratified | d10 | 401 | 57 | 1.082 | 0.997 | 1.174 |
| IRIDIA+LTAFDB+SHDB | past_reference | d10_past | 343 | 58 | 0.860 | 0.796 | 0.931 |
| IRIDIA+LTAFDB+SHDB | past_reference | d10_dev | 343 | 58 | 1.075 | 0.995 | 1.163 |
| IRIDIA+LTAFDB+SHDB | past_reference_history | d10_past | 343 | 58 | 0.938 | 0.846 | 1.040 |
| IRIDIA+LTAFDB+SHDB | past_reference_history | d10_dev | 343 | 58 | 1.156 | 1.035 | 1.290 |
| IRIDIA+LTAFDB | overall | d10 | 334 | 73 | 0.948 | 0.892 | 1.006 |
| IRIDIA+LTAFDB | history_adjusted | d10 | 334 | 73 | 1.111 | 1.027 | 1.202 |
| IRIDIA+LTAFDB | within_between_both | d10_mean | 334 | 73 | 0.801 | 0.713 | 0.898 |
| IRIDIA+LTAFDB | within_between_both | d10_within | 334 | 73 | 1.117 | 1.043 | 1.196 |
| IRIDIA+LTAFDB | within_between_history | d10_mean | 334 | 73 | 0.956 | 0.824 | 1.108 |
| IRIDIA+LTAFDB | within_between_history | d10_within | 334 | 73 | 1.206 | 1.094 | 1.329 |
| IRIDIA+LTAFDB | within_between_both_history | d10_mean | 334 | 73 | 0.929 | 0.802 | 1.076 |
| IRIDIA+LTAFDB | within_between_both_history | d10_within | 334 | 73 | 1.220 | 1.107 | 1.344 |
| IRIDIA+LTAFDB | patient_stratified | d10 | 302 | 42 | 1.137 | 1.055 | 1.225 |
| IRIDIA+LTAFDB | past_reference | d10_past | 259 | 43 | 0.861 | 0.773 | 0.958 |
| IRIDIA+LTAFDB | past_reference | d10_dev | 259 | 43 | 1.129 | 1.051 | 1.213 |
| IRIDIA+LTAFDB | past_reference_history | d10_past | 259 | 43 | 0.988 | 0.874 | 1.117 |
| IRIDIA+LTAFDB | past_reference_history | d10_dev | 259 | 43 | 1.281 | 1.162 | 1.412 |
| IRIDIA+SHDB | overall | d10 | 198 | 70 | 0.939 | 0.860 | 1.025 |
| IRIDIA+SHDB | history_adjusted | d10 | 198 | 70 | 0.926 | 0.844 | 1.017 |
| IRIDIA+SHDB | within_between_both | d10_mean | 198 | 70 | 0.892 | 0.783 | 1.016 |
| IRIDIA+SHDB | within_between_both | d10_within | 198 | 70 | 0.999 | 0.949 | 1.051 |
| IRIDIA+SHDB | within_between_history | d10_mean | 198 | 70 | 0.863 | 0.772 | 0.965 |
| IRIDIA+SHDB | within_between_history | d10_within | 198 | 70 | 1.006 | 0.913 | 1.109 |
| IRIDIA+SHDB | within_between_both_history | d10_mean | 198 | 70 | 0.864 | 0.770 | 0.970 |
| IRIDIA+SHDB | within_between_both_history | d10_within | 198 | 70 | 1.006 | 0.913 | 1.108 |
| IRIDIA+SHDB | patient_stratified | d10 | 157 | 31 | 0.978 | 0.884 | 1.082 |
| IRIDIA+SHDB | past_reference | d10_past | 125 | 32 | 0.879 | 0.806 | 0.958 |
| IRIDIA+SHDB | past_reference | d10_dev | 125 | 32 | 0.951 | 0.857 | 1.054 |
| IRIDIA+SHDB | past_reference_history | d10_past | 125 | 32 | 0.873 | 0.761 | 1.001 |
| IRIDIA+SHDB | past_reference_history | d10_dev | 125 | 32 | 0.949 | 0.829 | 1.087 |
| LTAFDB+SHDB | overall | d10 | 372 | 69 | 0.947 | 0.897 | 1.000 |
| LTAFDB+SHDB | history_adjusted | d10 | 372 | 69 | 1.054 | 0.975 | 1.141 |
| LTAFDB+SHDB | within_between_both | d10_mean | 372 | 69 | 0.847 | 0.773 | 0.928 |
| LTAFDB+SHDB | within_between_both | d10_within | 372 | 69 | 1.079 | 1.015 | 1.146 |
| LTAFDB+SHDB | within_between_history | d10_mean | 372 | 69 | 0.940 | 0.844 | 1.046 |
| LTAFDB+SHDB | within_between_history | d10_within | 372 | 69 | 1.151 | 1.055 | 1.256 |
| LTAFDB+SHDB | within_between_both_history | d10_mean | 372 | 69 | 0.924 | 0.831 | 1.027 |
| LTAFDB+SHDB | within_between_both_history | d10_within | 372 | 69 | 1.158 | 1.061 | 1.264 |
| LTAFDB+SHDB | patient_stratified | d10 | 343 | 41 | 1.086 | 0.998 | 1.181 |
| LTAFDB+SHDB | past_reference | d10_past | 302 | 41 | 0.864 | 0.797 | 0.936 |
| LTAFDB+SHDB | past_reference | d10_dev | 302 | 41 | 1.081 | 0.996 | 1.174 |
| LTAFDB+SHDB | past_reference_history | d10_past | 302 | 41 | 0.955 | 0.858 | 1.063 |
| LTAFDB+SHDB | past_reference_history | d10_dev | 302 | 41 | 1.174 | 1.045 | 1.320 |
| IRIDIA | overall | d10 | 80 | 37 | 0.962 | 0.836 | 1.106 |
| IRIDIA | history_adjusted | d10 | 80 | 37 | 0.998 | 0.804 | 1.238 |
| IRIDIA | within_between_both | d10_mean | 80 | 37 | 0.757 | 0.530 | 1.083 |
| IRIDIA | within_between_both | d10_within | 80 | 37 | 1.034 | 0.872 | 1.227 |
| IRIDIA | within_between_history | d10_mean | 80 | 37 | 0.697 | 0.492 | 0.988 |
| IRIDIA | within_between_history | d10_within | 80 | 37 | 1.102 | 0.865 | 1.403 |
| IRIDIA | within_between_both_history | d10_mean | 80 | 37 | 0.666 | 0.455 | 0.976 |
| IRIDIA | within_between_both_history | d10_within | 80 | 37 | 1.102 | 0.862 | 1.409 |
| IRIDIA | patient_stratified | d10 | 58 | 16 | 1.016 | 0.742 | 1.391 |
| IRIDIA | past_reference | d10_past | 41 | 17 | 0.619 | 0.328 | 1.168 |
| IRIDIA | past_reference | d10_dev | 41 | 17 | 0.992 | 0.814 | 1.209 |
| IRIDIA | past_reference_history | d10_past | 41 | 17 | 0.562 | 0.250 | 1.262 |
| IRIDIA | past_reference_history | d10_dev | 41 | 17 | 1.039 | 0.827 | 1.305 |
| LTAFDB | overall | d10 | 254 | 36 | 0.950 | 0.889 | 1.015 |
| LTAFDB | history_adjusted | d10 | 254 | 36 | 1.163 | 1.073 | 1.261 |
| LTAFDB | within_between_both | d10_mean | 254 | 36 | 0.802 | 0.709 | 0.907 |
| LTAFDB | within_between_both | d10_within | 254 | 36 | 1.127 | 1.049 | 1.209 |
| LTAFDB | within_between_history | d10_mean | 254 | 36 | 1.018 | 0.867 | 1.195 |
| LTAFDB | within_between_history | d10_within | 254 | 36 | 1.228 | 1.107 | 1.362 |
| LTAFDB | within_between_both_history | d10_mean | 254 | 36 | 0.993 | 0.860 | 1.146 |
| LTAFDB | within_between_both_history | d10_within | 254 | 36 | 1.261 | 1.141 | 1.393 |
| LTAFDB | patient_stratified | d10 | 244 | 26 | 1.150 | 1.067 | 1.239 |
| LTAFDB | past_reference | d10_past | 218 | 26 | 0.868 | 0.773 | 0.975 |
| LTAFDB | past_reference | d10_dev | 218 | 26 | 1.144 | 1.066 | 1.228 |
| LTAFDB | past_reference_history | d10_past | 218 | 26 | 1.036 | 0.910 | 1.178 |
| LTAFDB | past_reference_history | d10_dev | 218 | 26 | 1.336 | 1.204 | 1.483 |
| SHDB | overall | d10 | 118 | 33 | 0.938 | 0.854 | 1.031 |
| SHDB | history_adjusted | d10 | 118 | 33 | 0.929 | 0.835 | 1.034 |
| SHDB | within_between_both | d10_mean | 118 | 33 | 0.905 | 0.792 | 1.035 |
| SHDB | within_between_both | d10_within | 118 | 33 | 0.990 | 0.946 | 1.035 |
| SHDB | within_between_history | d10_mean | 118 | 33 | 0.889 | 0.780 | 1.013 |
| SHDB | within_between_history | d10_within | 118 | 33 | 0.986 | 0.892 | 1.091 |
| SHDB | within_between_both_history | d10_mean | 118 | 33 | 0.893 | 0.778 | 1.026 |
| SHDB | within_between_both_history | d10_within | 118 | 33 | 0.987 | 0.892 | 1.091 |
| SHDB | patient_stratified | d10 | 99 | 15 | 0.970 | 0.877 | 1.073 |
| SHDB | past_reference | d10_past | 84 | 15 | 0.889 | 0.818 | 0.965 |
| SHDB | past_reference | d10_dev | 84 | 15 | 0.923 | 0.820 | 1.039 |
| SHDB | past_reference_history | d10_past | 84 | 15 | 0.871 | 0.744 | 1.019 |
| SHDB | past_reference_history | d10_dev | 84 | 15 | 0.923 | 0.796 | 1.069 |

Excluding the highest-contributing patients changes the marginal estimate modestly.

| dropped_top | model | episodes | patients | hr | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | M3 | 452 | 106 | 0.946 | 0.899 | 0.996 |
| 0 | M5 | 452 | 106 | 1.039 | 0.964 | 1.119 |
| 1 | M3 | 410 | 105 | 0.942 | 0.894 | 0.993 |
| 1 | M5 | 410 | 105 | 1.030 | 0.954 | 1.113 |
| 2 | M3 | 386 | 104 | 0.943 | 0.895 | 0.993 |
| 2 | M5 | 386 | 104 | 1.032 | 0.954 | 1.117 |
| 3 | M3 | 364 | 103 | 0.942 | 0.892 | 0.995 |
| 3 | M5 | 364 | 103 | 1.026 | 0.947 | 1.111 |
