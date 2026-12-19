# Alternative episode landmarks

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

Each landmark was rebuilt from the rhythm annotations, so earlier landmarks include episodes that ended before six minutes. Counts refer to all eligible episodes; density comparisons use the smaller density-defined sample.

| L_min | episodes | patients | events | controls | censored |
| --- | --- | --- | --- | --- | --- |
| 1 | 1603 | 239 | 1293 | 293 | 17 |
| 3 | 1013 | 227 | 706 | 291 | 16 |
| 6 | 734 | 217 | 431 | 287 | 16 |
| 15 | 503 | 205 | 227 | 265 | 11 |
| 30 | 394 | 197 | 144 | 238 | 12 |
| 60 | 295 | 174 | 82 | 206 | 7 |
| 120 | 206 | 142 | 57 | 141 | 8 |

| L_min | model | n_episodes | n_patients | delta_auc_A6_minus_A5 | delta_auc_ci_lo | delta_auc_ci_hi |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | M03_RegDiscreteLogit | 1388 | 140 | -0.002 | -0.012 | 0.005 |
| 1 | M17_LogisticHazard | 1388 | 140 | 0.006 | -0.001 | 0.016 |
| 3 | M03_RegDiscreteLogit | 824 | 129 | -0.008 | -0.020 | 0.002 |
| 3 | M17_LogisticHazard | 824 | 129 | -0.006 | -0.019 | 0.005 |
| 6 | M03_RegDiscreteLogit | 553 | 117 | -0.012 | -0.027 | 0.002 |
| 6 | M17_LogisticHazard | 553 | 117 | -0.003 | -0.028 | 0.024 |
| 15 | M03_RegDiscreteLogit | 331 | 105 | 0.000 | -0.015 | 0.012 |
| 15 | M17_LogisticHazard | 331 | 105 | -0.030 | -0.069 | 0.018 |
| 30 | M03_RegDiscreteLogit | 231 | 100 | 0.004 | -0.020 | 0.026 |
| 30 | M17_LogisticHazard | 231 | 100 | -0.012 | -0.055 | 0.028 |
| 60 | M03_RegDiscreteLogit | 152 | 85 | -0.001 | -0.023 | 0.026 |
| 60 | M17_LogisticHazard | 152 | 85 | 0.018 | -0.032 | 0.079 |
| 120 | M03_RegDiscreteLogit | 92 | 68 | -0.014 | -0.037 | 0.007 |
| 120 | M17_LogisticHazard | 92 | 68 | -0.001 | -0.093 | 0.101 |

Changing the landmark changes the population. These contrasts do not track an individual patient through successive episode durations. Cohort-specific conditional Kaplan–Meier estimates appear in `landmark_kaplan_meier.csv`; its conventional intervals do not account for repeated episodes. A separate density-by-current-duration interaction model remains a distinct analysis.

A secondary time-varying Cox model updates elapsed-time terms only at predetermined interval starts. It starts at one minute and caps follow-up at 24 hours. The interaction HR is for a 0.10 density increase multiplied by one unit of log(1 + elapsed minutes / 6). Intervals use 100 patient-level bootstrap refits.

| coverage | n_episodes | n_patients | n_events_by_24h | interaction_hr | interaction_hr_ci_lo | interaction_hr_ci_hi | bootstrap_valid | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict100 | 1388 | 140 | 1359 | 0.971 | 0.934 | 1.003 | 100 | fit |
| coverage95 | 1522 | 142 | 1477 | 0.975 | 0.936 | 1.009 | 100 | fit |
