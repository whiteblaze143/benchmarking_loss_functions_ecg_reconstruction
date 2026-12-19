# Alternative prediction horizons

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

| H_min | episodes | events | controls | censored |
| --- | --- | --- | --- | --- |
| 15 | 734 | 285 | 443 | 6 |
| 30 | 734 | 355 | 368 | 11 |
| 60 | 734 | 431 | 287 | 16 |
| 120 | 734 | 512 | 200 | 22 |
| 240 | 734 | 597 | 106 | 31 |
| 360 | 734 | 618 | 80 | 36 |
| 720 | 734 | 647 | 34 | 53 |
| 1440 | 734 | 662 | 8 | 64 |

| H_min | model | n_episodes | n_patients | n_events_H | delta_auc_A6_minus_A5 | delta_auc_ci_lo | delta_auc_ci_hi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | M03_RegDiscreteLogit | 553 | 117 | 274 | -0.023 | -0.040 | -0.005 |
| 15 | M17_LogisticHazard | 553 | 117 | 274 | -0.016 | -0.028 | -0.002 |
| 30 | M03_RegDiscreteLogit | 553 | 117 | 332 | -0.016 | -0.030 | -0.003 |
| 30 | M17_LogisticHazard | 553 | 117 | 332 | -0.005 | -0.022 | 0.011 |
| 60 | M03_RegDiscreteLogit | 553 | 117 | 396 | -0.012 | -0.027 | 0.002 |
| 60 | M17_LogisticHazard | 553 | 117 | 396 | -0.003 | -0.028 | 0.024 |
| 120 | M03_RegDiscreteLogit | 553 | 117 | 452 | -0.011 | -0.026 | 0.004 |
| 120 | M17_LogisticHazard | 553 | 117 | 452 | 0.004 | -0.021 | 0.030 |
| 240 | M03_RegDiscreteLogit | 553 | 117 | 500 | -0.001 | -0.019 | 0.018 |
| 240 | M17_LogisticHazard | 553 | 117 | 500 | -0.014 | -0.053 | 0.029 |
| 360 | M03_RegDiscreteLogit | 553 | 117 | 509 | -0.010 | -0.026 | 0.003 |
| 360 | M17_LogisticHazard | 553 | 117 | 509 | 0.025 | -0.045 | 0.106 |
| 720 | M03_RegDiscreteLogit | 553 | 117 | 521 | -0.016 | -0.066 | 0.037 |
| 720 | M17_LogisticHazard | 553 | 117 | 521 | 0.007 | -0.036 | 0.036 |
| 1440 | M03_RegDiscreteLogit | 553 | 117 | 526 | — | — | — |
| 1440 | M17_LogisticHazard | 553 | 117 | 526 | — | — | — |

The numbers of cases, controls and censored observations change with H. Prior outcome features and censoring weights were rebuilt at each horizon. In the strict 24-hour density-defined sample all 553 episodes are observed to terminate by H or are censored before H; there are no resolved controls and AUROC is undefined. Longer-horizon results cannot be compared as if the outcome definition or event prevalence were fixed.
