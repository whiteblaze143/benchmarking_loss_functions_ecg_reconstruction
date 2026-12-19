# One hour from onset versus landmark

Post-hoc methodological extension of the locked HRS analysis. All confidence intervals are exploratory and are not adjusted for multiple comparisons.

Both endpoints use exactly the same pre-onset features and episodes. Termination by minute 60 from onset is 54 minutes after eligibility. The existing endpoint is minute 66 from onset, or 60 minutes after eligibility. Across 618 episodes, six persistent-at-54-minute labels become termination at 60 minutes and one becomes censored. Of the 452 density-defined episodes, five become termination and one becomes censored.

| population | horizon_min | episodes | patients | events | controls | censored |
| --- | --- | --- | --- | --- | --- | --- |
| all_eligible | 54.000 | 618 | 201 | 341 | 266 | 11 |
| all_eligible | 60.000 | 618 | 201 | 347 | 259 | 12 |
| density_defined | 54.000 | 452 | 106 | 309 | 135 | 8 |
| density_defined | 60.000 | 452 | 106 | 314 | 129 | 9 |

| cohort | 3240 | 3600 | episodes |
| --- | --- | --- | --- |
| IRIDIA | censored | censored | 2 |
| IRIDIA | persistent | censored | 1 |
| IRIDIA | persistent | persistent | 42 |
| IRIDIA | persistent | termination | 1 |
| IRIDIA | termination | termination | 34 |
| LTAFDB | censored | censored | 6 |
| LTAFDB | persistent | persistent | 55 |
| LTAFDB | persistent | termination | 3 |
| LTAFDB | termination | termination | 190 |
| SHDB | persistent | persistent | 32 |
| SHDB | persistent | termination | 1 |
| SHDB | termination | termination | 85 |

The patient-resampled Kaplan–Meier termination probability is shown below. The difference row compares the 60-minute residual endpoint with the 54-minute endpoint.

| population | horizon_min | episodes | patients | probability | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| all_eligible | 54.0 | 618 | 201 | 0.556 | 0.469 | 0.628 |
| all_eligible | 60.0 | 618 | 201 | 0.566 | 0.476 | 0.639 |
| all_eligible | difference_60_minus_54 | 618 | 201 | 0.010 | 0.003 | 0.017 |
| density_defined | 54.0 | 452 | 106 | 0.690 | 0.604 | 0.749 |
| density_defined | 60.0 | 452 | 106 | 0.701 | 0.615 | 0.759 |
| density_defined | difference_60_minus_54 | 452 | 106 | 0.011 | 0.003 | 0.020 |

For this sensitivity the Cox models administratively censor at the respective horizons. Density estimates are similar between endpoints, and intervals for both endpoints include 1. The full-follow-up estimate is available separately.

| model | horizon_min | hr | lo | hi | p |
| --- | --- | --- | --- | --- | --- |
| M3 | full | 0.946 | 0.899 | 0.996 | 0.035 |
| M5 | full | 1.039 | 0.964 | 1.119 | 0.313 |
| M3 | 54.0 | 0.950 | 0.888 | 1.016 | 0.134 |
| M5 | 54.0 | 1.045 | 0.949 | 1.150 | 0.370 |
| M3 | 60.0 | 0.950 | 0.889 | 1.016 | 0.134 |
| M5 | 60.0 | 1.049 | 0.954 | 1.153 | 0.327 |
