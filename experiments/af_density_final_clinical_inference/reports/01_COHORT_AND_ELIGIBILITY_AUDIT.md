# Cohort and eligibility audit

Post-hoc exploratory analysis. The original study and its locked estimates are preserved. Intervals are descriptive unless multiplicity correction is explicitly reported.

The independent reconstruction uses the locked canonical Holter annotations, including beat-harmonized AF runs, and Vilnius rhythm intervals with its confirmed 0/1 polarity. The four cohorts reproduce all 734 index episodes, their outcome, duration, burden and density exactly. The Holter totals comprise 349 recordings, 329 monitored people and 10,981.8 hours; 618 episodes from 201 patients qualified. Density was defined for 452 episodes from 106 patients. The 166 remaining episodes had zero historical AF and came from 128 patients. Thirty-three patients contributed to both groups. Vilnius had 39 monitored patients, 116 eligible episodes from 16 people and 101 defined episodes from 11.

| cohort | recordings | monitoring_hours | interpretable_hours | annotated_af_runs | observed_onset | lasting_gt_360 | six_hours_available | six_hours_known | preceding_af | density_defined | terminated | censored_unknown | censored_boundary | monitored_patients | eligible_patients | defined_patients | zero_burden_patients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IRIDIA | 167 | 6690 | 6687 | 388 | 364 | 275 | 226 | 226 | 80 | 80 | 184 | 0 | 42 | 152 | 121 | 37 | 109 |
| LTAFDB | 84 | 1961 | 1935 | 3286 | 3244 | 354 | 257 | 255 | 254 | 254 | 238 | 0 | 17 | 84 | 37 | 36 | 1 |
| SHDB | 98 | 2331 | 2330 | 751 | 729 | 171 | 137 | 137 | 118 | 118 | 137 | 0 | 0 | 93 | 43 | 33 | 18 |
| ZENODO | 39 | 6404 | 6284 | 1954 | 1055 | 186 | 178 | 116 | 101 | 101 | 109 | 7 | 0 | 39 | 16 | 11 | 9 |

| cohort | matched | only_rebuilt | only_locked | max_burden_difference | max_density_difference | outcome_mismatches | max_duration_difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IRIDIA | 226 | 0 | 0 | 0 | 0 | 0 | 0 |
| LTAFDB | 255 | 0 | 0 | 0 | 0 | 0 | 0 |
| SHDB | 137 | 0 | 0 | 0 | 0 | 0 | 0 |
| ZENODO | 116 | 0 | 0 | 0 | 0 | 0 | 0 |

A six-hour window ends at the observed non-AF→AF transition. The current episode must continue strictly beyond 360 seconds. Historic AF runs under six minutes enter the density calculation; segments intersecting the start contribute their clipped duration. The previous-run duration uses its complete observed span even when it begins before the lookback. Where either run boundary is unobserved, the measured duration is a lower bound. No time from the index run enters history.

The endpoint is observed AF→annotated non-AF. It establishes cessation of annotated AF. The rhythm taxonomy and intervention data do not establish sinus rhythm, spontaneous cessation or cardioversion. If AF continues to an unknown interval or recording boundary the remaining duration is right-censored. For fixed-time outcomes, a censor before horizon is unknown; a censor at or beyond horizon establishes persistence through that time. Follow-up starts at minute six; minute 60 from onset is 54 residual minutes, and minute 66 is 60 residual minutes.

Prior termination counts only use outcomes already resolved at the landmark and earlier episodes in the same recording. Retrospective patient means are used only for association. The independent fixture suite verifies boundary cases and earlier feature availability. See [cohort-flow figure](../figures/FIG_S1_STUDY_FLOW.pdf) and [tests](../tests/test_final_clinical.py).
