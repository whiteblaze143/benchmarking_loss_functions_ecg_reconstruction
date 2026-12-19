# Historical-window eligibility

Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.

| W_min | episodes | patients | density_defined | events | controls | censored |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 969 | 260 | 626 | 576 | 365 | 28 |
| 30 | 954 | 256 | 633 | 569 | 359 | 26 |
| 60 | 930 | 254 | 633 | 550 | 355 | 25 |
| 120 | 890 | 245 | 637 | 528 | 341 | 21 |
| 180 | 848 | 237 | 615 | 505 | 326 | 17 |
| 360 | 734 | 217 | 553 | 431 | 287 | 16 |
| 720 | 502 | 172 | 395 | 286 | 201 | 15 |
| 1440 | 127 | 55 | 87 | 44 | 81 | 2 |
| 2880 | 37 | 24 | 29 | 9 | 28 | 0 |
| 4320 | 9 | 8 | 9 | 0 | 9 | 0 |
| 5760 | 1 | 1 | 1 | 0 | 1 | 0 |
| 7200 | 1 | 1 | 1 | 0 | 1 | 0 |

The 15-minute window is a measurement check only. Density is undefined at zero or complete AF burden and is never recoded as zero in the new paired density comparisons. A single AF run can yield the ceiling value of 1. The coverage table contains 95%, 97.22%, 99%, and complete observed-rhythm thresholds; the last three threshold levels do not replace the original annotations. See `measurement_audit.csv` for recordings, within-cohort density and burden quartiles, ceiling, prior-run counts, patient concentration and correlations.

At 15 minutes, prior runs and ceiling values are distributed as follows:

| cohort | n_patients | n_episodes | n_density_defined | n_prior_runs_zero | n_single_run | n_one_run_ceiling | n_density_ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IRIDIA | 141 | 274 | 38 | 236 | 28 | 28 | 28 |
| LTAFDB | 46 | 351 | 335 | 16 | 122 | 122 | 122 |
| SHDB | 50 | 170 | 130 | 40 | 63 | 63 | 63 |
| ZENODO | 23 | 174 | 123 | 51 | 59 | 59 | 59 |

`coverage_assignment_sensitivity.csv` compares unknown-as-non-AF, unknown-as-AF, and concatenated known time with 60-second and 300-second maximum-gap restrictions. These assignments are sensitivity analyses, not automatic upper and lower bounds for density. `agreement_bridging_sensitivity.csv` separately treats an unknown gap as its neighboring rhythm only when both immediate observed neighbors agree and the gap is at most 60 or 300 seconds. Bridging can change the eligible population and is not a direct replacement for observed labels.
