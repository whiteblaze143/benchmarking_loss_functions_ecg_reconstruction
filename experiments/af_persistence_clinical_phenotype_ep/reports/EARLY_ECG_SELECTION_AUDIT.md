# Selection into early ECG candidate measurements

The first-minute candidate checks passed for 148 of 734 eligible episodes. This audit joins each episode to the strict-history manifest and available clinical metadata. It reports censoring, outcomes, six-hour history, duration, age, sex, BMI and documented medication separately for the passing and nonpassing windows.

| Cohort | First-minute result | Episodes | Patients | Terminated within 60 min | Known persistent at 60 min | Censored before 60 min |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IRIDIA | Pass | 42 | 32 | 8 | 33 | 1 |
| IRIDIA | Did not pass | 184 | 104 | 51 | 128 | 5 |
| LTAFDB | Pass | 26 | 10 | 13 | 13 | 0 |
| LTAFDB | Did not pass | 229 | 36 | 180 | 43 | 6 |
| SHDB | Pass | 16 | 6 | 11 | 5 | 0 |
| SHDB | Did not pass | 121 | 42 | 84 | 37 | 0 |
| Zenodo | Pass | 64 | 8 | 50 | 11 | 3 |
| Zenodo | Did not pass | 52 | 15 | 34 | 17 | 1 |

The outcome composition differs between passing and nonpassing episodes. LTAFDB in particular has fewer observed 60-minute terminations among passing episodes, proportionally. A patient can contribute episodes to both groups, so patient counts across the two rows cannot be added. The analysis is descriptive and does not quantify an independent effect of ECG quality.

The CSV reports clinical values with their available-patient denominators. Clinical fields are structurally unavailable in LTAFDB and medication fields in IRIDIA. Rhythm-control status uses the conservative listing definition. A missing or incomplete source listing without a documented drug remains unknown. Beta-blocker counts indicate documented listings and do not establish that other patients were untreated.

Only first-minute availability is assessed here. Quality thresholds remain provisional, and blinded ECG review and selection-adjusted prediction analyses remain pending.

## Patient-cluster uncertainty in outcome composition

Among episodes with a known 60-minute outcome, the observed termination fraction in passing minus nonpassing windows was −0.090 in IRIDIA (95% patient-bootstrap interval −0.230 to +0.060), −0.307 in LTAFDB (−0.624 to −0.057), −0.007 in SHDB (−0.437 to +0.216), and +0.153 in Zenodo (−0.006 to +0.367). Complete patient clusters were resampled within each cohort, preserving episodes in both quality groups. At least 2,195 of 2,200 draws were valid for every cohort. The aggregate output is `results/ecg_selection_outcome_contrast.csv`.

This is an episode-weighted, complete-known-outcome comparison, not a censoring-adjusted or covariate-adjusted estimate. Patients can contribute to both groups. It does not determine why quality checks fail, establish a causal quality effect, or validate the candidates. In particular, differences in cohort annotation, episode and patient composition, and provisional thresholds may affect the estimates.
