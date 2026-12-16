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
