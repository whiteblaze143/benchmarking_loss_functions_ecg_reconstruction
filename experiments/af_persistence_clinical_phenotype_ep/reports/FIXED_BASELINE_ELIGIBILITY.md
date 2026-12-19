# Fixed-baseline eligibility and prior history

The replay uses 388 recordings and evaluates 11 baseline lengths from 6 to 168 hours. For each length it reports recording counts through elapsed duration, rhythm coverage, AF presence, density availability, follow-up, new known-onset AF, the six-minute landmark, outcome resolution, and repeated episodes. The CSV includes pooled and cohort-specific counts at 95%, 97.22%, and 100% coverage.

| Baseline | Recordings with ≥95% coverage | With density and >10 min follow-up | Landmark episodes | Patients |
| --- | ---: | ---: | ---: | ---: |
| 6 h | 381 | 180 | 466 | 81 |
| 12 h | 382 | 250 | 415 | 93 |
| 18 h | 383 | 292 | 299 | 79 |
| 24 h | 229 | 84 | 162 | 31 |
| 36 h | 95 | 67 | 147 | 30 |
| 48 h | 72 | 53 | 126 | 26 |
| 72 h | 56 | 48 | 90 | 20 |
| 96 h | 35 | 30 | 58 | 11 |
| 120 h | 32 | 31 | 41 | 9 |
| 144 h | 31 | 30 | 25 | 4 |
| 168 h | 19 | 18 | 0 | 0 |

The 24-, 48-, and 72-hour landmark episode, patient, and full follow-up termination counts reproduce the frozen table. Under strict coverage, some recordings at 6–18 hours had baseline density and follow-up, but none had a qualifying later landmark. The only strict 24-hour recording with density had no post-baseline monitoring. From 36 hours onward, no recording met strict coverage.

Replacing the historical requirement of more than 600 seconds of follow-up with any positive follow-up added 10 recordings and one known-onset episode at the 24-hour, 95% baseline. The additional onset failed the six-minute landmark. Neither rule changed landmark episode counts at any audited window or coverage level.

History is evaluated at the cutoff. A known-onset run still in AF after six minutes plus 60 minutes contributes a resolved nontermination even when its final duration is unavailable. Exact durations and observed lower bounds are summarized separately. At 95% coverage, this added three resolved outcomes across the 31 qualifying recordings at 24 hours, one across 27 recordings at 48 hours, and zero at 72 hours. The revised features have yet to be carried into the fixed-baseline models.
