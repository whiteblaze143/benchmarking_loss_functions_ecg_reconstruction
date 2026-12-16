# Missing rhythm and paired 48-hour AF density

The reconstruction applies five definitions to the same 48-hour source windows. Each window must be fully covered by disjoint AF, non-AF or unknown intervals. The first three preserve elapsed time.

| Scenario | Burden | Density representation |
| --- | --- | --- |
| M1 | Confirmed AF / elapsed time | Unknown assigned non-AF |
| M2 | Confirmed AF plus unknown / elapsed time | Unknown assigned AF |
| M3 | Confirmed AF plus qualifying bridged unknown / elapsed time | Unknown gaps up to 300 seconds bridged only between observed AF on both sides |
| M4 | Confirmed AF / known time | Known intervals concatenated |
| M6 | Confirmed AF / known time | Chronological unknown-as-non-AF density |

Bridging uses observations inside the predictor window. Under at least 95% coverage, 176 episodes had sufficient elapsed history. Bridging changed burden in 59 windows. The mean increase was 0.00041 of the full window and the largest was 0.01996.

With at least 95% coverage and no unknown gap longer than 300 seconds, all five scenarios were compared on the same 162 episodes from 32 patients. Their burden-adjusted density hazard ratios per 0.1 density ranged from 0.887 to 0.888. These are penalized exploratory Cox estimates for full-follow-up termination. The table of intervals uses the parent clustered standard-error implementation and is not a patient-refitting bootstrap.

Without a gap cap, unknown-as-non-AF density was defined for 163 of 176 eligible episodes. The 300-second cap retained 162. Unknown-as-AF was defined for 168 before the cap, illustrating why scenarios must be compared on matched episodes.

The coverage table also evaluates 90%, 97.22%, 99% and 100% thresholds and the requested gap caps. At complete coverage, M1 is the complete-coverage definition. The known-time calculation changes the time axis. Multiple plausible-path imputation and propagation of missing-rhythm uncertainty remain pending.
