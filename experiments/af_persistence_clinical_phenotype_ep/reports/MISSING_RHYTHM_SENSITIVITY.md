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

## Exploratory multiple-path sensitivity

Twenty rhythm completions were generated for the 162 episodes in the 95%-coverage, 300-second-gap sample. Each unknown segment was divided into steps no longer than 10 seconds. A two-state Markov model used transitions and state exposure from that episode's own pre-onset 48-hour history. A prior of one transition over six hours per state stabilized sparse histories. Where available inside the window, the state on either side conditioned the path. Rhythm after the prediction cutoff was excluded.

The imputed trajectories were used to recompute both burden and density. The pooled density hazard ratio was 0.888 with a normal pooled interval of 0.813–0.970. Across the 20 completions, point estimates ranged from 0.88825 to 0.88836. The pooling combines between-path variation with the original model's patient-clustered standard error. It holds the estimated transition rates fixed and does not propagate their estimation uncertainty. The Markov model and prior are exploratory assumptions, and these results do not establish a bound on density or its association.

A second sensitivity sampled the two transition rates from gamma distributions conditional on each window's observed transitions and state exposure, using the same prior. Forty completed paths gave a pooled hazard ratio of 0.888 and an approximate interval of 0.813–0.970. The between-imputation log-coefficient variance was 9.7 × 10⁻¹⁰, compared with 8.4 × 10⁻¹⁰ when the rates were fixed. The two approaches produced nearly identical estimates in this sample.

This sensitivity represents rate uncertainty under the specified window-local Markov model. It samples rates separately for each episode's history and does not model shared patient-level transition rates, uncertainty in the prior, or deviations from the Markov assumption. The pooling uses the fitted model's clustered normal uncertainty.
