# Ambulatory AF persistence experiment plan

## 1. Reproduce the one-hour comparison and audit features

Use the frozen six-hour analytic episodes from `../tables/onset.parquet`. Keep the 3,055 primary episodes from 134 patients and the three leave-one-cohort-out splits. Derive episode timestamps from the six-hour row endpoint (index onset) and annotated duration. Verify against the source run ledger. Within the same recording, require a known prior onset within the six-hour window and an observed prior offset strictly before the prediction time. Exclude the index episode from every feature. Preserve missing history with an explicit flag and a fixed zero contribution for unavailable duration. Give **both** control and augmented models the availability flag. Report performance on all eligible episodes and describe availability by cohort.

Planning-only data check with a 1 µs buffer: at least one fully observed prior run was available for 124/140 IRIDIA-AF, 2,354/2,364 LTAFDB, and 544/551 SHDB episodes. At least two were available in 66, 2,327, and 501 episodes respectively. First reproduce the existing logistic AUCs and censoring-weighted Brier scores to numerical tolerance before adding the availability flag.

Verify the timestamp join and duplicate keys. Test episodes that touch the six-hour boundary, have unknown prior offset, have no prior run, or end at the target horizon. A deliberate feature construction check should confirm that removing future rows cannot change any earlier feature.

## 2. Run the same-endpoint ablation

- **A** uses six-hour burden, log episode count, log recency, and the prior-run availability flag.
- **B** adds log duration of the most recent completed AF run to A. The decision contrast is B versus A.
- **C** adds linear density to B. Compare C versus B to isolate residual density value.
- **Secondary representation check** replaces last duration with the fraction of completed prior runs exceeding 60 minutes. Give its comparison model the same completed-run count so any gain cannot be attributed to the count. Treat this as secondary and report every result. Prior long runs that started before the window are unmeasurable under this feature rule.

Keep transforms fixed and train only on development cohorts. Reuse the established IPCW model and start with 500 paired patient bootstrap refits per holdout. Resample patients within each cohort, refit all models and censoring weights on each draw, and use the same draws for all variants. Brier score is the primary metric for probability accuracy, with AUC, calibration-in-the-large, and observed versus predicted probabilities as secondary metrics. Report absolute metrics, paired changes, cohort denominators, and the equal-cohort mean as a descriptive summary. Cohort-specific intervals describe sampling within these cohorts. The already examined cohorts cannot serve as a fresh confirmatory test.

**Decision gate.** Advance B only if Brier score improves in at least two cohorts, the third shows no material worsening, and the size of the gain is large enough to justify a separate validation study. For triage, propose an absolute improvement of 0.005 in at least one cohort and no worsening beyond 0.005 elsewhere, alongside calibration and bootstrap intervals. This is a planning threshold on squared probability error and has no validated clinical meaning. Imprecise or discordant estimates end the model search on these cohorts. A positive pattern motivates a locked evaluation on new data.

## 3. Conditional follow-up at 30 minutes

If Stage 2 passes, ask of episodes still active at minute 30 whether the annotated AF run will persist for another 60 minutes. At a fixed landmark, elapsed time is the same for every episode, so a clock-only model is a training-cohort risk estimate. Compare that with the same pre-onset history baseline, then add prior completed episode duration. Freeze all history at onset for the main comparison. Evaluate density only as a deletion check, using a common episode set and accounting explicitly for unavailable pre-onset history. An early end to observation is censoring.

Existing recent-window support gives a feasibility reference rather than an exact analysis denominator: 351 episodes in 186 patients, with 122 observed ends in the next hour, 219 observed persisters, and 10 indeterminate. Only 36 patients in the recent-window reference set had both an observed end and an observed persister across their eligible episodes (16 IRIDIA-AF, 14 LTAFDB, 6 SHDB). The existing defined pre-onset-density subset has only 196 episodes in 92 patients. Before fitting the follow-up, enumerate the actual matched coverage and outcomes by cohort, and label it exploratory if uncertainty precludes a useful transport conclusion. Use a cohort calibration plot and a paired results table. The potential use is persistence monitoring. Treatment decisions would require a defined action, a credible threshold, and separate evidence.

## Execution order and budget

| Order | Work | Local estimate | Gate |
|---|---|---|---|
| 1 | Join run times, audit boundaries and reproduce A's predecessor | 30–90 minutes implementation, under 5 minutes CPU | Matched denominators and no future data |
| 2 | Run the same-endpoint model and deletion comparisons | 5–15 minutes CPU, zero GPU | Cross-cohort Brier and calibration review |
| 3 | Freeze and check the 30-minute risk set | 30–90 minutes implementation, 5–15 minutes CPU | Stage 2 evidence plus adequate independent support |
| 4 | Lock the final comparison for a new ambulatory cohort | Data access determines schedule | Verify permissions, annotations, and external independence |

The existing HRS abstract retains the current evidence during planning.
