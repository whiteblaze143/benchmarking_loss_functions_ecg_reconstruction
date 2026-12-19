# Execution tracker

Reference baseline `bfa51e5a`; branch `feat/af-density-final-clinical-inference`. All analyses are exploratory post-hoc extensions.

| Item | Status | Evidence |
|---|---|---|
| Worktree, baseline, frozen analysis plan | Complete | Local and remote baseline agreed; isolated worktree and plan frozen before fits |
| Population/temporal audit | Complete | Canonical independent re-extraction reproduced all 734 episodes, durations, events and historical features exactly; 349 Holter recordings and 10,981.8 hours |
| Paired absolute probabilities and support | Complete | 5,000 refits per population across full/capped models and fixed/resampled standardization. Additional exact longest-share bound and paired model-difference export complete |
| Density vs episode duration and RMST | Complete | Aggregate cohort heatmaps; censor-aware group KM/risk/median and paired 1,000-refit RMST estimates |
| Selection and progressive adjustment | Complete | Z1–Z5 cohort and both-status patient models; ten progressive models, 16 history subsets, 2,000 refits and all 24 covariate orders |
| Temporal scale | Complete | Independent 15-window extraction, 13,500 feasibility and coverage-gap-assignment association cells, 224 direct matched contrasts incl unsupported, exact common intersections and simultaneous subset intervals, 2,000-refit Vilnius 24h |
| Patient heterogeneity and segmentation | Complete | Within/between, patient-stratified, equal-patient weighting, 1,000 single-episode draws, full LOO + top exclusions/caps/nonoverlap; 26 segmentation configurations and private contributions |
| Dynamic landmark and duration dependence | Complete | Nine landmark feasibility, 1,000 supported probability draws, Weibull frailty, time-varying Cox, piecewise exponential and discrete logistic duration interactions |
| Final predictive evaluation | Complete | P0–P8, separate eligible/defined Holter and Vilnius, 1,000 fixed draws; M03 1,000 full refits, M17 1,000 full refits complete; matched 6/24 grouped refits complete |
| Vilnius and figures | Complete | 39 workbook IDs linked to ECGs, separate conservative age and sex sensitivity, pooled sensitivity, aggregate influence, 16 figure families in PDF/SVG/RGB PNG formats |
| Abstracts and reviewer response | Complete | Six plain text drafts, exact character counts, Google Docs original read (no comment threads), four supplied comments addressed, unsent email |
| QA and evidence matrix | 33 tests passed | Synthetic boundaries, known effects, prior causal features, exact probability parity, locked and privacy checks. One preexisting tracked report checksum difference and three nontracked generated cache differences recorded. |
| Branch commit/push | Complete | Commit c81cb721 pushed; see current Git history for subsequent audit updates |

## Execution notes

The original sequential timeframe run was replaced with a deterministic four-process implementation and hash-keyed fit reuse after reconstruction was cached. The same 75 coverage/length combinations were recomputed; all 13,500 natural sensitivity cells are reported. The preliminary 2,000 absolute probability run was extended to 5,000 as planned. A floating point equality assertion in the landmark QA was corrected to a 1 ns tolerance, with no change to eligibility. An extreme-bootstrap numerical instability in dynamic probabilities was resolved via log-cumulative-hazard evaluation; one Zenodo dynamic draw remains invalid and is counted. The unchanged primary paired estimates were reproduced by independent lifelines point fitting. All main model inputs and private influence rows remain in the existing data directory or local private cache.
