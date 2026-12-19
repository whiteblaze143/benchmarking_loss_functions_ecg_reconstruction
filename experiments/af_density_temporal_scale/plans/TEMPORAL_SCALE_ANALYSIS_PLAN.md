# AF-density temporal-scale sensitivity plan

**Frozen:** 2026-12-18 19:45 UTC  
**Status:** exploratory, retrospective; initiated at the investigator's request to run all proposed timeframes.  
**Reference configuration:** W=6 h, L=6 min, H=60 min.  
**Scope:** separate extension; existing HRS primary analysis, locked experiments, and DENSITY-AF-LONG protocol are not edited.

## Questions and candidate values

Vary one scale at a time first, then evaluate the specified multiscale contrasts.

- Historical lookback W: 15 min (feasibility only), 30 min, 1, 2, 3, 6, 12, 24, 48, 72, 96, and 120 h where support allows; fix L=6 min, H=60 min.
- Current-episode landmark L: 1, 3, 6, 15, 30, 60, and 120 min where supported; fix W=6 h, H=60 min.
- Subsequent termination horizon H: 15, 30, 60, 120, 240, 360, 720, and 1440 min where supported; fix W=6 h, L=6 min.
- Multiscale features: 1, 6, 12, 24, and 48 h density and burden, paired scales (1/6 h, 3/24 h, 6/48 h), and differences where both densities are defined.
- Training-selected W: nested patient-grouped selection over 1, 2, 3, 6, and 12 h inside each outer training split only.

## Definitions and safeguards

For episode onset t0, historical features use only [t0-W,t0). The index episode is excluded. At landmark t0+L, the target is annotated termination during (t0+L,t0+L+H], conditional on remaining in AF and observable at the landmark. Earlier landmarks are rebuilt from original annotations rather than filtered from the 6-minute set. Horizon-specific censoring, outcomes, and IPCW are reconstructed for each H.

Density is undefined at zero or complete AF burden; never encode undefined density as zero. Distinguish boundary-unobserved time from observed non-AF. Preserve unknown time and evaluate strict complete coverage plus available relaxed coverage scenarios. Report every proposed timeframe, eligibility and patient counts, cases, controls, censoring, support failures, patient concentration, and coverage. Natural eligibility, pairwise 6-hour matched sets, and common 1/2/3/6/12-hour samples are separate estimands. Direct window contrasts use the same episodes and paired patient bootstrap with refitting where feasible. Cohort-specific results precede any macro-average; do not substitute a partial-cohort macro-average.

Outcome models are exploratory because these data and outcomes have been examined. Report confidence intervals as exploratory; no favorable-window selection by test performance or significance. Training-selected windows are selected only inside training folds. Prior termination features are reconstructed using information available at the prediction time. Report model failures and convergence diagnostics.

## Reuse versus new work

Reuse existing corrected four-cohort manifests, risk-set extraction, corrected M03/M17 implementations, censoring-aware evaluation, and patient-cluster uncertainty after auditing their time origins and leakage safeguards. Existing multiday results cover 6–168-hour feature eligibility and several multiscale analyses but do not cover all short windows, all listed landmarks/horizons, or all requested matched predictive contrasts. Recompute missing scales and all new outcomes in this directory; do not overwrite historical artifacts.

## Deliverables

1. Historical-window eligibility and measurement report.
2. Historical-window association and within/between report.
3. Historical-window prediction report.
4. Alternative-landmark report.
5. Alternative-prediction-horizon report.
6. Multiscale-density report.
7. Nested-window selection report.
8. Master evidence matrix and HRS interpretation update.
9. Figures T1-T7 with cohort definitions, denominators, and uncertainty.
10. Synthetic and data-integrity verification covering boundaries, no leakage, density undefinedness/saturation, unknowns, landmarks, horizons, matched samples, and patient-grouped selection.

## Feasibility gates

Before fitting each model, tabulate unique patients, within-patient exposure variation, events, controls, censoring, and optimizer support by cohort/timeframe. A timeframe lacking support is reported as unsupported with the observed denominators; do not force a fit. Keep the 15-minute W as measurement feasibility only. Do not claim a clinically optimal W, L, or H from this post-hoc evaluation.
