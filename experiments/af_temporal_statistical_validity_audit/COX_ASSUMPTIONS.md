# Cox assumptions — interim findings

Status: incomplete exploratory analysis. This report covers the frozen 452 density-defined episodes from 106 patients in the three Holter cohorts. It does not yet cover all Cox models, clinical endpoint validity, time-varying coefficient plots, clustered bootstrap uncertainty for nonlinear contrasts, or independent validation of Schoenfeld-test calibration for clustered recurrent events.

## Risk set and time origin

The saved analysis enters each known-onset episode after six minutes of AF and uses `remaining_sec = dur_sec - 360` as the follow-up duration. The arithmetic matches the canonical manifest within 4e-12 seconds. It excludes episodes that have not lasted beyond six minutes and uses annotated transition to non-AF as the event. The model is therefore conditional on reaching the landmark. The cohort-stratified Cox fits use Efron's tied-event partial likelihood in lifelines and patient-clustered coefficient standard errors. These features do not establish that recurrent-event or censoring assumptions hold.

## Proportional hazards

The exploratory rank-transformed Schoenfeld tests in `COX_SCHOENFELD_TESTS.csv` gave density p=0.795 in the burden-adjusted model and p=0.185 in the history-adjusted model. Burden p values were 0.575 and 0.580. The models used the original 1e-6 ridge penalty and cohort strata. These are individual, unadjusted diagnostic p values. Their calibration under repeated patient episodes has not been independently established, and a nonsignificant result cannot establish proportional hazards. Plot inspection, global testing and smooth time-varying coefficients remain required; an early-versus-late contrast is reported below. The earlier independent diagnostic report is `experiments/af_termination_four_cohort_audit_v2/reports/COX_INFERENCE_HARMONIZATION_REPORT.md`.

## Density functional form

A three-degree-of-freedom cubic B-spline for density with linear burden was fit on the same 452 episodes, with cohort strata and a 1e-6 penalty. Partial AIC was 3610.97 for the spline and 3611.62 for the linear density model. The small difference is descriptive and does not demonstrate that the more flexible model generalizes. Relative to median density 0.811, the fitted hazard ratios at the 10th percentile (0.319) and 90th percentile (1.000) were 1.221 and 0.788. These are unadjusted-for-selection point estimates at fixed burden, without confidence intervals. Density has substantial saturation at 1 and common support between density and burden must be examined before interpreting contrasts as clinically plausible.

Code and point estimates are `cox_diagnostics.py` and `COX_SPLINE_EXPLORATORY.csv`. The spline basis is a cubic B-spline, not a restricted cubic spline. No held-out model comparison or uncertainty interval has yet been calculated. The exploratory comparison does not select a final model.

## Exploratory piecewise time interaction

A separate cohort-stratified, two-period Cox model split follow-up at 30 minutes after the six-minute landmark. Each episode contributes an early interval and, if still under observation, a late interval. Density and burden each have a separate late-period interaction. The model includes all 452 density-defined episodes from 106 patients, with 267 early events and 161 late events. The time cut was selected for this exploratory check, not as a confirmed physiological threshold.

For each 0.10 increase in density, the estimated early hazard ratio was 0.948 (95% patient-bootstrap interval 0.882–1.017) and the late hazard ratio was 0.945 (0.878–1.016). The estimated ratio of the late and early density hazard ratios was 0.997 (0.894–1.097). All 200 requested patient-cluster bootstrap fits, resampling within cohort, completed without warnings or recorded failures. These intervals use 200 draws and have limited tail precision. This result is compatible with a range of time variation and does not prove proportional hazards or identify the functional form within either period.

`piecewise_cox.py`, `COX_PIECEWISE_DENSITY.csv`, and `COX_PIECEWISE_FAILURES.csv` provide the implementation and results. A deterministic check verified event allocation at and immediately after the 30-minute split. Because clustering is represented by resampling patients, the Cox time-varying model's point fit itself is not labeled as using a cluster-robust sandwich estimator. A smooth time-varying coefficient, alternative thresholds, and clinical interpretation of the changing baseline hazard remain to be examined.

## Existing independent implementation comparison

The earlier `experiments/af_termination_four_cohort_audit_v2/results/cox_harmonized_inference.csv` compared lifelines with statsmodels PHReg using Efron ties. In the unpenalized cohort-stratified 452-episode model, the density HRs agree to approximately 2e-9 (0.946253872 versus 0.946253874); patient-clustered standard errors were 0.0261621 and 0.0261631. The earlier patient-bootstrap interval was 0.898–0.999 from 1,000 valid replicates. The from-scratch Efron implementation was used only for unstratified fits, not this stratified row. These saved results are useful independent implementation evidence, not a new complete validation of ties, stratified baseline survival or censoring assumptions. The earlier comparison uses no penalty in this row, whereas other reported historical fits use small ridge penalties.

A matched Weibull, log-normal and log-logistic AFT comparison is reported in `SURVIVAL_MODEL_COMPARISON.md`. All three point estimates correspond to longer remaining AF time with higher density, but the latter two bootstrap intervals include no association. The models assume different survival distributions and cohort adjustment from the stratified Cox model; their time ratios are not hazard ratios.
