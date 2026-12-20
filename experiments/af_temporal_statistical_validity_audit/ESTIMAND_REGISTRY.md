# Estimand registry

These estimands are exploratory. They describe distinct populations and questions; a change of endpoint, history window, or eligibility changes the estimand. The original six-minute landmark and six-hour history remain the locked reference.

## A. Density association

**Population.** Observed-onset AF episodes from the Holter cohorts, with six hours of interpretable prior rhythm, duration beyond six minutes, and defined six-hour density. The locked canonical population contains 452 episodes from 106 patients.

**Time origin and outcome.** Follow-up starts six minutes after onset. The baseline event is the first annotated transition from AF to non-AF. Unknown rhythm or recording end before a transition censors the episode. A separate frozen-episode sensitivity requires sustained non-AF, with confirmation completed after the candidate transition. Whole-trajectory resegmentation changes episode selection and historical exposure.

**Exposure and summary.** Six-hour pre-onset density, with AF burden, in a cohort-stratified Cox model. The conditional hazard ratio is per 0.10 higher density and uses patient-clustered standard errors in the original analysis. A hazard ratio is not a marginal risk or a causal effect. Changing adjustment can change a hazard ratio through several mechanisms, including noncollapsibility and selection.

**Interventions and target.** Intervention timing is not fully ascertained, so the outcome is annotated rhythm termination. The target is the observed retrospective monitoring cohorts under the stated eligibility, not all AF or a spontaneous-conversion population.

## B. Incremental prediction

**Population and time.** Ongoing observed-onset episodes that satisfy the selected history and landmark requirements. For the all-episode six-hour analysis, density is structurally undefined in patients with no prior AF. Models encode absence of prior AF separately from a filled density value. The raw-annotation immediate-transition and sustained-termination analyses have different episode counts and must be labeled by source and segmentation.

**Target and comparison.** Predict termination in a stated horizon after the landmark using information available by prediction time. Compare conventional history with the same features plus previous resolved outcomes and, separately, density. Use identical held-out episodes and endpoint definitions for each paired comparison. Report cohort-specific and pooled discrimination and calibration, with an equal-cohort mean separately labeled. Censoring-weighted scores assume a suitable censoring model. Patient-bootstrap intervals of fixed predictions do not include model-refitting uncertainty.

**Interventions and target population.** An observed rhythm transition remains the endpoint when treatment timing cannot be classified. Retrospective leave-one-cohort-out estimates describe transfer between these cohorts; prior analysis and model selection limit claims of untouched external validation.

## C. Dynamic prediction

**Population and origin.** Observed-onset AF episodes still ongoing at elapsed duration a. Prediction begins at a, with history measured only up to that time. The target is the probability of annotated termination by a + tau conditional on being event-free and observed at a. The duration thresholds and prediction horizons must be reported separately. Each patient's episodes and landmarks remain grouped during training and validation.

**Status.** Existing landmark analyses and the temporal eligibility matrix describe portions of this question. Full matched-population, calibrated dynamic prediction and treatment-aware outcome evaluation remain incomplete. This is not a causal intervention estimand.

## D. Prevalent AF at monitoring entry

**Population and origin.** Patients already in AF at the start of usable monitoring, including cases whose onset is masked by an initial unknown interval. Time zero is the start of observed AF, not an assumed episode onset. The target is residual time to an annotated non-AF transition under observation.

**Status.** The source inventory includes AF after unknown rhythm or a gap, but cannot identify all patients whose AF truly began before monitoring. Residual-time modelling has not yet been completed. The target population is the monitored prevalent-AF population; the selection and left truncation needed to relate it to onset cohorts require explicit assumptions.

## Common limitations

The clinical ECG review remains pending. An annotated non-AF transition is not necessarily confirmed sinus rhythm. AF/AFL/AT mapping, segmentation, censoring and a sustained-transition confirmation delay must be attached to each analysis. Treatment timing and unobserved censoring mechanisms may be unavailable and should not be inferred from absent entries.
