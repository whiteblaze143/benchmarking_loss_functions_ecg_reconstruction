# AF-density longitudinal phenotype program: frozen exploratory plan

**Date:** 2026-12-17  
**Status:** design freeze for proposed retrospective extensions; not a registered confirmatory protocol and not approval to access gated Zenodo patient-level data.  
**Scope:** reliability across independent windows, monitoring-duration convergence, conditional temporal specificity, incremental training contribution, multiday prognosis, and patient-specific deviation.

## Why this work is needed

AF density summarizes how AF time is arranged within a fixed observation window, conditional on AF burden. It does not encode episode order or direction, and its value can change with window length and placement. Existing reports already show substantial short-window variation and some multiday patterns, but their populations, window overlap, annotation assumptions, and analysis maturity differ. This plan first separates reproducible evidence from results that cannot yet be used.

This is exploratory. The original Holter cohort outcomes have been examined repeatedly. Writing this plan now does not restore outcome blinding or make later analyses confirmatory. Any new outcome-based extension must be reported as retrospective and exploratory.

## Definitions and shared rules

- **Density:** Charitos density calculated from annotated AF intervals inside a fixed calendar-time window. Keep burden, defined as AF duration divided by window duration, alongside density. Density is undefined when burden is 0 or 1; retain those records in flow and report undefined/saturation counts rather than imputing a density.
- **Independent windows:** windows from the same patient must not overlap. Patient is the resampling and validation unit.
- **Unknown time:** never classify unknown rhythm as non-AF, bridge an unknown interval, or compress the calendar clock. Primary analyses require complete verified rhythm coverage. Any coverage-tolerant estimate is a separately named sensitivity.
- **Patient table:** a subject-level clinical-characteristics table was supplied and read on 2026-12-17. This exposure is logged in `experiments/density_af_long/ACQUISITION_DEVIATION_LOG.md`. Its row-level values have not been analyzed for this program. If Zenodo analysis is later authorized, reconcile it to the authoritative v6 workbook and use age/sex/clinical characteristics only under an approved covariate plan; do not silently merge identifiers or treat the supplied table as independently verified.
- **No new outcome search:** freeze definitions and output tables before any newly approved outcome analysis. No new inspection, eligibility derivation, density summaries, or model fitting on Zenodo is permitted under this document.

## Experiments

### 1. Independent-window reliability

**Question:** How reproducible is density across non-overlapping windows of 6, 12, 24, 48, and 72 hours, and how does this compare with burden?

**Population and unit:** only cohorts with verified rhythm intervals and enough contiguous recording for the relevant pair of windows. Form disjoint consecutive windows; pair adjacent windows of equal duration. Use one record per patient per comparison or a patient-level model that accounts for repeated pairs. Report the eligible patient and pair counts at every duration. Do not pool episodes as independent observations.

**Measures:** two-way absolute-agreement single-measure ICC with patient-cluster bootstrap 95% intervals; within-patient SD; between-patient variance; Spearman rank correlation; Bland–Altman mean difference and limits; burden comparators; and density undefined/ceiling fractions. Report results conditional on partial AF burden (0 < burden < 1) and full-cohort density availability separately. If variance is zero or ICC is undefined, report that state directly.

**Status:** existing independent-window results cover 1, 3, 6, and 12 hours only. The reported density ICCs at 6 and 12 hours were 0.000 and 0.0489, with wide intervals; they do not estimate 24–72-hour reliability. Recompute 6/12 hours from a verified source before reusing these estimates. Longer horizons require an authorized, annotation-verified longitudinal source.

### 2. Monitoring-duration convergence

**Question:** At what recording duration does a density estimate become stable to window placement, and how large are placement and sampling effects?

**Durations:** 6, 12, 24, 36, 48, 72, 96, 120, and 144 hours. For each duration, compare the density from the first eligible window with the eventual full-record estimate and with estimates from all eligible non-overlapping placements. Also report convergence to the final estimate as a reference, not as biological truth.

**Measures:** absolute error, signed error, rank correlation, fraction within prespecified absolute-error bands (0.05 and 0.10), and density-defined/ceiling rates at each duration. Use patient-cluster bootstrap intervals and show the full patient distribution. Sensitivity analyses vary the start placement and use disjoint windows only. Never claim a universal minimum duration from a selected subset.

**Status:** older exploratory work reports 36.2% horizon migration and short-horizon instability. Existing multiday summaries include Zenodo-dependent/provisional data and are not qualified for a clean convergence claim. A reanalysis must use verified labels and identify each duration's patient denominator.

### 3. Conditional temporal specificity

**Question:** Does observed AF timing carry information beyond burden and episode-count/duration composition, and is any remaining signal associated with later AF persistence?

**Null construction:** within each patient-window, generate surrogates that preserve total AF burden, episode count, and the observed episode-duration multiset while varying placement/order under a frozen feasible randomization scheme. Enforce non-overlap, window boundaries, and any required minimum interepisode gap; report infeasible windows. The density score is observed density minus the surrogate mean, standardized by the surrogate SD only when that SD is nonzero. A zero-SD null is a reported non-estimable case.

**Outcomes:** first test whether density differs from its patient-specific constrained null. Separately test association with a later persistence endpoint, adjusting at minimum for burden, episode count/duration composition, landmark rhythm, and elapsed current-state duration. Use patient-level splits/resampling and report cohort-specific estimates before any combined estimate. This is an exploratory association, not evidence of mechanism or causal effect.

**Status:** related prior work examined neighborhood structure, duration classes, and clinical phenotypes, but does not implement this exact constrained surrogate. The outcome analysis is retrospective because outcomes have previously been viewed. Do not use Zenodo outcomes under its current gate.

### 4. Incremental Zenodo training contribution

**Question:** Does adding the Zenodo cohort to model training improve performance on the original cohort-held-out test patients?

**Design:** compare an unchanged baseline training set/model with the same model plus Zenodo training records. Keep original held-out cohorts, preprocessing, patient-grouped folds, tuning budget, seeds, training steps, and evaluation rows identical. No Zenodo record may enter test folds. Report paired patient-level change in the prespecified metric, calibration, and uncertainty; separately report performance by held-out cohort.

**Gate:** blocked. The v6 annotation code/interval semantics remain unresolved, source adapter rejects real-record conversion, and synthetic qualification, independent review, and investigator sign-off are incomplete. Existing Zenodo-trained results are provisional and cannot be treated as evidence for this experiment. Do not open/analyze patient-level Zenodo data for this plan.

### 5. Multiday prognosis

**Question:** Does early AF density add prognostic information for later burden or persistence?

**Protocol inheritance:** only after DENSITY-AF-LONG qualification and approval, preserve the frozen history window [0,48 h), future outcome window [48,96 h), one patient-level landmark, complete known-rhythm rule, density definition, model, support gates, and stopping rules in the existing SAP and amendment. No moving landmarks, rolling windows, post hoc threshold changes, or alternate horizons to rescue a negative/infeasible result.

**Gate:** blocked under the existing DENSITY-AF-LONG approval requirements. The supplied clinical table is exposure that must be disclosed; it does not satisfy any gate. Do not create outcome summaries or new eligibility counts before approval.

### 6. Patient-specific deviations

**Question:** Which patients show a stable deviation from their own expected AF timing pattern?

**Design:** estimate each patient's reference density from a sufficiently long, qualified baseline; compare later non-overlapping windows with a frozen within-patient predictive/reference distribution that propagates baseline uncertainty. Define deviation thresholds using synthetic calibration or an independently approved external reference before evaluation. Report how many patients have enough windows, intervals, and burden variation; separate mathematical undefinedness from biological change.

**Gate:** no patient-level thresholding or clinical interpretation until Experiments 1–2 establish measurement error and a qualified longitudinal dataset is available. No classifier, alert, or patient-specific clinical claim is proposed here.

## Order, stopping, and deliverables

1. Audit prior experiments and cohort overlap; label every result by cohort, window, coverage rule, validation type, and authorization status.
2. Reproduce existing non-Zenodo 6/12-hour reliability and duration summaries from source manifests and scripts; do not use Zenodo patient-level content.
3. Freeze the surrogate generator and simulation checks before any outcome relation is tested.
4. Run only analyses with verified inputs and sufficient denominators. Report infeasibility as a result; do not substitute a different estimand.
5. Keep the Zenodo training, multiday outcome, and patient-specific extensions blocked until written gates are satisfied.

Required reports: `PRIOR_EXPERIMENT_OVERLAP.md`, `MULTIDAY_DENSITY_RELIABILITY_REPORT.md`, `MONITORING_DURATION_CONVERGENCE_REPORT.md`, `CONDITIONAL_DENSITY_SPECIFICITY_REPORT.md`, `ZENODO_INCREMENTAL_CONTRIBUTION_REPORT.md`, `LONGITUDINAL_DENSITY_PHENOTYPE_REPORT.md`, and `AF_DENSITY_MASTER_EVIDENCE_MATRIX.md`. `FUTURE_RHYTHM_DYNAMICS_REPORT.md` is deferred until the DENSITY-AF-LONG gate is approved. Every report must distinguish existing evidence, new verified results, and unrun/gated work.

## Success criteria

- Every requested experiment is mapped to an estimand, input cohort, validity gate, and explicit status.
- No patient rows or unqualified Zenodo result is represented as validated evidence.
- Reliability and convergence claims identify duration, patient denominator, window overlap, coverage rule, and uncertainty.
- Any new analysis is traceable to a frozen definition and source manifest; otherwise it remains a plan.
- The final synthesis states plainly what AF density measures, how reproducible it is, whether it adds temporal information, and whether longitudinal prognostic relevance is established.
