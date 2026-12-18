# AF-density longitudinal phenotype program: frozen exploratory plan

**Date:** 2026-12-17  
**Status:** exploratory plan with analyses completed or explicitly gated, reconciled on 2026-12-17 after the investigator directed use of Zenodo and its empirically confirmed AF-label mapping. This does not qualify DENSITY-AF-LONG for confirmatory inference.
**Scope:** reliability across independent windows, monitoring-duration convergence, conditional temporal specificity, incremental training contribution, multiday prognosis, and patient-specific deviation.

## Why this work is needed

AF density summarizes how AF time is arranged within a fixed observation window, conditional on AF burden. It does not encode episode order or direction, and its value can change with window length and placement. Existing reports already show substantial short-window variation and some multiday patterns, but their populations, window overlap, annotation assumptions, and analysis maturity differ. This plan first separates reproducible evidence from results that cannot yet be used.

This is exploratory. Outcomes in the original Holter cohorts and Zenodo have already been examined in prior work. Writing this plan now does not restore outcome blinding or make later analyses confirmatory. Any new outcome-based extension must be reported as retrospective and exploratory.

## Definitions and shared rules

- **Density:** Charitos density calculated from annotated AF intervals inside a fixed calendar-time window. Keep burden, defined as AF duration divided by window duration, alongside density. Density is undefined when burden is 0 or 1; retain those records in flow and report undefined/saturation counts rather than imputing a density.
- **Independent windows:** windows from the same patient must not overlap. Patient is the resampling and validation unit.
- **Zenodo mapping:** use the confirmed `AF_annotation` polarity: 0=non-AF, 1=AF, supported by the all-record viability audit and authorized by the investigator. The analysis timeline uses one-based `QRSindex` at nominal 500 Hz and assigns labels between consecutive QRS indices; NaN labels, NaN ECG overlap, recording edges, and RR intervals over 10 seconds remain unknown. AFL/AT taxonomy, finite noisy non-AF periods, and multiday device clock drift are separate measurement limitations. Report the confirmed mapping and any analysis-relevant limitations clearly.
- **Unknown time:** do not silently classify unknown rhythm as non-AF or AF, bridge an unknown interval, or compress the calendar clock. Complete-coverage windows are the primary reliability analysis. If 95%-coverage windows are used, unknown-as-AF and unknown-as-non-AF are separate imputation sensitivities, not bounds.
- **Patient table:** the investigator-supplied clinical table was reconciled to the authoritative v6 workbook using aggregate-only processing. Its 39 unique numeric IDs map to ECG file stems 001–039 after zero-padding. Aggregate summaries include median age 62 years (IQR 55–67), 24 men and 15 women; no patient-level rows are included in Git. The access and aggregate summaries are logged in `experiments/density_af_long/ACQUISITION_DEVIATION_LOG.md` and `experiments/af_density_longitudinal_phenotype/results/zenodo_baseline_clinical_characteristics_aggregate.csv`. If adjustment is used, disclose prior exposure and use only prespecified covariates supported by the sample.
- **Outcome handling:** freeze definitions and output tables before each new analysis. Prior outcome access means further Zenodo prognosis analyses are retrospective and exploratory, not confirmatory execution of DENSITY-AF-LONG SAP v1.0.

## Experiments

### 1. Independent-window reliability

**Question:** How reproducible is density across non-overlapping windows of 6, 12, 24, 48, and 72 hours, and how does this compare with burden?

**Population and unit:** only cohorts with verified rhythm intervals and enough contiguous recording for the relevant pair of windows. Form disjoint consecutive windows; pair adjacent windows of equal duration. Use one record per patient per comparison or a patient-level model that accounts for repeated pairs. Report the eligible patient and pair counts at every duration. Do not pool episodes as independent observations.

**Measures:** one-way random-effects single-measure ICC(1,1) from one adjacent complete pair per patient, with patient-bootstrap 95% intervals; within-patient SD; raw between-patient variance component; Spearman rank correlation; Bland–Altman mean difference and limits; burden comparators; and density undefined/ceiling fractions. Report results conditional on partial AF burden (0 < burden < 1) and full-cohort density availability separately. If variance is zero or ICC is undefined, report that state directly.

**Status update (2026-12-17):** the mapped Zenodo analysis is complete. The report includes earliest adjacent-pair and all-disjoint-block estimates, complete-coverage results, 95%-coverage point-imputation sensitivities, longest-unknown-gap restrictions, patient-bootstrap intervals, and undefined-density/status flow. Strict Charitos estimates are sparse (18 patients at 6 h, 12 at 12 h, 3 at 24 h, none at 48–72 h); they do not establish reliability. Relaxed estimates vary with unknown-time handling. The earlier 24-hour cross-horizon script remains excluded as reliability evidence.

### 2. Monitoring-duration convergence

**Question:** At what recording duration does a density estimate become stable to window placement, and how large are placement and sampling effects?

**Durations:** 6, 12, 24, 36, 48, 72, 96, 120, and 144 hours. For each duration, compare the density from the first eligible window with the eventual full-record estimate and with estimates from all eligible non-overlapping placements. Also report convergence to the final estimate as a reference, not as biological truth.

**Measures:** absolute error, signed error, rank correlation, fraction within prespecified absolute-error bands (0.05 and 0.10), and density-defined/ceiling rates at each duration. Use patient-cluster bootstrap intervals and show the full patient distribution. Sensitivity analyses vary the start placement and use disjoint windows only. Never claim a universal minimum duration from a selected subset.

**Status update (2026-12-17):** mapped-Zenodo analyses are complete for one-hour-shifted 6–144 h windows, full-record references, explicit coverage/imputation scenarios, start-placement summaries, patient-bootstrap intervals, effective patient counts, and disjoint-window corroboration. No strict full-record density reference was available, and estimates under relaxed coverage depend on unknown-time handling. Longer windows were generally closer to the available full-record summary; this does not establish a clinical minimum duration. The prior V5 denominator question was reconciled: the 12-hour phenotype table includes 165 patients, whereas the paired 12-hour-to-full-record migration table has 163 eligible patients and 59 migrations (36.2%).

### 3. Conditional temporal specificity

**Question:** Does observed AF timing carry information beyond burden and episode-count/duration composition, and is any remaining signal associated with later AF persistence?

**Null construction:** within each patient-window, generate surrogates that preserve total AF burden, episode count, and the observed episode-duration multiset while varying placement/order under a frozen feasible randomization scheme. Enforce non-overlap, window boundaries, and any required minimum interepisode gap; report infeasible windows. The density score is observed density minus the surrogate mean, standardized by the surrogate SD only when that SD is nonzero. A zero-SD null is a reported non-estimable case.

**Outcomes:** first test whether density differs from its patient-specific constrained null. Separately test association with a later persistence endpoint, adjusting at minimum for burden, episode count/duration composition, landmark rhythm, and elapsed current-state duration. Use patient-level splits/resampling and report cohort-specific estimates before any combined estimate. This is an exploratory association, not evidence of mechanism or causal effect.

**Status update (2026-12-17):** a six-hour pre-onset analysis used only fully observed mapped histories and defined persistence as the next annotated AF episode duration through its observed non-AF termination. The surrogate generator preserved burden, duration multiset, episode count, and observation time; separate constraints preserved the left-edge state and the immediately preceding AF episode/recovery interval. Three synthetic preservation tests pass. The analysis included 494 histories from 11 patients. Observed density exceeded the declared surrogate expectation under primary and restrictive gap-placement rules (primary patient-mean standardized score 1.62, 95% patient-bootstrap interval 0.86–2.48; 9/11 patients positive). Adding density or surrogate z-score did not improve patient-grouped validation error, with wide patient-bootstrap intervals. This surrogate comparison is not a permutation test and does not establish generalizable prognostic information. Flexible-burden and density-by-burden interaction sensitivities were also run: adding density or surrogate interactions did not improve patient-macro CV RMSE over the flexible-burden model. Treat this as sparse exploratory evidence, not a validation.

### 4. Incremental Zenodo training contribution

**Question:** Does adding the Zenodo cohort to model training improve performance on the original cohort-held-out test patients?

**Design:** compare an unchanged baseline training set/model with the same model plus Zenodo training records. Keep original held-out cohorts, preprocessing, patient-grouped folds, tuning budget, seeds, training steps, and evaluation rows identical. No Zenodo record may enter test folds. Report paired patient-level change in the prespecified metric, calibration, and uncertainty; separately report performance by held-out cohort.

**Status update (2026-12-17):** existing cross-cohort artifacts were paired on identical held-out original-cohort rows, and a 100-draw patient-cluster refit bootstrap was run for M03_RegDiscreteLogit across all six feature arms. The no-Zenodo training condition used the two other original cohorts; the augmented condition added Zenodo. AUROC and Brier changes were not consistently precise across cohorts. Other model families have matched aggregate point estimates only; refit uncertainty is limited to M03. Added sample size and cohort composition are not separated.

### 5. Multiday prognosis

**Question:** Does early AF density add prognostic information for later burden or persistence?

**Protocol inheritance:** only after DENSITY-AF-LONG qualification and approval, preserve the frozen history window [0,48 h), future outcome window [48,96 h), one patient-level landmark, complete known-rhythm rule, density definition, model, support gates, and stopping rules in the existing SAP and amendment. No moving landmarks, rolling windows, post hoc threshold changes, or alternate horizons to rescue a negative/infeasible result.

**Status:** an outcome-blind fixed-window feasibility analysis using the mapped Zenodo timeline found no strict complete-coverage eligible patients. The two 95%-coverage scenarios yielded 21 and 32 eligible patients, each with only one landmark-AF patient, failing the planned support gate. No outcome model was fit. Any future result must disclose prior outcome access and remain nonconfirmatory while qualification and independent review are incomplete.

### 6. Patient-specific deviations

**Exploratory lagged-outcome addendum (definitions frozen before running this analysis):** retain the initial `[0,48 h)` density as the fixed personal reference. Use nonoverlapping 24-hour predictor windows beginning at 48 h, followed immediately by a separate 24-hour outcome window. A pair is eligible only when the baseline density is defined and both 24-hour windows meet the scenario coverage rule; run strict complete coverage and two separate 95%-coverage point-imputation sensitivities (unknown→non-AF and unknown→AF). The predictor is recent density minus baseline density, with recent-window burden included as a covariate. Outcomes are next-window imputed AF burden, observed-known-time AF fraction, directly observed non-AF→AF and AF→non-AF transition rates per known state-hour, and longest fully observed AF run bounded by known non-AF on both sides. Also report how many patients and windows contain a fully observed run of at least 6 h; treat this sparse threshold count as descriptive rather than fitting a separate association. Do not infer transitions across unknown intervals or treat boundary-censored runs as complete. Estimate within-patient associations with patient fixed effects and equal patient weighting; resample patients as clusters for uncertainty. Separately estimate whether the association changes with baseline 24-hour disagreement, treated only as a noisy reliability proxy. Report support and non-estimable outcomes for every scenario; no clinical threshold, causal claim, or confirmatory inference.


**Question:** Which patients show a stable deviation from their own expected AF timing pattern?

**Design:** estimate each patient's reference density from a sufficiently long, qualified baseline; compare later non-overlapping windows with a frozen within-patient predictive/reference distribution that propagates baseline uncertainty. Define deviation thresholds using synthetic calibration or an independently approved external reference before evaluation. Report how many patients have enough windows, intervals, and burden variation; separate mathematical undefinedness from biological change.

**Status update (2026-12-17):** a descriptive comparison fixed each patient's first 48 hours as baseline and examined later disjoint 24- and 48-hour windows. There were no strict complete-coverage defined baselines; relaxed-coverage baseline support was 22 patients under unknown→non-AF and 34 under unknown→AF. A secondary check compared the two disjoint 24-hour baseline densities and their disagreement with later density deviations. Only 9–21 patients contributed, with wide intervals and no clear association. Baseline error is not fully propagated. A separately frozen exploratory lagged analysis used nonoverlapping 24-hour recent-density and outcome windows after the first-48-hour baseline. It found assumption-sensitive associations with next-window burden and completed-episode duration; initiation intervals included zero, termination rates had sparse observed AF exposure, and baseline-disagreement interactions were imprecise. No threshold or confirmatory inference is supported. See `PERSONALIZED_DENSITY_OUTCOME_ASSOCIATION_REPORT.md`.

## Order, stopping, and deliverables

1. **Completed:** audit prior experiments and cohort overlap; label results by cohort, window, coverage rule, validation type, and authorization status. The 12-hour cohort distribution and 12-hour-to-full migration matrix use different denominators, now reconciled in `PRIOR_EXPERIMENT_OVERLAP.md`.
2. **Completed:** run independent-window reliability and monitoring-duration convergence on the mapped Zenodo timeline, preserving unknown intervals and reporting explicit coverage sensitivities.
3. **Completed:** freeze the surrogate generator and run independent synthetic preservation checks before evaluating the outcome relation; three tests pass.
4. **Completed with limits:** run conditional specificity and incremental training with patient grouping. Both are retrospective/exploratory. The future-burden association remains unfit because the fixed-window support gate failed; confirmatory DENSITY-AF-LONG remains subject to its qualification, review, and approval gates.
5. **Completed with limits:** compare fixed baseline and later disjoint windows, then run the separately frozen exploratory lagged deviation analyses with patient-cluster uncertainty. Report the strict-support failure, imputation-sensitive estimates, sparse termination exposure, and inconclusive reliability moderation. No deviation threshold or confirmatory prognostic claim is supported.

Required reports: `PRIOR_EXPERIMENT_OVERLAP.md`, `MULTIDAY_DENSITY_RELIABILITY_REPORT.md`, `MONITORING_DURATION_CONVERGENCE_REPORT.md`, `CONDITIONAL_DENSITY_SPECIFICITY_REPORT.md`, `ZENODO_INCREMENTAL_CONTRIBUTION_REPORT.md`, `LONGITUDINAL_DENSITY_PHENOTYPE_REPORT.md`, `PERSONALIZED_DENSITY_OUTCOME_ASSOCIATION_REPORT.md`, and `AF_DENSITY_MASTER_EVIDENCE_MATRIX.md`. An exploratory `FUTURE_RHYTHM_DYNAMICS_FEASIBILITY_REPORT.md` may use the mapped Zenodo timeline, but must not be presented as confirmatory DENSITY-AF-LONG evidence before qualification and independent review. Every report must distinguish existing evidence, new verified results, and unrun/gated work.

## Success criteria

- Every requested experiment is mapped to an estimand, input cohort, validity gate, and explicit status.
- No patient rows or unqualified Zenodo result is represented as validated evidence.
- Reliability and convergence claims identify duration, patient denominator, window overlap, coverage rule, and uncertainty.
- Any new analysis is traceable to a frozen definition and source manifest; otherwise it remains a plan.
- The final synthesis states plainly what AF density measures, how reproducible it is, whether it adds temporal information, and whether longitudinal prognostic relevance is established.

## Final code and estimand audit addendum (2026-12-18)

This addendum was frozen before rerunning the flagged code and the supplementary contrasts. It corrects implementation/interpretation issues identified in review; it does not open the gated fixed-window outcome analysis.

1. **Conditional-surrogate episode boundary:** define a target AF episode as uncensored only when the immediately following sorted source interval begins at its offset within 1 microsecond and is annotated non-AF. Do not use approximate floating-point equality with a nonzero relative tolerance. Compare corrected eligibility and target-event keys with the previously saved private v1 rows. Preserve v1 aggregate outputs; write corrected private rows and aggregate outputs as v2.
2. **Lagged fixed-effects estimand:** use recent 24-hour density as the exposure and center it within patient. The first-48-hour density remains an eligibility/reference descriptor, while its subtraction from each recent value is retained descriptively. Numerically compare coefficients from recent density and recent-minus-baseline parameterizations on the same eligible patient windows, with and without the baseline-disagreement interaction. Report the estimand as within-patient recent-density association, not added value from personalization. Preserve prior outputs and write corrected outputs as v2.
3. **Matched unknown-rhythm imputation:** for nonoverlapping 6-, 12-, 24-, 48-, and 72-hour windows, compare unknown→AF with unknown→non-AF on the exact same patient/window keys where both rules pass ≥95% coverage and Charitos density is defined. Report each scenario's eligible windows and patients, common and scenario-only eligibility, then paired density changes among matched windows. Show complete-known and partial-unknown windows separately; obtain intervals by resampling patients, with equal patient weight.
4. **Density-specific Zenodo increment:** use existing paired patient-cluster bootstrap refits for M03 conventional history arms A3 (without density) and A4 (with density). For each held-out original cohort and bootstrap draw calculate `(A4 with Zenodo - A3 with Zenodo) - (A4 without Zenodo - A3 without Zenodo)`. Require all four metrics from the same draw; report paired-draw count and percentile interval. Do not rerun models or pool cohorts into a single estimate.
5. **Historical artifact handling:** retain prior committed results and reports as the v1 baseline. Record every corrected report/output and its v1 reference in a dated correction log; do not describe refreshed checksums as proof that historical experiment directories were unchanged. Refresh the current evidence matrix only after the new aggregate outputs are verified. Keep the 0–48 h to 48–96 h analysis unfit because its support gate failed.

**Audit results (2026-12-18; exploratory, retrospective):**

- The explicit immediate-successor rule added 34 qualifying target histories that v1 had omitted; each old first approximate match was an earlier AF interval, while the immediate adjacent interval was non-AF. The corrected surrogate analysis includes 528 histories from 11 patients. Its primary mean patient-level standardized score was 1.687 (95% patient-bootstrap interval 0.951–2.465; 9/11 patient means positive). The density-added patient-grouped RMSE change was +0.009 (95% interval -0.055 to +0.079); cubic burden sensitivity results changed and no longer showed the prior v1 reduction.
- Fixed-effects coefficients using recent density and recent-minus-baseline density agreed within 2.5×10⁻¹⁴ on all 20 estimable current-data parameterizations. The corrected estimand is within-patient recent density; it does not estimate added value of personalization.
- Under matched 95%-coverage disjoint windows, unknown→AF versus unknown→non-AF eligibility and density differed materially. Partial-unknown patient-weighted density differences ranged from -0.111 to -0.130 over 24–72 h; complete-known windows had zero difference. Eligibility remains scenario-specific.
- The existing 100-draw M03 refits gave density-specific Zenodo AUROC difference-in-differences of +0.009 (IRIDIA), +0.006 (LTAFDB), and +0.006 (SHDB); every percentile interval crossed zero.
- The fixed [0,48 h)→[48,96 h) outcome model remains unfit. No endpoint or landmark was changed to seek additional support.
- The reconciled annotated cohort is 349 recordings from 329 patients (IRIDIA-AF 167/152, SHDB-AF 98/93, LTAFDB 84/84; 10,981.8 h). The earlier 379-record/358-patient V5 executive-summary counts were corrected; the all-source inventory and analysis cohort are now distinguished.
- Study B manuscript draft and six aggregate-only figures are prepared in `experiments/af_density_continuity_v5/reports/AF_DENSITY_MEASUREMENT_MANUSCRIPT_DRAFT.md` and `experiments/af_density_longitudinal_phenotype/figures/`. Study A, the HRS abstract, remains separate.
- AF polarity is recorded as confirmed (`AF_annotation`: 0=non-AF, 1=AF); current analysis language no longer presents it as unresolved. Historical edits and current digests are documented separately in the correction log and version ledger.
