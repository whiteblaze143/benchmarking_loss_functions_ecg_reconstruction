# AF density and episode termination

[Ambulatory Experiment](#ambulatory-experiment) · [ICU Experiment](#icu-experiment)

## Research question

Does the temporal concentration of prior atrial fibrillation (AF) tell us when the next AF episode will end, beyond how much AF occurred and what the recent episode history looks like?

We first tested that question using annotated ambulatory ECG from IRIDIA-AF, LTAFDB, and SHDB. The primary analysis included 3,055 episodes from 134 patients. Higher pre-onset density was associated with slightly faster termination in the fully adjusted model. That estimate weakened when a small group of high-contributing patients was excluded. Held-out one-hour prediction showed little evidence of a reproducible gain from density.

We are extending the study to continuous ICU ECG from MIMIC-III. Here we must first establish that detectors recover usable rhythm histories and credible episode endings. In the completed original ICU pilot, two decoding choices gave nearly the same total AF time but counted 133 versus 45 apparent endings on identical six-hour windows. The ICU pre-onset association has yet to be estimated.

## Definitions used throughout

- **AF run** means a contiguous interval labeled AF under the specified annotation or detector rules. Onset is its beginning and offset is its ending. An offset followed by known non-AF can be observed even when the succeeding rhythm is an arrhythmia. Documented conversion to sinus rhythm is a narrower outcome.
- **Burden** is the fraction of observed time classified as AF. In a fully observed six-hour window with one hour in AF, burden is 1/6. **Density** describes the placement of that hour. One uninterrupted hour gives density 1. Six ten-minute runs distributed across the window can give a lower value.
- **Unknown rhythm** includes gaps and times for which the source or detector supplies insufficient information. An apparent ending at loss of observation is right-censored when onset was observed. An AF run already underway when observation starts lacks a known onset and cannot supply a time from onset to termination.
- **Density eligibility** requires a fully observed window containing both AF and non-AF. Continuous AF and zero AF each have a meaningful burden and undefined density. A descriptive burden computed over available time during a partially observed window has a different denominator from burden on a complete window.

For a physical window of duration $T$, let $A$ denote AF seconds and $L(x)$ the shortest elapsed interval containing $x$ AF seconds. The implemented Charitos calculation is

$$
D = \frac{2}{1-A/T}\frac{1}{A}\int_0^A \left|\frac{L(x)}{T}-\frac{x}{A}\right|dx.
$$

The implementation enumerates consecutive blocks of AF runs. Each candidate supplies its total AF time and the intervening gap time. Between consecutive values of candidate AF time, the minimum eligible gap is fixed and the absolute linear integrand can be integrated analytically. The calculation uses physical time. Missing portions must be handled before calling it. See [ambulatory density implementation](../density_fast.py), [ICU density integrator](../../af_density/metrics.py), and [numerical validation](../quality_control/density_validation_report.md).

## Ambulatory Experiment

[Heart Rhythm submission brief, abstract and figure legends](AMBULATORY_HEART_RHYTHM_SUBMISSION.md)

### Abstract

**Background.** AF density summarizes how AF time clusters within a recording window. We tested whether density measured before onset adds information about when the next episode ends beyond available rhythm history.

**Methods.** We studied annotated ECG from IRIDIA-AF, LTAFDB and SHDB. We calculated density over the six hours before each eligible onset and modeled time to observed AF offset with cohort-stratified Cox regression and patient-clustered uncertainty. We compared one-hour prediction with and without density using patient-held-out and cohort-held-out evaluation.

**Results.** Among 3,055 episodes from 134 patients, 3,029 offsets were observed and 26 episodes were right-censored. The fully adjusted hazard ratio per 0.10 higher density was 1.07 (95% CI 1.02–1.12). After excluding nine patients who contributed 37.9% of episodes, it was 1.03 (0.98–1.08). The patient-held-out one-hour AUC increment was 0.008 (95% paired interval −0.004 to +0.021). Every cohort-held-out refit interval for incremental AUC included zero.

**Conclusion.** Pre-onset density showed a modest, model-dependent association with annotation-defined AF termination. The incremental prognostic value of density remains uncertain.

### Takeaways

- **Density describes the pattern of prior AF.** In six-hour windows, near-maximal density was common even when AF occurred in multiple runs.
- **The termination result depends on adjustment and who contributes the episodes.** The signal was clearest in the first six minutes and weakened after removing high-contributing patients.
- **Prediction remains uncertain.** Neither the patient-held-out result nor the cohort-held-out refits establishes a gain beyond ordinary AF history.

### Figure · Association and prediction

![Change in one-hour AUC after adding AF density in held-out patients and cohorts.](../figures/ambulatory_summary.png)

**Figure 1.** Change in one-hour AUC after adding density to burden, prior episode count, and recency. Bars show paired 95% confidence intervals. [Vector PDF](../figures/ambulatory_summary.pdf) · [Figure code](../figure_ambulatory_summary.py) · [Patient holdout](../tables/patient_grouped_validation.csv) · [Cohort holdouts](../tables/external_refit_bootstrap_one_hour.csv)


### Cohorts and analysis population

Inputs came from the frozen ENTRENCH-AF run `run_20261128T042010Z_cc84d8b0`. The pipeline retains recording and patient identifiers, observed rhythm intervals and AF runs. The primary definition uses harmonized G0 spans, which apply short-gap merging and short-run rules. Sensitivities use original source intervals and a non-sinus continuity definition. These alternatives can change both the calculated density and what counts as an endpoint. See [input audit](../source_audit.py), [input hashes](../quality_control/input_hashes.json), and [annotation definitions](../quality_control/annotation_definition_report.md).

| Cohort | Source recordings | Source patients | Patients in primary analysis | Eligible episodes | Observed offsets | Censored |
|---|---:|---:|---:|---:|---:|---:|
| IRIDIA-AF | 167 | 152 | 44 | 140 | 133 | 7 |
| LTAFDB | 84 | 84 | 48 | 2,364 | 2,345 | 19 |
| SHDB | 98 | 93 | 42 | 551 | 551 | 0 |
| Total | 349 | 329 | 134 | 3,055 | 3,029 | 26 |

The inventory contains 4,337 episodes with known onset. At the 1-, 3-, 6-, and 12-hour lookbacks, respectively, 3,593, 3,514, 3,055, and 1,936 episodes had defined density. LTAFDB contributes 77.4% of the six-hour analysis episodes. Repeated episodes from one patient are not independent patients. See [dataset inventory](../tables/dataset_inventory.csv) and [eligibility by cohort and lookback](../tables/onset_support.csv).

### From annotations to statistical estimates

1. Construct patient-linked AF and known-rhythm intervals on the recording clock. Characterize density in fixed windows and record burden, runs, longest run, missing time and observed offsets. The fixed-window rate is observed offsets per AF hour from the same window. It describes the history on which density was measured.
2. For an observed index onset at time $t$, clip prior runs to $[t-6\text{ h},t)$. Calculate density, burden, prior run count, time since the previous AF episode, and longest-run share. The index episode contributes no time to this window. Eligibility is checked before fitting models.
3. Follow from $t$ to the first observed AF offset. Censor at unavailable observation or recording end. In the documented-sinus sensitivity, use LTAFDB and SHDB labels for sinus or sinus bradycardia. IRIDIA's generic non-AF labels do not establish conversion to sinus.
4. Fit cohort-stratified Cox models with patient-clustered uncertainty. Compare covariate sets on the same eligible episodes. Scale density so the hazard ratio refers to a 0.10 increase. Check episode concentration, time dependence, and results among episodes persisting to six minutes.
5. At fixed landmarks, distinguish pre-onset density from recent density that includes part of the ongoing episode. For prediction, compare ordinary AF history against history plus density using patient-held-out evaluation and leave-one-cohort-out analysis. External horizon models use inverse probability of censoring weights. The one-hour paired bootstrap resamples patients in training and test cohorts, refits both models and re-estimates weights in each of 1,000 draws.

Code and outputs are indexed in [the executed experiment report](FINAL_TECHNICAL_REPORT.md). Key entry points are [characterization](../characterization.py), [eligibility](../eligibility_details.py), [Cox models](../temporal_models.py), [influence analysis](../patient_influence.py), [landmarks](../fixed_horizon_models.py), and [external refit bootstrap](../external_refit.py).

### Observed results

- **Same-window characterization.** Among 1,641 six-hour windows, 448 had defined density. Of those, 306 (68.3%) scored at least 0.99, including 46 with several runs. The other windows had zero AF (638), continuous AF (206), or unknown rhythm (349). In windows with defined density, the crude rates above and below the 0.99 cutoff were 0.54 and 7.48 offsets per AF hour, respectively. An association within the same window is partly built into how the runs define both measurements. See [density distribution](E01_density_characterization.md) and [same-window rates](E02_density_and_termination_characterization.md).

| Six-hour pre-onset Cox model | HR per 0.10 higher density (95% CI) |
|---|---:|
| Density alone | 1.01 (0.95–1.07) |
| Adjusted for burden | 0.96 (0.91–1.01) |
| Adjusted for burden, prior run count and recency | 1.07 (1.02–1.12) |
| Same adjustment after excluding nine high-contributing patients | 1.03 (0.98–1.08) |

The nine patients contributed 1,158 episodes (37.9%). Including longest-run share reduced the fully adjusted HR to 1.05. The estimate in the first six minutes was 1.08 (1.02–1.14), compared with 1.02 (0.94–1.11) during minutes 6–30 among episodes still ongoing at six minutes. At a 30-minute landmark, the adjusted next-hour termination odds ratio was 0.99 (0.85–1.15) for pre-onset density and 0.89 (0.77–1.02) for recent density. These exposures use different eligible samples. See [Cox coefficients](../tables/termination_survival_models.csv), [patient influence](../tables/onset_patient_influence.csv), [duration intervals](../tables/density_effect_by_elapsed_duration.csv), and [landmark fits](../tables/fixed_horizon_models.csv).

| Held-out one-hour evaluation | AUC change after adding density (95% interval) |
|---|---:|
| Patients held out within the pooled analysis | +0.008 (−0.004 to +0.021) |
| IRIDIA-AF held out | +0.018 (−0.020 to +0.066) |
| LTAFDB held out | +0.019 (−0.019 to +0.050) |
| SHDB held out | −0.006 (−0.060 to +0.028) |

The baseline uses burden, run count and recency. Adding longest-run share to the baseline reduced the point-estimate gains to approximately zero in IRIDIA and LTAFDB and −0.051 in SHDB. All refit intervals included zero. The separate six-minute recurrence analysis showed an odds ratio of 0.90 with density alone and cohort adjustment, versus 1.20 after adding burden, run count and duration of the terminated episode. Both the direction change in recurrence and the concentration of termination events limit the clinical interpretation. See [prediction and refit results](E03_preceding_density_and_termination.md), [stronger baseline](../tables/external_refit_longest_one_hour.csv), and [recurrence](E05_density_and_reinitiation.md).

### Implementation appendix · Ambulatory eligibility and exceptions

| Step or exception | Implemented handling |
|---|---|
| Record linkage and interval integrity | Use the cohort and recording ID to find exactly one record manifest entry. Prefix patient IDs with the cohort when grouping repeated episodes. The extractor asserts that canonical rhythm intervals tile the record from zero to its end and that ordered AF runs do not overlap beyond a tolerance of 1 microsecond. Integrity failures stop extraction. |
| Harmonizing a brief interruption | In the primary upstream G0 spans, a known non-AF interruption with fewer than five beats can be merged when source beat annotations support the count. Runs with fewer than five beats are dropped when source beats are available. Missing beat annotations do not trigger conversion from seconds to an estimated beat count. IRIDIA therefore retains exact source intervals when beat counts are unavailable. Merged span seconds contribute to the primary burden numerator. Source-annotation and non-sinus-continuity sensitivity analyses change the rhythm definition explicitly. |
| Fixed descriptive windows | The full-record window uses the record duration. The 3-, 6-, and 12-hour analyses tile from time zero with successive full windows. The 1-, 24-, and 48-hour analyses use the first window when the record is long enough. The implementation allows a 1-microsecond tolerance in the record-length check and clips the right endpoint to the record end. AF seconds are clipped to the window before density or burden is calculated. |
| Onset unavailable | Runs flagged as boundary-censored at onset remain in inventory and descriptive rhythm histories. They do not enter the onset-based risk set. Of 4,425 ledger runs, 4,337 have known onset. |
| History extends before recording start | The onset row receives `insufficient_history`. No shorter window is substituted. A landmark exposure whose anchor is earlier than six hours into the recording produces no exposure row. |
| Unknown inside an otherwise long enough window | The overlap duration with all unknown intervals is summed. More than 1 microsecond gives `insufficient_known_rhythm` and missing density. The descriptive physical-window burden calculation stores AF time divided by elapsed window length and also stores an upper assignment that counts unknown time as AF. These two assignments do not impute the primary analysis exposure. |
| All AF or zero AF | AF time at most 1 microsecond produces `zero_af_burden`. Remaining non-AF time at most 1 microsecond produces `continuous_af`. Both have undefined density. Recency and longest-run share are missing when there is no previous AF. A gap median is undefined when there is no pair of runs. |
| AF ends at recording boundary or next rhythm is unknown | Follow-up contributes elapsed observed episode duration with the event flag false. For the strict sinus endpoint, only specified sinus labels are treated as events. Other observed exits are competing events censored in the cause-specific model. |
| Exact endpoint vs censoring at a fixed horizon | The one-hour prediction scripts count an observed offset at or before 3,600 seconds as an event and require duration strictly greater than 3,600 seconds for a control. A censored episode exactly at 3,600 seconds therefore has unknown status under that implementation. Internal validation excludes rows without an evaluable binary outcome. External validation assigns those rows weight zero and uses cohort-specific censoring survival for the other rows. |
| Landmark and recurrence exceptions | A landmark is included only while AF remains ongoing, so an episode ending exactly at the landmark is excluded. Recent density can contain the ongoing episode. Pre-onset density is anchored before it. Recurrence follow-up stops at the next onset, first unknown interval, or recording end, whichever is earliest. A next onset at the start of unknown time is not counted as recurrence. The six-minute binary recurrence regression requires a known recurrence by 360 seconds or follow-up of at least 360 seconds. |
| Model fitting and skipped results | Nested Cox models share the same rows after dropping missing density, burden, log count and log recency. The primary script requires at least 50 patients, at least 50 events, at least 20 patients with density below 0.99 and overlap in burden ranges above and below that cutoff. Low-support samples are recorded without a fit. Cox ties use Efron handling and uncertainty clusters by patient. A linear algebra or value error in a covariate model becomes a status row. External horizon models skip insufficient event/control support, nonconverged fits and nonfinite predictions. In the refit bootstrap, failed draws do not contribute to percentiles, and an interval requires at least 900 finite draws out of 1,000. |
| Clinical variables and repeated patients | No clinical covariates were imputed for the common model. The local metadata inventory identifies available fields by cohort. Repeated episodes stay in the same patient fold and in the same patient block during resampling. The LTAFDB influence analysis additionally quantifies how many episodes dominate even when uncertainty is patient-clustered. |

Sources for these rules include [G0 harmonization](../../entrench_af/scripts/02_harmonize_runs.py), [interval and episode extraction](../run_all.py), [eligibility counting](../eligibility_details.py), [Cox fitting](../temporal_models.py), [fixed-horizon regression](../fixed_horizon_models.py), [external weighting](../external_validation.py), and [refit evidence](../reporting_evidence.py).

**Verified six-hour dispositions.** The onset cases are mutually exclusive. The prediction rows below are subsequent decisions within the group with defined density.

| Stage | Count |
|---|---:|
| Known-onset episodes | 4,337 |
| Excluded from density because history begins before recording start | 1,029 |
| Excluded from density because the window contains unknown rhythm | 9 |
| Prior window with zero AF and therefore undefined density | 244 |
| Prior window with continuous AF and therefore undefined density | 0 |
| Defined prior density | 3,055 |
| Of defined cases, observed offset / right-censored in time-to-event follow-up | 3,029 / 26 |
| Of defined cases, evaluable one-hour outcome / excluded from internal binary prediction | 3,045 / 10 |

The separate descriptive six-hour inventory has 448 defined, 638 zero-AF, 206 continuous-AF and 349 unknown-rhythm windows. At the 30-minute landmark, pre-onset exposure has 196 defined rows, 149 zero-AF rows and one unknown-rhythm row. Recent exposure has 351 defined and two unknown-rhythm rows. The difference reflects exposure timing and exposure eligibility. See [onset flow](../tables/onset_aligned_eligibility_full.csv), [descriptive density distributions](../tables/density_distribution_by_cohort.csv), [landmark support](../tables/landmark_support.csv), and [one-hour evaluation denominators](../tables/patient_grouped_validation.csv).


### TRIPOD-Cluster reporting detail and evidence gaps

#### Structured study summary (items 1–3)

**Suggested paper title.** Development and cross-cohort evaluation of exploratory AF termination prediction models in annotated ambulatory ECG, with a MIMIC-III ICU feasibility extension.

**Objective and setting.** This is a retrospective prognostic study. It asks if pre-onset AF density adds information about subsequent annotation-defined AF offset to predictors already available from previous rhythm history. The target of the main analysis is an observed new AF episode in a patient with a six-hour eligible rhythm history. We developed and internally evaluated fixed-horizon models in three annotated ambulatory cohorts and used leave-one-cohort-out evaluation to assess transport across those cohorts. The ICU extension develops and tests the measurement pipeline. It has yet to validate an ambulatory probability model in ICU patients. The cohort and event counts, predictors, analysis and main results appear above.

**Rationale.** Burden, run count, recency and longest-run share are directly interpretable comparators available on the same timeline. Comparing them on matched episodes answers whether density adds information over simpler descriptors. The separate prior-history and same-window analyses address different questions, since the same-window exposure and outcome both depend on how the AF runs are divided. The ambulatory study benchmarked density conventions against author code. The additional reporting section compares two relevant studies. A systematic head-to-head benchmark remains open. See [methodological comparison](../literature/methodological_summary.md).

#### Data sources, eligibility and analysis population (items 4–7 and 10)

| Reporting question | What is established |
|---|---|
| Source identification and collection | The ambulatory analyses use a fixed local export of IRIDIA-AF, LTAFDB and SHDB from ENTRENCH-AF. The [input audit](../source_audit.py) and [input hashes](../quality_control/input_hashes.json) document the analysis provenance. MIMIC uses linked WFDB waveforms, the public Bashar Batch 1 workbook and Ext-PPG metadata. The header and download scripts identify, acquire and track the matching masters and segments. Original recruitment dates and dataset-specific participant recruitment and request procedures have yet to be assembled into a publication data-source table. |
| Sample size | The ambulatory denominator follows from all eligible records and episodes in the frozen sources. There was no prospective sample-size calculation in the documented analysis. The ICU pilot targets 50 patients for feasibility, using 17/17/16 chart-AF strata. That target is an operational design choice and does not establish power for a Cox effect estimate. |
| Cluster flow | The three ambulatory source cohorts contribute 349 records and 329 source patients. The frozen episode ledger contains 4,337 known onsets, of which 3,055 (70.4%) have defined six-hour density. These are 134 patients, with 3,029 observed offsets and 26 censored episodes. The internal one-hour prediction analysis uses 3,045 episodes and 134 patients after removing early censored outcomes without known one-hour status. MIMIC flow and Bashar exclusions are described above. A complete reason-by-reason ambulatory flow is available at the recording and episode level. See [full eligibility](../tables/onset_aligned_eligibility_full.csv) and [internal prediction denominators](../tables/patient_grouped_validation.csv). |
| Predictor timing and scale | Density and burden are continuous fractions. Run count counts clipped prior AF runs. Recency is elapsed seconds since the last prior AF offset. Longest-run share is the longest clipped AF run divided by total prior AF seconds. Prediction models use burden, density and longest-run share on their original scales and use natural log of one plus count or recency. Cox tables report density effects per 0.10 increase. |
| Missingness and data preparation | The pipeline links patient and recording IDs, harmonizes rhythm labels and uses elapsed time. Unknown rhythm in an exposure window makes density ineligible. Prior rhythm and clinical covariates are not filled in for the primary analysis. Unknown follow-up censors time-to-event analyses. Internal one-hour models exclude early censoring with unknown status. External horizon models use censoring weights. The MIMIC decoder and raw-prediction replay retain unknown coverage as specified above. |
| Clinical characteristics and follow-up | The local clinical inventory found populated age-at-Holter, sex, AF type and prior ablation fields for 98 SHDB records, LVEF and left atrial diameter for 97, and populated beta-blocker and non-beta-blocker antiarrhythmic fields for 28 and 26 records respectively. Missing medication entries cannot be read as absence of treatment. The same local inventory had no matched values for those fields in IRIDIA or LTAFDB. Clinical characteristics and therapies did not enter the common model. Cohort-specific follow-up at each prediction horizon is reflected in the observed event, control and early-censoring counts. A harmonized table of dates, demographics, treatment, predictor distributions and follow-up summaries comparing each development set with its held-out cohort remains incomplete. See [clinical field availability](../tables/clinical_metadata_availability.csv) and [external outcome support](../tables/leave_one_cohort_out_ipcw_by_horizon.csv). |
| Risk of bias and applicability | The additional reporting section documents a preliminary per-cohort PROBAST-domain assessment. Independent item-level review remains open. |

#### Prediction modeling, validation and heterogeneity (items 8–9 and 11–15)

For the one-hour endpoint, $Y=1$ when an observed offset occurs by 3,600 seconds after onset. Observed continuation beyond 3,600 seconds supplies controls under the implemented rule. The conventional model uses burden, log-transformed prior run count and log-transformed recency. The augmented model adds density. Secondary specifications use burden and density alone or together, and a stronger baseline that adds longest-run share. These fixed formulas are fit as unpenalized binomial GLMs. The prediction is the inverse-logit of the fitted linear predictor, including the intercept and, in internal validation, cohort indicators. There is no coefficient selection step in these scripts. See [internal modeling code](../incremental_validation.py) and [external modeling code](../external_validation.py).

- **Internal validation.** Five folds are assigned by patient within cohort using seed 388. All episodes from each patient stay in one fold. Predictions for a fold use coefficients fit on the other four. AUC and Brier score use the same evaluable episodes across specifications. Paired 95% intervals for differences resample patients within cohorts and reuse the out-of-fold predictions.
- **External cohort holdout.** Fit separate models for 6 minutes, 30 minutes, 1 hour and 2 hours using the other two cohorts. No held-out cohort indicator enters the formula. Censoring survival is estimated within cohort. Observed cases receive inverse censoring-survival weights at the event time and controls receive weights at the horizon. Early censored outcomes receive zero weight. The evaluation requires at least ten cases and ten controls and at least five patients contributing each outcome category. Six-hour estimates were withheld for sparse controls. Point estimates include weighted AUC, Brier score and observed versus predicted risk, with calibration summaries by risk quartile. Decision-curve utility was not evaluated.
- **Between-cohort differences.** In the association analysis the Cox baseline hazard is stratified by cohort, with shared slopes and patient-clustered uncertainty. In prediction the leave-one-cohort-out comparisons expose how performance changes by setting. The available analysis does not estimate a formal random-effects heterogeneity parameter or use heterogeneity to select predictors. No recalibration or model updating was performed.
- **Sensitivity and subgroup checks.** The analysis varies the lookback duration, compares original annotation and non-sinus continuity rules, checks conversion specifically to documented sinus in LTAFDB and SHDB, adjusts for longest-run share, removes high-contributing patients, and examines effects by episode duration and at fixed landmarks. These checks are documented in the accompanying results. Formal patient-subgroup transport analyses by age, sex and treatment are unavailable with the harmonized inputs.
- **Final model availability.** These are fold- and cohort-specific fits for predictor comparison. No single final deployable equation, published coefficient/intercept set, or Cox baseline risk for use in new individuals is provided. The scripts define how the evaluation predictions are produced. The ICU replay will estimate an exploratory association and is not an external validation of one of these equations.

| One-hour held-out cohort | Patients | Episodes | Observed offsets within hour | Controls | Early censored | Conventional history AUC → plus density |
|---|---:|---:|---:|---:|---:|---:|
| IRIDIA | 44 | 140 | 94 | 44 | 2 | 0.628 → 0.646 |
| LTAFDB | 48 | 2364 | 2298 | 58 | 8 | 0.824 → 0.842 |
| SHDB | 42 | 551 | 518 | 33 | 0 | 0.762 → 0.756 |

The held-out AUC intervals for **changes** are reported above. Absolute AUC uncertainty is reported in the supplementary refit analysis below. Internally, the conventional and augmented one-hour AUCs are 0.865 and 0.873. The pooled and cohort-held-out results use different validation designs and censoring rules. For example, in held-out IRIDIA the history-plus-density model predicts a mean risk of about 0.904 versus an observed weighted risk of about 0.674, despite an AUC around 0.646. This is a concrete transport problem for absolute risk. See [absolute external performance](../tables/leave_one_cohort_out_ipcw.csv), [internal performance](../tables/patient_grouped_validation.csv), [calibration](../tables/external_calibration_by_risk_group.csv), and [paired refit intervals](../tables/external_refit_bootstrap_one_hour.csv).

#### Interpretation, applicability and resources (items 16–19)

The main strengths are repeated annotated histories across three settings, precise exposure timing, matched predictor comparisons, and patient-level validation and uncertainty. Episode concentration, differences in rhythm annotation, incomplete clinical harmonization, lack of uniformly available treatment information, and sparse late follow-up limit transport and causal interpretation. Holding out a cohort showed weak and inconsistent incremental discrimination and imperfect calibration. No previous external validation of a locked prediction equation is documented here. In MIMIC, enrichment by chart AF, variable signal coverage and dependence on detector-defined offsets add further applicability limits. The current results support density as a descriptive measure. Any use for individual prognosis would require a locked model, independent evaluation, and evidence of calibration and clinical utility in the intended setting.

Analysis scripts, input hashes, tables and figures are linked throughout. [Technical report and resource index](FINAL_TECHNICAL_REPORT.md) · [Blinded transition review packet](../clinical_review/blinded_transition_strips.pdf). The provenance report identifies the frozen upstream run. Public dataset releases and their access arrangements govern access to source data. A formal public release of the analysis bundle and a funding and funder-role statement are not documented in the reviewed materials. Confirm funding and contributor disclosures with the study team before submission.

#### Checklist cross-reference

| Item | Where addressed or what remains |
|---|---|
| 1, 2, 3a, 3b | Suggested title, structured summary, prognostic rationale and objectives above. An explicit comparison with published termination prediction models remains open. |
| 4a, 4b, 5 | Both cohort sections and data-source table. Original recruitment dates and procurement detail remain incomplete. Sample-size basis is stated. |
| 6a, 6b, 7a, 7c, 7d | Definitions, pipeline, predictor timing and missingness. Cohort annotation differences and ICU measurement differences are explicit. |
| 7b, 11 | Preliminary domain assessment added below. Independent item-level adjudication remains open. |
| 8a–8g, 9 | Prediction modeling and sensitivity sections. Updating and decision curves were not performed. |
| 10a, 10b, 10c | Cluster flow, source tables, clinical metadata and holdout outcome support. Harmonized characteristics and full development-versus-validation comparisons remain open. |
| 12a, 12b | Cohort handling described. Holdout-specific equations are exported below. No heterogeneity-driven predictor selection or locked deployable equation is documented. |
| 13a, 13b | Absolute discrimination and calibration point estimates, paired uncertainty for gains, and cross-cohort interpretation. Absolute score intervals from patient refits are added below. Formal heterogeneity estimates remain unavailable. |
| 14, 15 | No model updating. Sensitivity analyses and their observed estimates are linked. |
| 16a–16c, 17 | Interpretation, applicability and resources. Literature comparison and any additional independent validation remain open. |
| 18, 19 | Repository resource links supplied. Public analysis-bundle release and funding disclosure require confirmation. |

### Additional reporting analyses

#### Related work and scope of comparison

Henriksson et al. modeled transitions between AF and non-AF with a history-dependent alternating Hawkes process. That work motivates measuring prior episode history. Our comparison asks whether a scalar concentration measure adds to burden, count and recency in an onset-aligned fixed-horizon model. Spitaler et al. examined how spontaneous termination varies with elapsed episode duration in pacemaker monitoring. Our duration-stratified results address that distinction using ambulatory annotations and add a separate pre-onset exposure. Neither publication is a head-to-head benchmark on our held-out episodes. [Henriksson et al.](https://pubmed.ncbi.nlm.nih.gov/32746005/) · [Spitaler et al.](https://pubmed.ncbi.nlm.nih.gov/43020134/)

#### Preliminary risk-of-bias assessment by evaluation cohort

This is a single-analyst evidence review structured by the four PROBAST domains. Ratings describe the exploratory one-hour models and intended use in patients with observed AF onset. An independent item-level assessment is still needed for a formal publication rating. [PROBAST explanation and elaboration](https://pubmed.ncbi.nlm.nih.gov/30596876/)

| Domain | IRIDIA-AF | LTAFDB | SHDB |
|---|---|---|---|
| Participants | Applicability concern. Analysis uses 44 of 152 source patients, conditional on known onset and a defined prior history. | Applicability concern. Analysis uses 48 of 84 source patients. Episodes from these patients dominate the pooled training data where LTAFDB is included. | Applicability concern. Analysis uses 42 of 93 source patients. Coverage and eligibility restrict the target population. |
| Predictors | The code uses prior-only annotation intervals. Low concern for index-episode leakage in construction. Unclear whether source annotators were blinded to subsequent rhythm. | Same timing safeguard, with sensitivity to short-run and gap rules. Blinding of source assessors is unclear. | Same timing safeguard and harmonization sensitivity. Blinding of source assessors is unclear. |
| Outcome | Concern for applying results to sinus conversion. Generic non-AF can establish an annotation-defined exit but cannot identify the subsequent rhythm. | Reference annotations permit the sinus sensitivity. Missing observation censors the episode. An annotation offset does not determine treatment or mechanism. | Reference annotations permit the sinus sensitivity. No early censoring in the eligible one-hour holdout. An annotation offset does not determine treatment or mechanism. |
| Analysis | Concern. Only 44 patients and substantial calibration error. Patient bootstrap accounts for clustering and model fitting variability but uncertainty remains wide. | Concern. Episode concentration among relatively few patients can drive episode-weighted estimates. The refit bootstrap preserves patient clustering. | Concern. Limited independent patient support and an uncertain density increment. Availability of clinical context is asymmetric across development and evaluation. |

ICU applicability is additionally uncertain because MIMIC outcomes are inferred from bedside waveforms, selection enriches for chart AF, and the predicted offsets depend on detector and decoder settings. No ICU prediction performance rating is possible before the relevant analysis exists.

#### One-hour holdout reproducibility

The supplementary run fits both prespecified binomial models on the two development cohorts, evaluates on the third, and resamples patients independently within each cohort for 1,000 refits per holdout. It re-estimates censoring weights in each draw and reports percentile intervals for absolute AUC, Brier score, observed risk and mean predicted risk. The table of development and evaluation characteristics reports patient and episode counts, outcomes, missingness and median with quartiles for density, burden, prior runs, recency, longest-run share and observed duration to event or censoring. This compares the eligible episode distributions. Harmonized demographics and treatment variables remain unavailable. [Reproducible script](../reporting_evidence.py) · [Development and evaluation characteristics](../tables/reporting_dev_test_characteristics.csv) · [Absolute performance intervals](../tables/reporting_absolute_performance.csv)

For each holdout, compute one-hour probability as inverse-logit of the intercept plus the sum of coefficient times predictor. Use the intercept and coefficient set from the same holdout and model. Burden and density are fractions, and prior count and recency in seconds enter as natural log of one plus the raw value. The coefficients reproduce that particular external evaluation. A single deployed equation and an independent evaluation of that equation remain outside this analysis. [Holdout model coefficients](../tables/reporting_holdout_coefficients.csv)

| Holdout | Development episodes / patients | Evaluation episodes / patients | Development density, median (IQR) | Evaluation density, median (IQR) | Evaluation observed duration, median (IQR), min |
|---|---:|---:|---:|---:|---:|
| IRIDIA | 2,915 / 90 | 140 / 44 | 0.66 (0.44–0.92) | 1.00 (0.95–1.00) | 10.26 (1.82–86.80) |
| LTAFDB | 691 / 86 | 2,364 / 48 | 0.94 (0.80–0.99) | 0.58 (0.41–0.87) | 0.46 (0.16–1.85) |
| SHDB | 2,504 / 92 | 551 / 42 | 0.61 (0.42–0.89) | 0.91 (0.76–0.99) | 0.74 (0.30–3.76) |

| Holdout | History AUC (95% interval) | History + density AUC (95% interval) | History Brier (95% interval) | History + density Brier (95% interval) |
|---|---:|---:|---:|---:|
| IRIDIA | 0.628 (0.450–0.740) | 0.646 (0.485–0.757) | 0.266 (0.191–0.362) | 0.265 (0.191–0.361) |
| LTAFDB | 0.824 (0.712–0.897) | 0.842 (0.732–0.907) | 0.024 (0.014–0.043) | 0.024 (0.014–0.042) |
| SHDB | 0.762 (0.574–0.851) | 0.756 (0.550–0.855) | 0.055 (0.035–0.101) | 0.054 (0.033–0.100) |

All 24 point estimates reproduce the existing external evaluation. The number of usable bootstrap draws per estimate ranged from 1000 to 1000. Use the paired differences above to assess incremental gain.



## ICU Experiment

### Interim abstract

**Objective.** Determine whether ICU ECG can supply reliable prior AF histories and observable endings for a density–termination analysis.

**Methods.** We linked MIMIC-III recordings to the Bashar reference workbook and selected an independent waveform pilot. We compared raw and 60-second-decoded ArNet2 timelines on matched uninterrupted windows.

**Results.** Of 50 recordings in the original pilot, 34 supplied a continuous six-hour ArNet2 window. Raw and decoded predictions yielded 89.270 and 89.632 AF hours, with 133 and 45 detector-defined observed endings, respectively.

**Interpretation.** Episode endings are sensitive to decoding even when total AF time is stable. The revised cohort and pre-onset analysis are required to estimate the ICU density–termination association.

### Takeaways

- **The ICU experiment first tests measurement feasibility.** Bashar supplies partial reference annotations for checking AF boundaries. The independent ICU pilot tests whether enough usable rhythm history survives acquisition, inference and decoding.
- **Episode endings were more sensitive to decoding than total AF time.** Across 34 matched six-hour windows in the original pilot, raw and decoded ArNet2 gave 89.270 and 89.632 predicted AF hours and 133 and 45 observed detector-defined endings.
- **The revised ICU association is still a separate pending result.** Pre-onset replay recalculates the exposure without using ECG at or after the detected onset. The model needs enough eligible independent patients, and its event timing must be interpreted at detector-window resolution.


### Reference cohort, expansion and acquisition

**Bashar-45** links the public Batch 1 annotation workbook to the MIMIC-III Waveform Database Matched Subset v1.0. We obtained 68 master records for 45 workbook subjects. The corrected labeled evaluation excludes a subject with a mismatched waveform entry, leaving 44 people (22 workbook AF-positive and 22 AF-negative) and 66 records. The workbook supplies 22 annotated AF intervals totaling 426.85 nominal hours, 14 candidate onsets and 13 candidate offsets after the recording-edge screen. Of these intervals, nine pass both boundary screens. Reference windows provide evidence about specific rhythm intervals and transitions. The workbook does not supply exhaustive beat or rhythm labels throughout all records. See [parsed workbook](../../mimic3_validation/tables/bashar_45_workbook_parsed.csv) and [reconciled recording table](../../mimic3_validation/tables/bashar_45_records_reconciled.csv).

After removing overlapping physical recording time, the retained masters cover approximately 1,901.84 hours at 125 Hz. Headers list 1,889.37 hours with a recognized ECG lead, including 1,861.05 hours with lead II. They also list 1,125.44 hours of plethysmogram, 902.71 hours of respiration and 664.35 hours of arterial blood pressure waveform. Channels can overlap. These are header-indicated durations and do not establish signal quality. The detector analysis uses ECG. See [constituent segment table](../../mimic3_validation/tables/bashar_45_segments_reconciled.csv).

**Expansion and revised pilot.** The code starts with 1,132 AF-enriched Ext-PPG patients. It treats chart-labeled excerpts as 30-second intervals, unions same-label overlap and excludes label conflicts from AF and non-AF time. Of 825 independent primary candidates, 301 had at least an hour each of AF and non-AF chart-labeled excerpts. Constituent WFDB headers show at least 24 continuous ECG-bearing hours in 585 of the 825, including 234 of the 301. After all revised record filters there were 127 selection candidates. The revised 50 comprise 17, 17 and 16 selected patients across the three chart-AF proportion bins (≤25%, >25–60%, >60%) using seed 42. Each selected record must have a complete header audit, at least 24 continuous ECG-bearing hours and at most 72 cumulative ECG-bearing hours. Record preference is ABP availability followed by longer continuous ECG. No per-record storage cap applies. Of these 50 masters, 11 coincide with the original pilot and can reuse current predictions. See [candidate construction](../../mimic3_validation/05_expansion_cohort_prep.py), [header audit](../../mimic3_validation/work/09_hdr.log), [selection code](../../mimic3_validation/10_select_pilot50.py), and [revised selection log](../../mimic3_validation/work/10_select.log).

### Signal and detector implementation

Master sample counts set the elapsed recording clock. Null segments advance that clock without providing ECG. The pilot verifies constituent clock and byte length, then extracts the first available lead in the order II, V, I, III, AVR, AVL, AVF, MCL1, ECG. Inference blocks split at nonfinite samples, recording gaps and lead changes. A detector prediction is attached to a timed window on that master clock.

| Detector | Exact input and decision |
|---|---|
| ArNet2 | NeuroKit ECG peaks, followed by nonoverlapping groups of 60 successive RR intervals in seconds. Every RR must be strictly between 0.05 and 10 s. The exported model gives a probability and binary output on the interval from the first to the last peak used. An offset has window-level timing resolution. |
| ArNetECG | Nonoverlapping 30-second ECG windows Fourier-resampled to 6,000 samples at 200 Hz. The exported model receives preceding and succeeding usable-window counts. |
| ECGFounder | Nonoverlapping 10-second windows resampled to 500 Hz and z-normalized. A logistic head fit using IRIDIA training data maps encoder embeddings to AF probability. Threshold selection searches 0.10–0.90 in 0.01 steps on IRIDIA validation data. The run used 0.80. |
| RR-GBDT | Hand-engineered features from 60 RR intervals in milliseconds, with a fixed 0.48 cutoff. Used as a comparator in Bashar. |

The usable mask is the union of windows with accepted predictions. The primary decoder bridges predicted non-AF gaps of at most 60 seconds within usable coverage and discards resulting AF runs shorter than 60 seconds. Positive-duration unknown gaps split coverage. Exact-touching usable intervals can merge across block IDs in the analysis. The agreement timeline requires ArNet2 and ArNetECG to agree and treats disagreement as unknown. See [signal-block construction](../../mimic3_validation/waveform_blocks.py), [detector inference](../../mimic3_validation/12_pilot50_infer.py), and [decoding](../../mimic3_validation/13_pilot50_density_and_e01_e06.py).

### ICU analyses and observed results

1. **Benchmark the detectors.** Bashar validation removes duplicate physical recording time, then evaluates each detector on native usable coverage and on the common mask. Within annotated AF, sensitivity is predicted AF seconds divided by usable annotated seconds. Interrupted AF is counted separately for gaps fully in usable time and gaps containing unavailable signal. Timing uses the predicted run with maximum overlap with the reference. Report signed and absolute timing error and unmatched transitions. Workbook AF-negative recordings supply the negative comparator. Parallel Holter validation tests whether predicted density and annotation density agree over the same continuous clock. See [Bashar evaluation](../../mimic3_validation/07_corrected_validation_audit.py) and [Holter validation](../../mimic3_validation/08_holter_density_validation.py).
2. **Measure pilot yield and decoder sensitivity.** For each of 6, 12, 24, 48 and 72 hours, choose the first uninterrupted usable interval long enough for the horizon. A partially observed window can contribute descriptive burden if it passes the 90% screen, with density undefined. The first six-hour raw and decoded ArNet2 windows match by construction. An ending is observed only when the AF run ends inside usable coverage and non-AF follows. Termination at landmarks uses Kaplan–Meier over the next hour after 6, 30, 60 and 120 minutes in AF. Recurrence follow-up starts at an observed offset and censors at the coverage boundary.
3. **Recompute the exposure before onset.** Use retrospectively detected onsets and outcomes for the episode ledger. Run QRS detection, ArNet2 and decoding again with only the ECG samples strictly before each onset. Compute prior features on the final uninterrupted six-hour detector window and record the lag between its last usable RR window and the detected onset. The exposure window can therefore end earlier than the exact six hours immediately preceding onset used in the ambulatory study. Run replay as individual revised predictions become available. The exploratory Cox fit waits for the verified revised ledger, checks that replayed episodes match it, accounts for right censoring, and clusters by patient. This checks exposure lookahead for ArNet2. The index onset and endpoint are still detector-defined and identified retrospectively. See [pilot analysis](../../mimic3_validation/13_pilot50_density_and_e01_e06.py) and [prefix replay](../../mimic3_validation/14_pilot_pre_onset.py).

The original pilot completed all 50 prediction files. A read-only replay of those files found 34 recordings with an uninterrupted six-hour ArNet2 window. The rows below use the same time windows for both settings.

| Original-pilot observation | Raw ArNet2 | 60-second decoder |
|---|---:|---:|
| Six-hour windows | 34 | 34 |
| Predicted AF hours | 89.270 | 89.632 |
| AF runs | 147 | 59 |
| Observed detector-defined offsets | 133 | 45 |
| Windows with defined density | 24 | 13 |
| Defined windows with density ≥0.99 | 10 | 5 |

Net AF time increased by about 22 minutes across the 34 windows, while 88 apparent endings disappeared. This is evidence of sensitivity to processing on matched exposure. Rhythm adjudication and the Bashar comparison are needed to establish which endings the decoder preserves, shifts or removes. This original pilot was selected under earlier eligibility rules, so these counts must not be attributed to the revised selection. See [original inference log](../../mimic3_validation/work/12_pilot_infer.log).

At the 11:26 a.m. EST snapshot on December 4, 2026, revised acquisition was in batch 2, Bashar had written 20 of 68 predictions, Holter had written 189 of 246, and CPU replay had processed the 11 reused revised recordings. The revised episode ledger and the ICU density–termination model had not been produced. See [revised acquisition](../../mimic3_validation/work/11_pilot_dl_revised.log), [Bashar inference](../../mimic3_validation/work/03_infer.log), [Holter inference](../../mimic3_validation/work/08_holter.log), and [pre-onset replay](../../mimic3_validation/work/queue_pre_onset.log).

### Implementation appendix · ICU acquisition, inference and exceptions

| Exception | Implemented disposition |
|---|---|
| Bashar workbook linkage mismatch | Exclude the entire mismatched subject from labeled analysis. If master recordings overlap in one patient, evaluated exposure belongs to the earliest starting record and the later overlapping prefix is removed. Timing marks a reference onset at or before 1 second from start or an offset within 5 seconds of end as touching a recording edge. |
| Conflicting or unavailable chart labels | Expansion sums exclusive observed chart-label time by sweeping 30-second intervals. Identical excerpt timestamps and rhythm categories are deduplicated. Conflicting labels contribute no time to either category. Blank labels and explicit `OTHER` are unknown. Chart-label eligibility is separate from waveform coverage. |
| Remote header failure, invalid master or unavailable segment | A remote header is retried up to four times, with immediate return on HTTP 404. Missing constituent headers break a continuous ECG run and are counted separately from explicit WFDB null segments. Inconsistent master/constituent clocks or segment totals lead to a logged exclusion when handled by the header audit. The revised selection requires zero missing constituent headers. Header presence is an upper bound on usable coverage. |
| Missing waveform file or incomplete transfer | Acquisition writes a temporary file and checks positive byte count and HTTP Content-Length where supplied before publishing it. Existing nonempty files are reused and hashed. Newly attempted failures or 404s make revised acquisition fail its completion check. The downloader also checks for unattempted selected masters and stops starting batches when available disk space is below 2 GiB. Pilot inference skips an incomplete master and reports a skip count. The downstream queue verifies that all selected masters have prediction files before final analysis. |
| File present but signal inconsistent | Pilot inference checks sampling rate, declared segment length and expected signal file bytes. A mismatch or read failure stops the run rather than saving a prefix as a finished record. Prediction files publish by atomic replacement. A current file is reused by timestamp relative to inference and shared waveform block code. This is a timestamp check, not a checkpoint or byte-content hash. |
| Absent lead, gap, invalid sample or flat signal | Null and no-ECG segments contribute no prediction. A change of selected lead, physical sample gap, or nonfinite sample splits the ECG before inference. The ECG window code still contains an allowance for up to 20% NaNs and zero-fill, but finite blocks reach it in the corrected path. The 10- and 30-second waveform estimators reject windows with standard deviation at most $10^{-6}$. A partial trailing window supplies no coverage. |
| QRS exception or implausible intervals | In ordinary inference an exception from NeuroKit gives an empty peak list for that block. Fewer than 62 peaks skips both beat-based estimators. An ArNet2 group with even one RR interval outside the strict open range (0.05, 10) seconds is omitted. The timeline outside complete accepted groups stays unknown. Prefix replay reruns QRS on the cut signal and currently propagates QRS exceptions, unlike ordinary inference. |
| Disagreement, missingness and decoder boundaries | The interval union joins exact-touching usable rows and does not fill positive-duration unknown gaps. It can join exact-touching intervals across block IDs. The 60-second decoder changes only the inferred rhythm inside this usable union. Agreement requires both detectors to be usable and agree. Bashar scoring uses native and four-detector common masks. A predicted boundary at the edge of usable coverage cannot match a reference transition. No overlapping predicted episode yields an unmatched reference. |
| Horizon or endpoint without adequate follow-up | A descriptive pilot row is omitted below 90% usable time. A row above that floor can have burden but no density if there is no complete continuous window. The strict density calculation uses the first qualifying uninterrupted interval for the horizon. Offsets at its right boundary do not count as witnessed endings in the window. The episode ledger identifies observed onset and offset strictly inside a usable interval. Landmark Kaplan–Meier probabilities remain undefined beyond observed support unless survival has already reached zero. |
| Holter comparator missing inputs or matched coverage | The detector validation uses the IRIDIA test split and available SHDB and LTAFDB signal records. Missing local signal files or missing prediction files are skipped. A detector and its reference share the first uninterrupted interval of joint usable prediction and known reference rhythm that supports the horizon. If none exists, that comparison is omitted. |
| Prefix features unavailable or replay fails | Use the ECG block containing the retrospectively detected onset, truncating it strictly before onset. A prefix shorter than six hours, fewer than 62 peaks, no valid RR group, or a final usable interval shorter than six hours leaves exposure fields missing. There is no substitution of an earlier disconnected interval. If a complete six-hour window exists, its right edge is the last usable prefix RR endpoint and the lag to onset is stored. Zero or full AF makes density undefined. If an onset cannot be located within an ECG block, a prediction ends at or after onset, the revised queue fails, or the replay episode keys disagree with the final ledger, the replay stops. The final adjusted fit drops rows with missing exposure or history covariates and skips models with at most five observed offsets, at most five patients, or a rank-deficient design. The final fit currently has no fit-error recovery branch. |

Implementation sources are [Bashar reconciliation](../../mimic3_validation/01b_reconcile_cohort_and_overlaps.py), [Bashar evaluation](../../mimic3_validation/07_corrected_validation_audit.py), [Holter detector check](../../mimic3_validation/08_holter_density_validation.py), [header audit](../../mimic3_validation/09_header_audit_expansion.py), [acquisition](../../mimic3_validation/11_download_pilot50.py), [pilot inference](../../mimic3_validation/12_pilot50_infer.py), [interval analysis](../../mimic3_validation/13_pilot50_density_and_e01_e06.py), [prefix replay](../../mimic3_validation/14_pilot_pre_onset.py), and [queue verification](../../mimic3_validation/work/run_corrected_queue.sh).

**Limits on counting ICU exceptions.** The ordinary detector parquet retains explicit rejected rows for some estimators while invalid ArNet2 groups and QRS-failed blocks can be absent entirely. Missing coverage can be quantified from timestamps but cannot always be attributed to an individual rejection reason from the parquet alone. The pre-onset table will show missing features, but currently does not store distinct reason codes for each insufficient-prefix branch. The completed original pilot supplies the measured coverage and decoding comparisons above. Do not use them as counts of specific rejection mechanisms or as results from the revised cohort.

## Expanded ambulatory prediction metrics

The ambulatory reruns verified the original pooled and cohort-held-out one-hour density estimates and added 12 metrics beyond AUROC and Brier score. The model-form, lookback, coverage, and timing comparisons did not show a consistent benefit from adding density. Last completed AF episode duration at onset improved both Brier score and log loss in IRIDIA-AF and SHDB. The smaller 30-minute follow-up gave no clear gains. See the submission report for the complete directory of results and the ablation reports for paired cohort intervals. [Submission report](AMBULATORY_HEART_RHYTHM_SUBMISSION.md) · [Last-duration results](../refine-logs/PRIOR_EPISODE_RESULTS.md)
