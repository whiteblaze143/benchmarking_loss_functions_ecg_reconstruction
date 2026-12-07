# Ambulatory AF density and episode termination

## Structured abstract

**Title.** Pre-onset atrial fibrillation density and one-hour episode termination on ambulatory ECG

**Background.** Atrial fibrillation (AF) density describes how tightly AF is clustered in time. Whether it improves prediction of episode termination is unclear.

**Objective.** To test whether AF density before episode onset improves prediction of termination within one hour.

**Methods.** We analyzed rhythm-annotated ambulatory ECGs from three cohorts. Eligible episodes had six hours of fully annotated rhythm before onset, including time in and out of AF. Cox models were stratified by cohort and accounted for repeated episodes within patients. We compared one-hour prediction models using prior AF burden, episode count, and time since the last AF episode ended, with and without density. We held out patients in the pooled analysis and then held out each cohort in turn.

**Results.** Among 3,055 episodes in 134 patients, 3,029 had an observed end. The adjusted hazard ratio for termination per 0.10 higher density was 1.07 (95% CI 1.02–1.12). Adding density changed the area under the receiver operating characteristic curve by 0.008 (95% CI −0.004 to 0.021) in held-out patients. The intervals for all three held-out cohorts included zero (Figure 1).

**Conclusion.** Higher pre-onset density was associated with a higher termination rate. Adding density to measures of prior AF history yielded little evidence of better one-hour prediction.

**Figure 1.** Change in one-hour AUC after adding AF density to prior AF history. Bars show paired 95% confidence intervals. [PNG](../figures/ambulatory_summary.png) · [PDF](../figures/ambulatory_summary.pdf)

**Keywords.** Atrial fibrillation, ambulatory electrocardiography, arrhythmia burden, episode duration, prognostic models, external validation.

### What the paper adds

| Prior evidence | Contribution of this analysis |
|---|---|
| Charitos et al. established AF density as a measure of burden aggregation and linked it to intermittent monitoring sensitivity. | We use the established metric as an exposure, with an exact six-hour window entirely before each observed onset. We show how often its value approaches one even in multirun windows. [Charitos et al.](https://pubmed.ncbi.nlm.nih.gov/22824434/) |
| Henriksson et al. modeled episode patterns with history-dependent onsets and offsets. | We test a specific, interpretable scalar history summary against burden, run count, recency and, in sensitivity, longest-run share. [Henriksson et al.](https://pubmed.ncbi.nlm.nih.gov/32746005/) |
| Spitaler et al. examined spontaneous termination as a function of time already spent in device-detected AF. | Our exposure is the rhythm history before onset. The elapsed-duration analysis tests whether its association persists after an episode has already lasted six minutes. Our endpoint is annotation-defined offset, and the treatment context is incomplete. [Spitaler et al.](https://pubmed.ncbi.nlm.nih.gov/43020134/) |
| Rosman et al. studied AF density and ischemic stroke. | Our outcome is the next episode’s offset and our analysis explicitly separates descriptive concentration, association and added prognostic performance. [Rosman et al.](https://doi.org/10.1093/eurheartj/ehag203) |

This targeted comparison supports a specific contribution. It does not establish a priority claim. Avoid claiming that density was invented here, that more concentrated AF causes faster termination, or that observed exits were all spontaneous conversions to sinus. The relevant clinical message is the limits of using density as a prognostic marker on its own.

## Main figures

| Figure | Legend and reading guide |
|---|---|
| **1. Density in two ambulatory rhythm histories.** [PDF](../figures/understanding_af_density.pdf) | A, AF runs in two observed six-hour windows with similar burden. B, cumulative AF time for the same windows. C, the shortest-span function and uniform-distribution reference. The examples illustrate the metric and are not a population sample. |
| **2. Episode eligibility for the six-hour analysis.** [PDF](../figures/onset_density_eligibility.pdf) | Sequential counts from known onset to sufficient prior recording, known rhythm throughout, and defined density. Parenthetical counts indicate exclusions relative to the preceding row. The final 3,055 episodes came from 134 patients and include 26 censored follow-ups. |
| **3. Added value of density for one-hour prediction.** [PDF](../figures/ambulatory_summary.pdf) | Paired change in AUC relative to a model with prior AF burden, episode count, and recency. The pooled row holds out patients. The other rows hold out entire cohorts. |
| **4. Calibration in each held-out cohort.** [PDF](../figures/external_calibration_by_horizon.pdf) | Observed and predicted probabilities of AF offset within each horizon by predicted-risk group, using inverse probability of censoring weights. The diagonal indicates agreement. Curves are descriptive and do not imply calibration at unsupported risks. |

## Supplementary figures and individual review

| Figure | What to report and what was improved |
|---|---|
| **S1. [Burden and density](../figures/burden_and_density.pdf)** | Defined six-hour windows by cohort. Distinct markers identify single and multiple runs even without color. Panel counts are windows. |
| **S2. [Density distributions](../figures/density_distributions.pdf)** | Empirical cumulative distributions for 244 IRIDIA-AF, 103 LTAFDB and 101 SHDB windows with defined density. Line styles identify cohorts. The pile-up near one is real. |
| **S3. [Episode architecture](../figures/density_episode_architecture.pdf)** | Longest-run share, count of intersecting runs, median run length and median gap. Gap length applies to multirun windows. Cohort markers and labels identify the plotted subsets. |
| **S4. [Offsets per AF hour](../figures/density_offset_rates.pdf)** | Same-window offset counts normalized by AF hours, with zero retained on a symmetric log axis. This is a descriptive relationship on the same timeline. Distinct cohort markers improve print legibility. |
| **S5. [Six-hour rhythm atlas](../figures/six_hour_rhythm_atlas.pdf)** | Twelve selected records illustrate variation in clustering. Plotted AF spans now use the harmonized runs that produced the displayed metrics. The examples are selected for illustration. |
| **S6. [Onset survival](../figures/onset_density_survival.pdf)** | Descriptive Kaplan–Meier probability of continued AF by density group and cohort. Lines distinguish groups even in grayscale and extend only to the end of observed follow-up. Legends give patient counts, with uncertainty and adjusted results supplied elsewhere. |
| **S7. [Rhythm and duration sensitivity](../figures/onset_rhythm_sensitivity_forest.pdf)** | Hazard ratios with 95% intervals for alternative endpoints and delayed-entry restrictions. These specifications change the endpoint or the episodes eligible for analysis. Read beside the supporting table with denominators. |
| **S8. [Patient-held-out prediction](../figures/held_out_density_increment.pdf)** | One-hour AUC change over burden alone and over available AF history. Labels distinguish patient-level evaluation from the cohort holdout in Figure 3. |
| **S9. [Density under alternative annotations](../figures/density_annotation_agreement.pdf)** | Paired density changes on windows with defined density under both rules. Added paired counts and distinct markers. Windows losing eligibility are described in the sensitivity table. |
| **S10. [Landmark exposure distributions](../figures/landmark_terminators_and_persisters.pdf)** | Empirical distributions for the classified next-hour outcomes after 30 minutes in AF. Legends count episodes and line styles distinguish outcomes. Recent and pre-onset exposures have different eligibility. |
| **S11. [Termination after 30 minutes](../figures/termination_after_30min.pdf)** | Censoring-aware cumulative probability of offset after the landmark. Curves stop at observed support or the display horizon. Density groups use distinct line styles. |
| **S12. [Landmark comparison by burden](../figures/landmark_by_burden.pdf)** | Next-hour offset probabilities in matched cohort, landmark and burden groups where both density categories have support. Legend symbols identify groups. The empty LTAFDB panel indicates a missing supported comparison. |
| **S13. [Recurrence after offset](../figures/recurrence_after_offset.pdf)** | Censoring-aware cumulative recurrence probability after an observed offset. Lines distinguish density groups and stop at observed support or the display horizon. This is a separate exploratory outcome. |

Raw data provenance and full methods remain in the [end-to-end report](AF_DENSITY_AND_TERMINATION_END_TO_END.md). The manuscript should place the remaining sensitivity tables and the [full coefficient and performance evidence](../tables/reporting_absolute_performance.csv) in the supplement.

### Submission checks

- The current journal guide prefers about 5,000 words including the full submission text for Original Clinical or Experimental articles and asks for a structured abstract of at most 250 words. The guide accepts vector PDF with embedded fonts. These are the manuscript rules for the journal. [Heart Rhythm author guidance](https://www.heartrhythmjournal.com/content/authorinfo)
- Before submission, lock the exact figure numbering and legends, confirm author and funding statements, document permitted secondary use and cohort dates, and verify any claims about treatment or sinus conversion against available labels. The paper can use annotation-defined offset without waiting for additional ECG adjudication if it limits its claims accordingly.

## Expanded-metric rerun

The reruns used the original study populations and model splits. The three external cohorts used paired patient-cluster refits with censoring weights re-estimated. Comparisons are exploratory and intervals are nominal. Classification uses a fixed 0.50 probability of termination, used here as a diagnostic threshold. An undefined result is shown as NA. Threshold intervals are shown only if at least 90% of paired draws define the metric.

The original pooled prediction analysis reproduced the headline AUROC change of +0.0082 (95% interval −0.0038 to +0.0206). The original external 1,000-draw refits and the Cox association also reproduced the abstract's rounded numbers. The structured abstract continues to report the original density comparison. The analyses below describe additional exploratory checks.

### Results across the ambulatory reruns

| Analysis | Finding |
|---|---|
| Density model form | Linear, quadratic, interaction, and tree comparisons yielded no nominal gain or loss on the expanded metrics. [Report](DENSITY_INTEGRATION_ABLATION.md) |
| Matched lookbacks and expanded eligibility | Adding density yielded no nominal gain on any metric. The LTAFDB AUROC increase with one hour of history alone was the only nominal gain across the lookback comparisons. [Report](AMBULATORY_HISTORY_ABLATION.md) |
| Timing and episode lengths | No nominal gains. Adding density to the combined history reduced average precision for termination in SHDB. [Report](AMBULATORY_HISTORY_STRUCTURE_ABLATION.md) |
| Last completed episode at onset | Brier score and log loss improved in IRIDIA-AF and SHDB. IRIDIA-AF also had lower absolute calibration error and five-bin calibration error. SHDB had higher AUROC and average precision for termination and persistence. Adding density after last duration yielded no nominal gains. [Report](../refine-logs/PRIOR_EPISODE_RESULTS.md) |

The 30-minute follow-up showed no nominal gains on any metric. The comparator with longest-run share also showed no nominal gain from adding density. These are separate comparisons with their own eligibility. [Landmark results](../tables/ambulatory_prior_episode_landmark_extended_metrics.csv) · [Longest-run comparator](E03_preceding_density_and_termination.md)

### Metrics and interpretation

| Metric | Definition | Preferred direction |
|---|---|---|
| auc | Area under the ROC curve | Higher |
| brier | Weighted squared probability error divided by episode count | Lower |
| log loss | Weighted binary cross-entropy divided by episode count | Lower |
| ap termination | Average precision for termination | Higher |
| ap persistence | Average precision for persistence | Higher |
| abs calibration error | Absolute gap between mean predicted and observed risk | Lower |
| ece 5 | Weighted mean absolute calibration gap across five equal-width probability bins | Lower |
| accuracy | Accuracy at probability 0.50 | Higher |
| balanced accuracy | Mean of sensitivity and specificity at 0.50 | Higher |
| sensitivity | Termination sensitivity at 0.50 | Higher |
| specificity | Persistence specificity at 0.50 | Higher |
| ppv | Positive predictive value at 0.50 | Higher |
| npv | Negative predictive value at 0.50 | Higher |
| mcc | Matthews correlation coefficient at 0.50 | Higher |

Average precision depends on the frequency of the positive outcome. Read each change within its held-out cohort. Several models classified nearly all episodes as termination at a threshold of 0.50. Consequently, accuracy can be high despite poor identification of persistence, and some predictive values and MCC are undefined. This threshold is a descriptive check without a clinical action attached.

## Longer pre-onset histories

A matched comparison of six hours with 12 and 18 hours found no reproducible improvement in one-hour Brier score. A 24-hour lookback left too few episodes for cross-cohort comparison. [Longer-lookback ablation and full results](AMBULATORY_LONGER_LOOKBACK_ABLATION.md)

## Age and sex sensitivity

The original ambulatory models had no age or sex terms. The matched two-cohort refits and subgroup denominators are in the [age and sex sensitivity report](AMBULATORY_AGE_SEX_SENSITIVITY.md).
