# Ambulatory AF results for Chris

[Open the presentation PDF](CHRIS_AMBULATORY_MEETING_FIGURES.pdf)

**Opening question.** When a new AF episode begins on an annotated Holter, does the preceding rhythm history help predict when it will end?

**Answer in one sentence.** Last completed episode duration improved one-hour probability estimates in two of three held-out cohorts, while density contributed little once we included the ordinary rhythm history.

## Present the model walkthrough in this order

| Slides | Show | What to explain out loud |
|---|---|---|
| 1–6 | The prediction question, worked timeline, and exact model inputs | “A patient can contribute several AF episodes. We score the outcome of one current episode at a time. Lookback tells us what the model sees. The landmark tells us when it makes the forecast. The cutoff tells us when to check the outcome.” |
| 7–9 | Sample, cohort holdouts, and metrics | “At one hour, we know 2,910 ended and 135 continued. Ten were indeterminate. To test transport, we train on two cohorts and score the third. AUROC asks whether the ranking is right. Brier asks whether the probabilities are close.” |
| 10–11 | Absolute model scores, paired intervals, and calibration | “Here are the actual scores before and after adding density or last duration. Last duration helped most in IRIDIA-AF and SHDB. Adding density afterward contributed little. Predicted risk in IRIDIA-AF was still too high.” |
| 12–13 | Model results at longer outcome horizons | “Hold the six-hour history fixed. Change the question from ends by six minutes to ends by two hours. Each cutoff has its own fit. The table shows AUROC and continuing outcomes. The plot shows the Brier score change. Six hours from onset had too few observed continuing episodes for this evaluation.” |
| 14 | Longer lookbacks | “Now keep the one-hour outcome fixed and change how much history goes into the forecast. The models see the same test episodes at both lookbacks. At 12, 18, and 24 hours every direct Brier interval spans zero.” |
| 15–16 | Later forecasts and the 24-hour sensitivity | “At minute 30, ask whether the episode ends in the next hour. The last-duration benefit didn’t clearly repeat. The small within-IRIDIA 24-hour sensitivity had better point estimates at minute 30 and no clear onset gain. Seven observed endings make that update very uncertain.” |
| 17–19 | Figure-reading guide, then the relabeled 90-minute and 2-/6-hour figures | “All plotted AF episodes are still going at minute 30. Compare the score distributions for observed endings and observed continuation. Read the percentage within each curve. The shape of the curve is a description, separate from the held-out model scores.” |
| 20 | Discussion | “What independent cohort would let us test the frozen onset model?” |

For an abbreviated meeting, show slides 1–6, 9–14, and 16. Slide 7 is the cohort table. The [original cohort flow diagram](../figures/chris_ambulatory_cohort_flow.pdf) and [worked density example](../figures/understanding_af_density.pdf) are available if Chris wants more detail.

## Operational definitions

### The episode, prediction time, and outcome cutoff

- **Index episode** means the AF run we are studying in a particular recording. The onset is the first timestamp assigned to that run. A patient can contribute several index episodes. The primary rhythm ledger uses harmonized G0 runs. Where exact beat annotations exist, the pipeline can join AF runs across known non-AF gaps shorter than five beats and removes runs with fewer than five beats. Unknown rhythm blocks gap merging. Without exact beat annotations, the pipeline does not apply the beat-count rule.
- **Observed offset** means the run ends within recorded observation and is followed by known rhythm outside the run. An ending at the recording boundary or followed by unknown rhythm is censored. An observed offset can occur without confirmed sinus rhythm or an established reason for the ending.
- **Lookback** is how much rhythm history is used. **Landmark** is the time when a forecast is issued. **Horizon** is how long forward from that forecast we look for the ending. **Outcome cutoff** is the prediction time plus the horizon, measured from AF onset. The descriptive 2- and 6-hour cutoffs are measured from onset. The minute-30 model has a one-hour horizon and therefore a 90-minute cutoff from onset.

### Exactly what goes into each six-hour window

Set AF onset to **minute 0**. For the minute-30 analysis the same episode must be observed continuing beyond **minute 30**. Each window includes its start and ends immediately before its endpoint.

| Label | Start | End | ECG included |
|---|---|---|---|
| Pre-onset | 6 hours before AF onset | AF onset | Six hours before AF onset. None of the current episode enters. |
| Recent | 5½ hours before AF onset | Minute 30 after AF onset | Six hours ending 30 minutes after AF onset. Includes the first 30 minutes of the current episode. |

A 50-minute episode can enter the minute-30 analysis and end by its cutoff. An episode ending exactly at minute 30 cannot enter that analysis. For the last-duration prediction at minute 30 we keep features frozen at their pre-onset values. The descriptive two-window density plot also shows the recent version, which includes current AF time.

### Exactly how the outcome gets its label

Both labels refer to the current episode. An **observed ending at or before the cutoff** is an ending. AF **observed beyond the cutoff** is continuing. A recording stopping at or before the cutoff while AF is still ongoing leaves the outcome indeterminate. An observed ending at **minute 70 after AF onset** is **observed continuing beyond cutoff** for the prediction made at onset, whose cutoff is minute 60. It is **ended by cutoff** for the prediction made at minute 30, whose cutoff is minute 90. The older plot’s **terminator** and **persister** labels map to ended and observed continuing, respectively. In the descriptive curves, episodes with indeterminate outcomes are omitted. In the cohort-held-out forecast scores they have zero outcome weight, and evaluable episodes are weighted for estimated censoring. The observed endpoint is an annotation-defined AF offset.

### Predictor and model labels

| Term | Exact operational meaning |
|---|---|
| Burden | Count only the AF seconds inside the six-hour window, then divide by the full 360 minutes. If a prior episode starts 10 minutes before the window and ends 10 minutes into it, count 10 minutes of AF and one run. That episode cannot supply last completed duration because its onset was outside the window. |
| Count | Number of AF runs with a nonempty intersection with the window. A run can contribute even if one of its ends falls outside the window. |
| Recency | Time from the most recent AF ending to the end of the window. If AF is still ongoing when the window ends, there has been no time since AF and the recorded value is zero. |
| Density | Over fractions of total AF time, calculate the shortest span containing each amount of AF, including intervening gaps. Express that span as a fraction of the full window. Integrate its absolute difference from the corresponding fraction of AF time over 0 to 1, then divide by (1 minus fractional AF burden) divided by 2. Density requires a full window with known rhythm throughout and both AF and non-AF time. Zero burden and 100% burden give undefined density. |
| Last completed duration | Select the qualifying run with the latest observed offset. Its observed onset must be inside the lookback and its known offset must be strictly before the index onset. Use the full duration of that prior run, in seconds. A run that crosses the left edge is not eligible for this feature. |
| Availability flag | 1 if the last completed duration is available, otherwise 0. Unavailable duration contributes zero, with the flag indicating the missing case. |
| Longest-run share and median run length | Longest time spent in AF during any one run inside the window, divided by all AF time in the window. Median run length is the middle of the individual runs’ durations measured within the window. For a run that crosses a window edge, use only its time inside the window for both summaries. |
| History | Logistic model using burden, log(1 + count), and log(1 + recency in seconds). |
| History + density | History plus the density score. |
| History + flag | History plus the availability flag. This is **Base** for the main last-duration contrast and the minute-30 last-duration comparison. |
| Add last duration | History + flag plus log(1 + last completed duration in seconds). |
| Then add density | History + flag + last duration plus density. Its reference already has last duration. |
| Training-cohort outcome rate at minute 30 | A constant probability fitted on the training cohorts. All episodes in this comparison have survived to minute 30. |

Worked history: two runs, 240 to 230 minutes and 40 to 20 minutes before AF onset, give 8.3% burden, a count of two, 20 minutes of recency and 20 minutes of last completed duration. Density is **0.616**. A single run from 50 to 20 minutes before onset gives the same burden and recency, a count of one, 30 minutes of last completed duration, and density **1.000**. [Window construction](../run_all.py) · [Density calculation](../density_fast.py) · [Completed-run definition](../ambulatory_prior_episode_ablation.py)

### Score and cohort labels

- **AUROC** is the chance that an observed ending gets a higher ending score than an observed continuing episode, with ties receiving half credit. **Brier** is squared probability error. **Log loss** penalizes confident wrong probabilities more heavily. Lower Brier and log loss favor an added feature. **Change** is the new score minus the reference score. **Calibration** compares predicted and observed probabilities.
- **Held-out cohort** means fitting on the other two cohorts and scoring episodes from the named cohort. **Matched** means both lookback lengths use the same eligible episodes. The 24-hour sensitivity instead holds out one IRIDIA-AF patient at a time. **n** counts episodes unless the table specifies people. **IQR** spans the 25th to 75th percentile.
- **Paired 95% interval** comes from changes computed on the same resampled patients for both models. An interval spanning zero allows benefit or harm. A blank or dash means the estimate or interval was withheld where indicated, usually because of sparse support.
- **Average precision** summarizes precision and recall for a named outcome. **Sensitivity** and **specificity** are the fractions of observed endings and continuations correctly classified at the stated threshold. **PPV** and **NPV** describe the fraction correct among predictions of each label. **Balanced accuracy** averages sensitivity and specificity. **MCC** summarizes agreement of binary predictions with outcomes. Five-bin calibration error averages absolute prediction–observation differences across fixed probability bands. The 0.50 classification threshold is descriptive.
- **Hazard ratio** is a relative instantaneous ending rate among episodes still ongoing. The Cox model reports the association per **0.10 higher density**, with patient clustering and cohort-specific baseline rates. That association and held-out AUROC answer separate questions.

## Show these two density figures after explaining the labels

- **Slide 18, 90 minutes after AF starts.** On the right, look at density **0.80**. Of the 122 episodes with an observed ending by 90 minutes, **58 (48%)** had recent density at or below 0.80. Of the 219 episodes seen beyond 90 minutes, **55 (25%)** were at or below 0.80. The denominator is the number of episodes in each curve. Five pre-onset and ten recent outcomes were unknown and are out of the curves. [Relabeled 90-minute figure](../figures/chris_density_by_90min_outcome.pdf)
- **Slide 19, two and six hours after AF starts.** The top cutoff is **2 hours after AF onset** and the bottom cutoff is **6 hours after AF onset**. Only episodes observed continuing beyond minute 30 are eligible. The solid curve is **ended by cutoff**, including confirmed endings exactly at the cutoff. The dashed curve is **observed continuing beyond cutoff**. Episodes with indeterminate outcomes are counted on the panel and left out of both curves. [Relabeled two- and six-hour figure](../figures/chris_density_by_2h_6h_outcome.pdf)

The right panels can include episodes with zero AF before onset because the first 30 minutes of the current run add AF time. At the 90-minute cutoff, comparing both windows on the same 191 episodes gave descriptive AUROC **0.575 before onset** and **0.549 through minute 30** for ranking continuation by density. Read the wider visual separation in the recent panel with that eligibility difference in mind.

## Table 1 · Who contributed the data?

| Characteristic | IRIDIA-AF | LTAFDB | SHDB-AF |
|---|---:|---:|---:|
| Source recordings / people | 167 / 152 | 84 / 84 | 98 / 93 |
| Eligible recordings / people | 46 / 44 | 48 / 48 | 45 / 42 |
| Eligible episodes | 140 | 2,364 | 551 |
| Age at eligible recording, median (IQR), years | 73 (66–79), n=44 | Unavailable | 72 (65.5–78.8), n=42 |
| Female, n / available | 19 / 44 (43%) | Unavailable | 17 / 42 (40%) |
| Recorded AF type, paroxysmal / persistent | Unavailable | Unavailable | 36 / 6 |
| Prior ablation, n / available | Unavailable | Unavailable | 12 / 42 |
| Source recording length, median (IQR), hours | 24.0 (24.0–48.0) | 24.0 (23.8–24.6) | 24.0 (23.9–24.0) |
| Eligible episodes per patient, median (IQR) | 2.5 (1–4) | 17 (4–61.5) | 4.5 (2–11) |
| Prior six-hour burden, median (IQR) | 19.1% (2.8–44.4) | 57.5% (10.3–92.6) | 61.1% (2.4–89.5) |
| Prior six-hour density, median (IQR) | 0.998 (0.947–1.000) | 0.579 (0.414–0.869) | 0.912 (0.757–0.991) |
| Median observed index episode duration, minutes | 10.26 | 0.46 | 0.74 |
| Ended by 1 hour / observed continuing / indeterminate | 94 / 44 / 2 | 2,298 / 58 / 8 | 518 / 33 / 0 |

Age, sex, AF type, and prior ablation summarize each person's earliest eligible recording. IRIDIA-AF age and sex were joined from the original metadata by recording and verified against patient identifiers. The older metadata audit used SHDB-specific field names. Burden, density, and observed index duration are episode-level summaries. Duration can be right-censored. No clinical characteristics entered the common prediction model. Say explicitly that patients contributed repeated episodes and that missing clinical variables were not measured uniformly across cohorts. [Aggregate characteristics and denominators](../tables/chris_meeting_cohort_characteristics.csv) · [Source inventory](../tables/dataset_inventory.csv)

## Primary results

The adjusted hazard ratio for annotation-defined offset was **1.07 per 0.10 higher density** (95% CI 1.02–1.12). This is a rate association from a Cox model. The prediction question is whether adding density reduces error on held-out episodes. That comparison gave the small AUROC gain in the density plot.

| Held-out cohort | Last-duration change in Brier (95% interval) | Last-duration change in AUROC |
|---|---:|---:|
| IRIDIA-AF | −0.0330 (−0.0624 to −0.0066) | +0.036 |
| LTAFDB | −0.0012 (−0.0026 to +0.0001) | +0.040 |
| SHDB-AF | −0.0061 (−0.0120 to −0.0011) | +0.051 |

Lower Brier means smaller squared probability error. In IRIDIA-AF, average predicted termination risk changed from **90.1% to 83.1%**, versus **67.4% observed**. That calibration gap is worth showing. These cohorts were revisited during development, and the intervals are exploratory. The frozen last-duration model has yet to be tested on a fresh cohort. [Baseline density results](E03_preceding_density_and_termination.md) · [Last-duration results and 14 metrics](../refine-logs/PRIOR_EPISODE_RESULTS.md)

## Longer horizons and lookbacks

**Lookback** is how much rhythm history enters the model. **Prediction time** is when we issue the forecast. **Outcome cutoff** is when we check whether the episode has ended. Both prediction times and outcome cutoffs are expressed relative to AF onset.

| Question | Data support | Interpretation |
|---|---|---|
| Should the onset prediction use 12 or 18 hours of history? | 6 vs 12 hours matched **1,900 episodes / 105 patients**. 6 vs 18 hours matched **914 / 69**. | All direct one-hour Brier-change intervals included zero. The longer histories changed density substantially, with no consistent probability gain. |
| What about a 24-hour history? | **44 episodes / 13 IRIDIA-AF patients** in the within-cohort matched onset test. | No reliable onset gain. The 30-minute subset had just **27 episodes and seven observed endings**, so its favorable longer-history point estimates are exploratory. |
| Does prediction improve once AF has lasted 30 minutes? | **196 episodes / 92 patients**, with 91 endings over the next hour, 100 continuing, and five indeterminate. | The last-duration gain seen at onset did not clearly recur. |
| What happens if the outcome is farther from onset? | At 2 h, pre-onset **106 ended / 84 ongoing / 6 unknown** and recent **149 / 190 / 12**. At 6 h, pre-onset **163 / 21 / 12** and recent **249 / 77 / 25**. | Each panel starts with episodes still going at minute 30. Pre-onset and recent have different eligibility. These curves describe density by later outcome. A separate six-hour forecast had too few ongoing controls per cohort. |

[Longer-lookback models and support](AMBULATORY_LONGER_LOOKBACK_ABLATION.md) · [Longer outcome-cutoff counts](../tables/landmark_longer_horizons_support.csv)

## Backup figures and answers

| If Chris asks | Show | Interpretation |
|---|---|---|
| How often is density near one? | [Density distributions](../figures/density_distributions.pdf) and [episode architecture](../figures/density_episode_architecture.pdf) | 306 of 448 calculable six-hour windows were at least 0.99, including 46 with several runs. The ceiling limits discrimination. |
| Why does density track fewer endings in the same window? | [Offsets per AF hour](../figures/density_offset_rates.pdf) | 0.54 vs 7.48 per AF hour above versus below the density cutoff. Both measures come from the same episode boundaries. |
| Is the association robust to timing and rhythm labels? | [Rhythm-definition and delayed-entry forest](../figures/onset_rhythm_sensitivity_forest.pdf) | The estimate weakens when analysis starts after six minutes and varies under alternate annotations. |
| Why does the recent landmark panel look stronger? | [Original outcome distributions](../figures/landmark_terminators_and_persisters.pdf) and [burden-matched checks](../figures/landmark_by_burden.pdf) | Recent density includes the first 30 minutes of the episode, and the panels have different eligible episodes. The larger raw separation does not establish a better forecast. |
| Did model architecture or shorter lookbacks solve this? | [Model form](DENSITY_INTEGRATION_ABLATION.md), [lookback and coverage](AMBULATORY_HISTORY_ABLATION.md), and [time bands and lengths](AMBULATORY_HISTORY_STRUCTURE_ABLATION.md) | Alternative ways of adding density yielded no reproducible gain. The simplest onset comparison is easiest to interpret. |
| Does density predict another episode after an end? | [Recurrence curves](../figures/recurrence_after_offset.pdf) | The six-minute recurrence association reversed direction after adjustment. This is a different outcome. |
| Is density stable across windows, annotation rules, and repeat recordings? | [Annotation agreement](../figures/density_annotation_agreement.pdf) and [repeatability findings](E06_density_reliability.md) | Density changes with window choice and missing rhythm. Only a few patients could contribute comparable repeated measurements. |
| Could cumulative AF time misstate continuous episode duration? | [Separate six-hour Holter comparison](../../entrench_af/reports/publication_figures/hrs/HRS_2027_Six_Hour_Windows_Review.pdf) | Of 142 windows with at least six total AF hours, 25 had no continuous six-hour episode. Show this only when discussing the separate daily-burden reconstruction question. |

**Decision to ask Chris for.** Does the last completed episode's duration justify an independent validation study at onset, and which cohort has enough adjudicable rhythm annotations to test it? If the priority is the current density abstract, the cohort-holdout results support a narrower conclusion about the limited incremental value of density. [Frozen-model evaluation protocol](../refine-logs/PRIOR_EPISODE_EXTERNAL_VALIDATION_PROTOCOL.md)

## Age and sex sensitivity

The original ambulatory models had no age or sex terms. The matched two-cohort refits and subgroup denominators are in the [age and sex sensitivity report](AMBULATORY_AGE_SEX_SENSITIVITY.md).
