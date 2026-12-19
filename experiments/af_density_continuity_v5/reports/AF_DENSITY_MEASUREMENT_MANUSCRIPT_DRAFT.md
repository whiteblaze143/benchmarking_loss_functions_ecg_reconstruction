# Observation Duration, Reproducibility, and Prognostic Value of Atrial Fibrillation Density Across Continuous Electrocardiographic Recordings

**Manuscript draft for author review.** This draft keeps the three continuous Holter cohorts and the separate Zenodo longitudinal cohort distinct. Study-specific denominators are used throughout. Names, affiliations, ethics approvals, funding, and author contributions must be completed from study records before submission.

## Abstract

### Background
Atrial fibrillation (AF) density summarizes how AF time is arranged within a fixed observation window relative to total AF burden. Its use as a patient-level phenotype or prognostic marker assumes that estimates are sufficiently stable across monitoring durations and repeated windows. These assumptions have not been established for continuous ambulatory ECG recordings.

### Objectives
To assess how AF density depends on observation duration, whether it is reproducible across independent windows, and whether it adds prognostic information beyond conventional AF history.

### Methods
We analyzed continuous ambulatory ECG data from three annotated Holter cohorts: IRIDIA-AF (167 recordings, 152 patients), SHDB-AF (98 recordings, 93 patients), and LTAFDB (84 recordings, 84 patients), totaling 349 recordings from 329 patients and 10,981.8 monitoring hours. We evaluated AF-density measurement properties and prior cohort-specific AF episode analyses without pooling patient-level estimates across databases. In a separate exploratory longitudinal analysis, 39 Zenodo ECG timelines were assessed for density convergence over 6–144-hour windows, repeated-window reliability, missing-rhythm sensitivity, conditional temporal specificity, and prognostic value. Reliability was estimated with patient-level clustering. A fixed 0–48-hour to 48–96-hour future-burden model was not fit because its prespecified support criterion was not met.

### Results
In Zenodo, under 95% known-rhythm coverage and unknown time assigned as non-AF, median patient-level absolute error relative to each patient's full-record density was 0.201 at 6 hours and 0.006 at 144 hours; rank correlation rose from 0.44 to 0.97. The full-record comparator shared observations with longer windows and was not a biological reference. Strict complete-coverage density ICC(1,1) was 0.36 (95% CI, -0.15 to 0.53; 18 patients) at 6 hours and 0.46 (-0.00 to 0.94; 12 patients) at 12 hours; only three patients contributed at 24 hours, and longer windows were not estimable. At 48 hours, the 95%-coverage ICC was 0.61 (0.30 to 0.82; 19 patients) when unknown time was assigned as non-AF and 0.36 (0.01 to 0.58; 33 patients) when assigned as AF. In a corrected conditional-surrogate analysis, observed density exceeded the specified gap-placement reference in 9 of 11 patient means, but adding density did not improve patient-grouped prediction error over conventional episode history (528 histories, 11 patients). In existing paired training-cohort refits, adding Zenodo did not show a density-specific discrimination gain in IRIDIA, LTAFDB, or SHDB; all difference-in-differences intervals included zero. The fixed-horizon future-burden model had zero strictly eligible patients and one landmark-AF patient in each relaxed-coverage scenario.

### Conclusions
AF density varies with observation duration and handling of unknown rhythm. The available data do not establish its reproducibility as a stable patient-level phenotype or its incremental prognostic value beyond conventional AF history. Longer observation improved agreement with an available full-record summary, but this does not identify a clinically sufficient monitoring duration. Independent, adequately supported longitudinal cohorts are needed before clinical prognostic use.

**Keywords:** atrial fibrillation; AF burden; AF density; ambulatory electrocardiography; reproducibility; monitoring duration; prognosis

## Introduction

AF burden is commonly summarized as the proportion of monitored time spent in AF. A measure of temporal concentration can further describe whether a given amount of AF occurs in a small number of longer episodes or is distributed among shorter episodes. Charitos and colleagues introduced AF density as a within-window summary of this temporal arrangement. Density is conditional on burden: it is undefined when a window contains no AF or continuous AF and does not, by itself, encode episode order or direction.

The clinical interpretation of any window-based AF summary depends on the observation period. Short monitoring can capture only part of a patient's rhythm history. Estimates from longer periods may agree more closely with the full-record summary simply because they include more of the same observations. Agreement with a full recording therefore does not establish test–retest reliability, biological stability, or an optimal monitoring duration. These are separate questions.

We evaluated AF density as a measurement and candidate prognostic feature across continuous ECG recordings. The original Holter cohorts were retained as three separate datasets for their existing measurement and episode analyses. Zenodo supplied a distinct 39-record multiday cohort for longitudinal duration, reliability, missing-rhythm, and exploratory prognostic analyses. We asked whether density estimates move toward a within-record reference as observation duration increases, whether density repeats across nonoverlapping windows, whether observed temporal arrangements differ from a constrained reference preserving burden and episode composition, and whether density improves prediction beyond conventional episode history. We did not treat a failure to establish incremental value as evidence of equivalence.

## Methods

### Design and data sources

This was a retrospective analysis of annotated continuous ECG recordings. The original Holter cohorts comprised IRIDIA-AF, SHDB-AF, and LTAFDB. The reconciled analysis inventory contained 349 rhythm-annotated recordings from 329 patients: 167 recordings/152 patients in IRIDIA-AF, 98/93 in SHDB-AF, and 84/84 in LTAFDB. Total monitoring time was 10,981.8 hours. Repeated recordings within a patient were retained where present, while patient counts were calculated within cohort. Database-specific analyses were not pooled as if patients or annotation procedures were exchangeable.

The longitudinal Zenodo analysis used an existing mapped timeline for 39 ECG recordings. AF label polarity was confirmed as `AF_annotation=0` for non-AF and `AF_annotation=1` for AF. The timeline used one-based QRS indices at a nominal 500 Hz; an annotation spanned adjacent QRS indices. Intervals with missing rhythm labels, missing ECG overlap, recording-edge uncertainty, or RR intervals over 10 seconds remained unknown. The clinical workbook's 39 numeric patient identifiers mapped one-to-one to ECG filename stems 001–039. Zenodo results were analyzed separately from the three Holter cohorts.

### AF density and related measures

AF burden was the proportion of the observation window annotated as AF. Canonical AF density was calculated using the Charitos definition implemented in the project analysis code and was evaluated only when AF burden was strictly between zero and one. Density was interpreted as temporal concentration conditional on burden, not as a replacement for burden or episode history. The continuous-Holer measurement analyses also examined continuity and time-resolution sensitivity; no measure was treated as a biological gold standard.

### Observation-duration comparison

For each Zenodo record, shifted windows from 6 to 144 hours were compared with that record's full-record density. Candidate windows began hourly and overlapped. Windows required at least 95% known-rhythm coverage. In the primary missing-rhythm scenario, unknown time was assigned as non-AF; a separate analysis assigned it as AF. We summarized candidate-window errors within patient before summarizing across patients. We report the Spearman correlation between the full-record density and patient-level median window density. Since longer windows share more observations with the full-record comparator, these estimates measure convergence toward an available within-record summary rather than agreement with independent truth. Consecutive nonoverlapping windows were also examined as a placement sensitivity.

### Reproducibility

Nonoverlapping blocks were formed from recording start. Charitos density was calculated for mixed-rhythm blocks with complete known coverage; zero-AF and continuous-AF blocks have undefined density. We estimated one-way random-effects, single-measure ICC(1,1) using all eligible blocks and resampled patients for confidence intervals. Sensitivity analyses allowed at least 95% known-rhythm coverage and separately assigned unknown time to non-AF or AF. Because these assumptions change both density and eligibility, results are reported by scenario and are not interpreted as bounds on the unknown rhythm.

### Conditional temporal specificity and prediction

A six-hour pre-onset history was eligible when rhythm was fully observed, density was defined, and at least two AF episodes occurred. For each history, 250 surrogate layouts redistributed non-AF gaps using a symmetric Dirichlet reference while preserving observation duration, total AF time, episode count, individual episode durations, and longest duration. Two restricted references additionally preserved the left-edge AF state or anchored the immediately preceding AF episode and its recovery gap. The endpoint was duration of an AF episode until the next non-AF interval. The adjacency rule selected the immediately succeeding interval only.

Patient-grouped five-fold cross-validation compared conventional episode history with versions adding density or surrogate scores. Outcome was log episode duration. Error summaries were first calculated within patient; uncertainty for model contrasts used patient bootstrap resampling. This analysis was exploratory and contained repeated histories from only 11 patients.

### Prognostic analyses

Existing paired patient-cluster refits evaluated whether adding Zenodo to training changed discrimination in the three held-out original cohorts. For each held-out cohort, the density-specific contrast was the difference between the density increment with Zenodo added and the density increment without Zenodo, calculated within paired bootstrap draws. No new model refits were run for this contrast.

A separate prespecified fixed-window analysis would have related density in [0,48 h) to AF burden in [48,96 h). It was not fit. The support gate required adequate representation of landmark rhythm states; the strict sample had zero eligible patients, and each relaxed 95%-coverage scenario contained only one patient in AF at the landmark. The landmark and outcome horizon were retained.

The exploratory lagged fixed-effects analysis tested within-patient recent 24-hour density associations, not incremental value from personalization. Subtracting a fixed patient-specific 48-hour baseline cancels under within-patient centering. Numerically, the equivalent parameterizations matched to within 2.5 × 10⁻¹⁴ across the 20 estimable combinations. Accordingly, no personalized-baseline effect is claimed.

### Statistical reporting

All patient-level resampling treated patients as the independent units. Analyses with small patient counts are described as exploratory, and wide intervals are retained. No pooled inferential estimate combines the three Holter cohorts with Zenodo. No equivalence margin was prespecified, and non-significant or imprecise contrasts are not interpreted as equivalence. Aggregate outputs and analysis versions are listed in the project evidence matrix and correction log.

## Results

### Cohort overview

The original-cohort measurement dataset included 349 rhythm-annotated recordings from 329 patients and 10,981.8 hours of ECG: 167 recordings from 152 IRIDIA-AF patients, 98 from 93 SHDB-AF patients, and 84 from 84 LTAFDB patients. The separate Zenodo longitudinal dataset contained 39 mapped ECG timelines. Cohort-specific eligibility varied across analyses and is reported with each estimate; recording counts should not be substituted for patient counts.

### Density estimates depended on observation duration

With unknown time assigned to non-AF, median patient-level median absolute error relative to each patient's full-record density decreased from 0.201 at 6 hours (35 patients) to 0.006 at 144 hours (30 patients). Rank correlation increased from 0.44 (95% CI, 0.08–0.69) to 0.97 (0.89–0.99). When unknown time was assigned to AF, median error was 0.289 at 6 hours and 0.049 at 144 hours, with correlations of 0.46 and 0.88, respectively. In the disjoint-window analysis, median error under unknown-as-non-AF decreased from 0.198 at 6 hours to 0.006 at 144 hours; patient eligibility changed by duration.

These comparisons show convergence toward the available full-record summary. They do not establish the duration needed to estimate a patient's longer-term rhythm, because the reference contains the same recording observations and the eligible patients differ by duration.

### Independent-window reliability was uncertain

Under strict complete coverage, density ICC(1,1) was 0.36 (95% CI, -0.15 to 0.53; 18 patients) at 6 hours, 0.46 (-0.00 to 0.94; 12 patients) at 12 hours, and 0.17 (-1.00 to 0.38; 3 patients) at 24 hours. It was not estimable at 48 or 72 hours. At 48 hours with 95% coverage, ICC was 0.61 (0.30 to 0.82; 19 patients) with unknown time assigned to non-AF and 0.36 (0.01 to 0.58; 33 patients) with unknown time assigned to AF. In the first adjacent-pair analysis, only 9 patients contributed at 6 hours and 5 at 12 hours; estimates were imprecise. Taken together, these data do not establish density as a reproducible patient-level phenotype.

### Temporal arrangements differed from the constrained surrogate reference, but prediction did not improve

The corrected adjacency analysis included 528 histories from 11 patients, compared with 494 histories in the original run. The 34 additional histories arose because the previous matching rule could select an AF interval several seconds from the episode boundary; the corrected rule required the immediate non-AF successor. The primary observed-minus-surrogate density standardized score averaged 1.687 (95% patient-bootstrap interval, 0.951–2.465), with positive patient means in 9 of 11 patients. The result is conditional on the selected gap-placement reference.

Conventional history achieved mean patient-level cross-validated RMSE of 2.125 log-seconds. Adding density yielded RMSE 2.134, a paired change of +0.009 (95% patient-bootstrap CI, -0.055 to 0.079). Adding the primary surrogate score yielded RMSE 2.121, change -0.004 (-0.071 to 0.068). These estimates are inconclusive; the sample is too small to rule out useful or harmful incremental value.

### Zenodo did not show a density-specific training gain

Across the existing 100 paired M03 refit draws per held-out cohort, the density-specific AUROC difference-in-differences was +0.009 (95% draw interval, -0.032 to 0.088) for IRIDIA, +0.006 (-0.031 to 0.076) for LTAFDB, and +0.006 (-0.023 to 0.039) for SHDB. Every interval included zero. Point estimates for adding Zenodo to conventional models without density were also positive, so the overall training-cohort changes cannot be attributed specifically to density.

### Fixed-horizon burden prognosis was not estimable under the planned design

For the fixed [0,48 h) to [48,96 h) design, zero patients met strict complete-coverage eligibility. The 95%-coverage unknown-as-non-AF and unknown-as-AF scenarios retained 21 and 32 patients, respectively, but each included only one patient in AF at the 48-hour landmark. The prespecified support criterion failed, and no outcome model was fit.

## Discussion

In these continuous ECG data, AF density behaved as an observation-window-dependent summary. Longer windows more closely matched the full-record value, but that comparison partly reflects shared observations. Independent-window estimates were imprecise and became unestimable at longer durations under strict coverage. Unknown-rhythm assumptions changed both density values and who could contribute.

Observed temporal arrangements differed from a constrained gap-placement reference that preserved AF burden and episode-duration composition. This supports a limited mathematical conclusion: the observed arrangement was not typical of that specified reference in the small Zenodo sample. It does not establish that density provides clinically useful information. Density did not improve patient-grouped prediction error over conventional episode history, and the available incremental discrimination contrasts for adding Zenodo were inconclusive.

The primary implication is measurement validity. The evidence does not establish AF density as a stable patient trait or an independent prognostic biomarker. This is not evidence that density has no prognostic value: the analyses were underpowered at the patient level, and no equivalence margin was tested. The fixed-horizon burden analysis could not answer its planned question because the observed cohort did not support adjustment across landmark rhythm states. Moving the landmark or changing the outcome horizon would define a different study.

### Limitations

The Zenodo analysis involved 39 mapped recordings, and key repeated-window and conditional prediction analyses had much smaller effective patient samples. Rhythm coverage and eligibility varied with duration and imputation. The full-record density was a within-record comparator, not an independent biological standard. The surrogate result depends on its declared gap-placement distribution. The fixed-window prognostic model was not estimable under the prespecified support rule. The three Holter cohorts and Zenodo used different annotation and acquisition processes and were not pooled for inference. AF label polarity was confirmed, while rhythm taxonomy, unknown intervals, signal quality, and multiday clock drift remain measurement considerations. Prior outcomes in these datasets had been examined; all new prognosis-related results are retrospective and exploratory.

### Conclusion

AF density captures temporal concentration conditional on AF burden, but its patient-level reproducibility and incremental prognostic value remain unestablished in these continuous ECG cohorts. Observation duration and handling of unknown rhythm materially affect estimates. Clinical use requires independent longitudinal evaluation with prespecified monitoring periods, adequate repeated observations, and sufficient support for the intended prognostic contrast.

## Proposed figures and tables

1. **Cohort and analysis flow:** create a manuscript-specific flow diagram distinguishing the three annotated Holter cohorts (349 recordings, 329 patients) from the Zenodo cohort (39 recordings) and displaying analysis-specific denominators. The existing V5 flow figure addresses a different study and should not be reused unchanged.
2. **Duration convergence:** `experiments/af_density_longitudinal_phenotype/figures/figure2_duration_convergence.png` plots patient-level error and bootstrap intervals under both unknown-rhythm assumptions.
3. **Reliability:** `experiments/af_density_longitudinal_phenotype/figures/figure3_density_reliability.png` plots ICC estimates and intervals by duration; non-estimable estimates are omitted. The report supplies their denominators. Source: `zenodo_reliability_multimetric_summary.csv`.
4. **Conditional specificity and prediction:** `experiments/af_density_longitudinal_phenotype/figures/figure4_conditional_specificity_prediction.png` shows the observed-minus-surrogate residual and patient-grouped RMSE change, with the 11-patient denominator.
5. **Matched missing-rhythm sensitivity:** `experiments/af_density_longitudinal_phenotype/figures/figure5_matched_imputation.png` shows paired density differences on the same partial-unknown windows.
6. **Incremental training contribution:** `experiments/af_density_longitudinal_phenotype/figures/figure6_density_specific_increment.png` plots the paired difference-in-differences for the three held-out cohorts. Source: `zenodo_density_specific_increment_did_v1.csv`.

Suggested tables: cohort inventory; duration-specific convergence and eligibility; independent-window reliability; conditional-surrogate prediction; density-specific Zenodo contrast; fixed-window feasibility and failure of support gate. Do not present a single pooled result across databases.

## Items to complete before submission

- Confirm author list, affiliations, corresponding author, ethics approvals/waivers, data-use terms, funding, and conflict-of-interest statements from institutional records.
- Select a target journal and conform to its word count, abstract headings, figure specifications, and reference style.
- Generate manuscript-specific figures from the cited aggregate outputs, with patient counts and confidence intervals visible; do not reuse a figure whose underlying analysis does not match this manuscript.
- Conduct a final numeric cross-check against versioned aggregate outputs and have the clinical investigators review the interpretation.

## References

1. Charitos EI, Stierle U, Ziegler PD, et al. A comprehensive evaluation of rhythm monitoring strategies for the detection of atrial fibrillation recurrence: insights from 647 continuously monitored patients and implications for monitoring after therapeutic interventions. *Circulation*. 2012;126:806–814. doi:10.1161/CIRCULATIONAHA.112.098079.
2. Charitos EI, et al. Atrial fibrillation density: a novel measure of atrial fibrillation temporal aggregation for the characterization of atrial fibrillation recurrence pattern. *Applied Cardiopulmonary Pathophysiology*. 2013;17:3–10.
3. Butkuvienė M, et al. Characterization of atrial fibrillation episode patterns: a comparative study. *IEEE Transactions on Biomedical Engineering*. 2024;71(1):106–113. doi:10.1109/TBME.2023.3293252.
4. Rosman J, et al. Atrial fibrillation density as a biomarker for ischaemic stroke risk prediction. *European Heart Journal*. 2026;47:5112–5124. doi:10.1093/eurheartj/ehag203.
