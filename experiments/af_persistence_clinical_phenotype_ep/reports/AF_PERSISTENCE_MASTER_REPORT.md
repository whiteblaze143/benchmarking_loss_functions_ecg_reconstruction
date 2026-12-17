# AF persistence: integrated evidence and outstanding work

This is a working synthesis of the corrected analyses, not a completed validation or a submission-ready claim. Its endpoint in the landmark prediction analyses is termination of an observed AF episode within the following 60 minutes, assessed after the episode has already lasted six minutes. In rhythm-transition analyses, termination means an annotated transition from AF to non-AF; non-AF is not necessarily sinus rhythm. Populations and validation schemes differ across analyses, so their estimates should not be treated as one pooled study.

## Measurement and correction

The parent fixed-baseline table mislabeled some patient-grouped internal results as leave-one-cohort-out (LOCO). The corrected replay executes actual cohort-held-out fits where the outcome support permits them. The parent also paired equal-cohort AUROC point estimates with pooled-episode bootstrap intervals. The replay matches the aggregation in the point estimate and interval; those intervals generally condition on already fitted predictions. The corrected full patient-cluster sandwich changes the uncertainty of the within–between density contrast. These are substantive changes to interpretation, not cosmetic relabeling. See the [correction ledger](CORRECTION_LEDGER.md), [multiscale uncertainty replay](PREDICTIVE_UNCERTAINTY_REPLAY.md), and [clustered Cox replay](CLUSTERED_MUNDLAK_REPLAY.md).

Zenodo v6 rhythm codes are provisionally interpreted as 0 for non-AF and 1 for AF. The available documentation did not establish the full code dictionary or the precise boundary alignment; the author query is unsent and the blinded clinical review has not been returned. Results using this cohort depend on that working interpretation. See [annotation review](ZENODO_ANNOTATION_REVIEW.md).

## Prediction and history

In four cohorts, the multiscale replay included 734 six-minute-landmark episodes from 217 patients. Across six model and feature comparisons, adding density to the conventional persistence baseline changed 60-minute AUROC by −0.021 to +0.006; all six corrected fixed-prediction 95% intervals included zero. The frozen feature definitions were retained for that replay. [Source](PREDICTIVE_UNCERTAINTY_REPLAY.md)

A separate, expanded history comparison used the same 734 episodes and 217 patients in each arm. After accounting for observed history depth and resolved prior outcomes, adding prior termination values changed held-out-cohort AUROC by +0.029 (95% patient-bootstrap interval +0.002 to +0.050) for one model and +0.012 (−0.016 to +0.043) for the other. These intervals condition on held-out predictions. Patient-refit sensitivities for both models used 399 draws: intervals were −0.009 to +0.079 for M03 and −0.015 to +0.059 for M17; both included zero. A depth-matched shuffle was descriptive and did not preserve every patient's chronological history. Neither analysis proves a causal role for prior termination behavior. [Source](HISTORY_DEPTH_COMPARISON.md)

In the baseline-only density comparison, 48-hour internal validation used 126 episodes from 26 patients and showed an AUROC change of +0.045 (−0.024 to +0.151); the same density addition under held-out-cohort evaluation changed AUROC by −0.046 (−0.290 to +0.244). The 72-hour internal estimate used a different sample of 90 episodes from 20 patients. Small samples, changing target populations, and prediction-conditional intervals limit the comparison. [Source](FIXED_BASELINE_PREDICTION.md)

The fixed-versus-rolling replay matches target episodes and folds within each window. At 48 hours it used 124 episodes from 25 patients; rolling burden and density versus fixed burden and density gave a held-out-cohort AUROC difference of −0.327 (−0.578 to −0.055), based on 2,180 valid patient-bootstrap draws. Internal and held-out-cohort results differ, and this comparison does not establish prospective performance. A separate shared-target analysis of baseline length used only 79 episodes from 13 patients; the paired 72-hour versus 48-hour AUROC interval included zero. [Sources](MATCHED_BASELINE_ROLLING.md), [aggregate contrasts](../results/matched_baseline_rolling_contrasts.csv)

Patient contributions are unequal. In one 48-hour internal comparison, the density increment was +0.047 in pooled episode AUROC but +0.0004 using patient-balanced weights; removing the three highest-contributing patients reduced the pooled increment to +0.005. These are sensitivity estimates with fixed folds, not external validation. [Source](PATIENT_INFLUENCE_REPLAY.md)

## Clinical context and rhythm dynamics

The 48-hour Zenodo clinical sensitivity fits had 16 patients in the rolling sample and 11 in the fixed-baseline sample before conservative medication filtering. Density estimates remained negative after adjustment for age, sex and documented rhythm-control listings, but these are exploratory associations with small patient counts. Listings do not establish administration or timing at an episode and cannot identify treatment effects. [Source](CLINICAL_MEDICATION_SENSITIVITY.md)

Confirmed AF-to-non-AF transition rates ranged from 0.21 per observed AF hour in IRIDIA to 3.14 in LTAFDB; patient-bootstrap intervals and corresponding non-AF-to-AF rates are reported separately. Cohort selection, annotation and episode fragmentation differ, so these rates cannot isolate biological differences. Unknown intervals do not create transitions. [Source](RECURRENT_TRANSITION_AUDIT.md)

The selected-entry frailty analysis corrects the likelihood for joint survival to episode entry. In the four-cohort six-minute landmark sample, the frailty estimate reached the zero-variance boundary. This does not rule out patient heterogeneity: the analysis conditions on selected episodes and does not model the clinical observation and episode-count processes jointly. [Source](LANDMARK_FRAILTY_AUDIT.md)

## Electrical measurements

Synthetic ECG tests found occasional accepted atrial-absent controls even for the two QRST-template methods; the T–Q method had many larger errors and false acceptances under the tested mixtures. Patient ECG windows have exploratory candidate measurements, but automatic checks are provisional and source QRS comparisons are not independent clinical adjudication. No incremental patient AFR prediction claim is supported until quality selection and independent review are addressed. [Sources](ATRIAL_FREQUENCY_SIMULATION.md), [candidate audit](EARLY_ECG_CANDIDATE_AUDIT.md)

## Remaining work before a final manuscript or abstract

- Reconcile Zenodo annotation semantics and complete independent blinded rhythm and ECG quality review.
- Complete the requested analysis, report, test and figure inventory against the full protocol; named outputs and scientific requirements cannot be inferred complete from this synthesis.
- Extend model-refitting uncertainty, calibration and transportability analyses where estimable; report failed or unsupported comparisons explicitly.
- Resolve clinical covariate timing and medication missingness before interpreting adjustment, and avoid causal treatment claims.
- Independently validate electrical measurements and investigate quality-selection effects before prognostic modeling.
- Reconcile each final table and figure to its source data, perform the aggregate-only public-output audit, and select an abstract claim that the completed evidence supports.
