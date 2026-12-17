# Heart Rhythm abstract implications

The existing `experiments/entrench_af/reports/HRS_2027_Abstract.md` addresses daily aggregation of AF duration. The present multiday clinical phenotype and electrophysiology study asks a different question and should not silently replace that abstract. The draft below is a working candidate for the current study, not a submission-ready abstract. Conference-specific format and limits, author approval, annotation provenance, and final analysis selection remain to be checked.

## Working candidate: prior episode outcomes and subsequent AF termination

**Background:** Previous AF episodes may contain information about whether a subsequent episode will terminate. Patients with more observed monitoring time also have more opportunities to accumulate prior episodes.

**Objective:** To test whether prior termination outcomes add predictive information beyond the amount of observed episode history.

**Methods:** We studied 734 AF episodes from 217 patients in four cohorts. At a six-minute episode landmark, models predicted termination within the next 60 minutes. A history-depth model included observed recording duration and counts of prior eligible episodes and resolved outcomes. We compared it with a model that also included the number of prior terminations and a smoothed prior termination probability. The smoothing prior was estimated in training data. We evaluated two prediction models by holding out each cohort in turn. AUROC was averaged across cohorts; paired patient-bootstrap intervals used fixed held-out predictions.

**Results:** For the first model, adding prior termination outcomes increased cohort-averaged AUROC from 0.706 to 0.734, a difference of 0.029 (95% interval 0.002 to 0.050). For the second model, AUROC increased from 0.711 to 0.723, a difference of 0.012 (−0.016 to 0.043). A depth-matched shuffle of prior outcome counts produced smaller median increments, but did not preserve every patient's chronological history.

**Conclusion:** Prior termination outcomes were associated with improved cohort-held-out prediction in one model after accounting for observed history depth. The result requires confirmation with model-refitting uncertainty and independently verified annotations; it does not establish causation.

## Evidence and decision points

- Values and sample: `HISTORY_DEPTH_COMPARISON.md`, `results/history_depth_prediction.csv`, and `results/history_depth_contrasts.csv`. The interval is conditional on fixed predictions, not a full model-refit interval.
- The four-cohort analysis uses a provisional interpretation of the Zenodo rhythm codes. Author clarification and blinded annotation review remain outstanding; see `ZENODO_ANNOTATION_REVIEW.md`.
- The shuffle is a descriptive control, not a calibrated permutation test; it can disrupt within-patient chronology. Avoid calling the result an independent causal effect of prior outcomes.
- Candidate ECG rates have not been independently validated, and the quality-selected samples are small. Do not add an electrophysiology prediction claim to this draft.
- The history-depth plot is a candidate supporting figure; the final figure and its population must match the final abstract. Formal HRS submission requirements have not been verified.
