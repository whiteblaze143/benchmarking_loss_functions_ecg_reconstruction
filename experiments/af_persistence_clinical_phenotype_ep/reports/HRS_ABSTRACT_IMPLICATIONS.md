# Heart Rhythm abstract implications

The existing `experiments/entrench_af/reports/HRS_2027_Abstract.md` addresses daily aggregation of AF duration. The present multiday clinical phenotype and electrophysiology study asks a different question and should not silently replace that abstract. The draft below is a working candidate for the current study, not a submission-ready abstract. Author approval, annotation provenance, final analysis selection, and portal validation remain outstanding. See the submission guidance below.

## Working candidate: prior episode outcomes and subsequent AF termination

**Title:** Prior Episode Outcomes and Prediction of Atrial Fibrillation Termination

**Background:** Previous AF episodes may contain information about whether a subsequent episode will terminate. Patients with more observed monitoring time also have more opportunities to accumulate prior episodes.

**Objective:** To test whether prior termination outcomes add predictive information beyond the amount of observed episode history.

**Methods:** We studied 734 AF episodes from 217 patients in four cohorts. At a six-minute episode landmark, models predicted termination within the next 60 minutes. A history-depth model included observed recording duration and counts of prior eligible episodes and resolved outcomes. We compared it with a model that also included the number of prior terminations and a smoothed prior termination probability. The smoothing prior was estimated in training data. We evaluated regularized discrete-time logistic regression and a neural logistic-hazard model by holding out each cohort in turn. AUROC was averaged across cohorts. Paired patient-bootstrap intervals used fixed held-out predictions; a sensitivity refit both feature variants of each model in 399 patient-bootstrap draws.

**Results:** For logistic regression, adding prior termination outcomes increased cohort-averaged AUROC from 0.706 to 0.734, a difference of 0.029 (95% fixed-prediction interval 0.002 to 0.050; patient-refit interval −0.009 to 0.079). For the neural model, AUROC increased from 0.711 to 0.723, a difference of 0.012 (fixed-prediction interval −0.016 to 0.043; patient-refit interval −0.015 to 0.059). Both refit intervals included zero. A depth-matched shuffle of prior outcome counts produced smaller median increments, but did not preserve every patient's chronological history.

**Conclusion:** Prior termination outcomes gave a small cohort-held-out AUROC increase, but the patient-refit interval for logistic regression included zero. The findings require independent review of boundary timing and rhythm taxonomy, along with further validation; they do not establish causation.

## Evidence and decision points

- Values and sample: `HISTORY_DEPTH_COMPARISON.md`, `results/history_depth_prediction.csv`, and `results/history_depth_contrasts.csv`. The primary intervals condition on fixed predictions. Both M03 and M17 refitting sensitivities used 399 valid draws; both AUROC intervals include zero.
- The Zenodo `AF_annotation` polarity is confirmed as 0=non-AF and 1=AF. Author clarification of separate rhythm-taxonomy and boundary-timing details, and blinded review of the expanded strip sample, remain outstanding; see `ZENODO_ANNOTATION_REVIEW.md`.
- The shuffle is a descriptive control, not a calibrated permutation test; it can disrupt within-patient chronology. Avoid calling the result an independent causal effect of prior outcomes.
- Candidate ECG rates have not been independently validated, and the quality-selected samples are small. Do not add an electrophysiology prediction claim to this draft.
- The history-depth plot is a candidate supporting figure; the final figure and its population must match the final abstract. Its eligibility under the AI-assisted figure policy requires author and HRS review.

## Published HRS 2027 requirements checked December 17, 2026

The [current HRS presentation page](https://heartrhythm.com/present) announces that the general abstract deadline has been extended to Sunday, December 20 at 11:59 p.m. Eastern. The older [submission guidelines](https://heartrhythm.com/sites/default/files/2026-11/HRS2027%20Abstract%20Submission%20Guidelines%20and%20Checklist.pdf) still list December 16; the current extension supersedes that earlier date. Verify the portal before submission.

The guidelines set a 2,500-character limit including spaces, excluding the title. One figure and one table are permitted; each image costs up to 560 characters as determined by the portal, and captions also count. Figures must be presized PNG or JPG, RGB for color, at 72–300 dpi. The working body requires recounting in the portal after final wording, figure and caption selection. The portal is authoritative for the final count.

The guidelines require disclosure when generative AI or AI-assisted technologies were used in writing, and state that such technologies should be used only to improve readability and language. They prohibit AI-generated or AI-assisted creation or alteration of figures except when AI use is part of the research design or methods and is described. This project used AI assistance in analysis, writing, and figure code. The authors must review the full policy with HRS and determine whether the draft and any figure are eligible and what disclosure is required; no compliance attestation has been made. All coauthors must approve the submission.
