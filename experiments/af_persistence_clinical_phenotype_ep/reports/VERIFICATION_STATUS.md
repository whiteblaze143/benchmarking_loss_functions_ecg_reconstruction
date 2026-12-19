# Verification status

On the current study branch, the complete `experiments/af_persistence_clinical_phenotype_ep/tests` suite was run with the project virtual environment: 98 tests passed. One existing test emitted a NumPy `Mean of empty slice` warning in a missing-data case. The study SHA-256 manifest was also checked successfully.

The suite includes tests of clinical linkage, fixed-baseline and matched validation, censoring weights, clustered Cox calculations, patient resampling, rhythm segmentation, ECG eligibility and synthetic atrial-frequency processing. A passing suite verifies the cases implemented by those tests; it does not establish clinical accuracy, validate Zenodo rhythm-code semantics, or independently adjudicate ECG quality. The baseline-to-event and calibration plotting scripts were run and reconciled to aggregate results, but do not yet have dedicated independent mathematical tests.

Two additional tests independently check the landmark Kaplan–Meier calculation: a hand-calculated example with a tied event and censoring time and a horizon-boundary event, plus no-event and input-order checks against lifelines. Both pass. They do not independently test the random cluster resampling procedure.

The full suite was rerun after the horizon, suppression, and landmark additions: 104 tests passed. Four warnings were reported: two expected empty-slice warnings in missing-data cases and two scikit-learn penalty deprecation warnings from synthetic model fits. This rerun does not replace the outstanding clinical, annotation, and disclosure reviews.
