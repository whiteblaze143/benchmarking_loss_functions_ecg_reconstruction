# Independent SVD replay of the frozen HC3 calibration

Date: December 17, 2026. This is a separate implementation cross-check of the frozen SAP 11E simulation, not an external review or a protocol amendment.

## Method

`scripts/verify_synthetic_calibration_independent.py` replayed the 27 frozen cells using seed `20261212` and 2,000 attempts per cell. It independently implemented the eligibility criteria, SVD least-squares fit, HC3 standard error, confidence interval, and summary aggregation. For each generated dataset, the independent eligibility result was compared with `scripts/02_build_blinded_manifest.py`'s frozen gate. No random draws were added or removed relative to the frozen generator. The separate cell-level output is `synthetic_calibration_independent_check.csv`; the original output was not changed.

## Results

- All 54,000 attempts were replayed across 27 cells.
- Independent and frozen gate eligibility disagreed on 0 datasets.
- Accepted and valid replicate counts matched exactly in all 27 cells.
- Maximum absolute differences were 6.1e-15 for bias, 5.33e-15 for RMSE, 0 for coverage, 0 for rejection, and 2.84e-14 for mean confidence-interval width.
- The original support result is unchanged: 18/27 cells had at least 500 valid replicates; all nine setting-2 cells remained below 500 (17–61 valid replicates).

## Interpretation and limits

This replay independently reproduces the frozen run's gate decisions and numerical summaries within floating-point precision. It is an in-repository implementation check using the same frozen configuration, random-number generator, and scientific Python environment; it is not an external reviewer or investigator sign-off. It does not change the SAP attempt count or count the later collinear top-up toward qualification. The nine prespecified cells remain unsupported, so HC3 calibration qualification remains incomplete.
