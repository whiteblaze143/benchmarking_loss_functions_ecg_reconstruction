# Synthetic qualification in progress

**Historical progress log.** The dated notes below describe earlier stages and are not the current authorization or test status. Amendment 1 permits restricted Stage A inspection. See `STAGE_A_SOURCE_PROVENANCE_REPORT.md` and `SYNTHETIC_QUALIFICATION_LEDGER.csv` for current status.

The SAP's clinical source mapping remains unresolved. The following preliminary work uses constructed data only. The Zenodo download is an explicit user-authorized deviation from the SAP acquisition order. No Zenodo patient file was opened for this work.

The initial HC3 simulation ran 2,000 draws in each of 27 settings. Gate-passing sample counts in the highly collinear design ranged from 17 to 61 per cell, below the SAP's 500-dataset minimum for informative calibration. Ordinary and saturated designs passed almost all replicates. This is an interim result. Gate implementation, simulation and independent verification require full review before protocol qualification.

Eighteen unit tests pass, including an independent statsmodels HC3 comparison and exhaustive eight-observation outcome-bound enumeration. An independent grid oracle now agrees within 0.001 for one standard two-run example. Near-saturation and the remaining required density examples have not yet been qualified. The full synthetic interval, regression, bootstrap, prediction and calibration suites remain incomplete.

The focused restricted wild-bootstrap null calibration completed 500 attempted datasets for each combination of n=20 or 39 and ordinary or saturated density. Each used 999 Rademacher draws. Gate-passing valid counts were 493, 493, 500 and 500, with observed rejection rates 0.0588, 0.0609, 0.0580 and 0.0440 respectively. The two n=20 cells fall just below the protocol's 500 passing-replicate threshold. A synthetic fixed-draw test agrees with an independent statsmodels implementation. The vectorized calibration generator and gate implementation still require independent verification.

Prediction isolation now has synthetic tests for held-out outcome mutation, exclusion of duplicate copies, and deterministic bootstrap resampling. Complete protocol qualification remains pending.

Added synthetic analytic checks for 0.001 and 0.999 AF occupancy, a mutation of all post-landmark beat times and labels, a beat exactly at the landmark, and the 2.000 versus 2.001 second outer-edge rule. The history reconstruction currently tests beat timestamps and rhythm labels only. Waveform-gap and quality-flag mutation and source-specific semantics remain unverified, so these tests do not establish full leakage protection.

Added synthetic interval overlay tests for waveform or quality exclusions and confirmed that changes entirely after the landmark do not affect historical features. Explicit zero- and one-based sample index conversions are tested. These operate on supplied synthetic exclusion intervals. The source-specific identification of invalid waveform and quality flags is not yet implemented or verified.

An outcome-blind feasibility function now checks patient uniqueness, the two landmark-state counts, raw and standardized design rank, density range, saturation counts, residual density SD, leverage, and residual degrees of freedom. Synthetic tests cover support failure, absent states, collinearity and duplicate patient IDs. Covariate overlap remains a qualitative review item. The 54,000 simulations were rerun with this gate. There were zero gate disagreements, and all original cell outputs were reproduced. Independent verification beyond this codebase remains open.

Fixed-window coverage now sums AF, known non-AF and unknown separately and rejects gaps in the supplied partition. Synthetic tests verify the 48-hour-style boundary and the partial outcome burden bounds.

## Status update (2026-12-11): synthetic qualification NOT complete; awaiting investigator review

**Source acquisition (deviation, see ACQUISITION_DEVIATION_LOG.md).** All 39 ECG MAT files, subject_info.xlsx and LICENSE.txt for Zenodo v6 are on disk and match published MD5s (manifest check: 41 rows, 0 failures, `scripts/00_verify_sources.py`, no file content parsed). No patient-level content has been opened. PPG was not downloaded.

**Tests.** 20/20 pytest tests pass. The new near-saturation/tiny multirun density oracle test initially failed at 1,000 cells (|diff|=0.021). Refinement shows the oracle's discretisation error converges linearly with grid spacing (0.021, 0.0022, 0.0002 at 1x/10x/100x), so this was oracle resolution, not an implementation error. The test now uses 100 cells per unit with tolerance 1e-3. The exact density was not changed.

**HC3 calibration (27 cells, 54,000 datasets, 0 gate disagreements).** 18 of 27 cells have at least 500 gate-passing datasets. In those, all 6 null cells have rejection within [0.025, 0.075] and all 18 have 95% coverage within [0.925, 0.975]. The nine collinear-design (setting 2) cells have only 17-61 gate-passing datasets, so they are uninformative per SAP 11E; this reflects the generator's design (residual density SD ~0.04), not a calibration result. They were not rerun with more draws or a modified generator.

**Wild bootstrap null calibration (999 draws).** Rejection rates 0.0588 / 0.0609 (n=20, settings 1/3; 493 gate-passing each, below 500) and 0.0580 / 0.0440 (n=39; 500 each), all within [0.025, 0.075]. Zero failed fits.

**Runtime.** HC3 simulation 22-49 s; wild calibration 2 s (logs in this directory). Memory was not measured.

**Still open.** Source annotation semantics (label codes, sample index origin, coverage, quality flags) are unresolved and unverified; waveform-gap/quality-flag identification for the real files is not implemented; independent (non-codebase) verification of the vectorized gate and generator is not done; the wild-calibration n=20 cells fall 7 datasets short of 500; no protocol changes are proposed. SHA256SUMS lists the files in this directory. Per the SAP, no real-data provenance stage or analysis proceeds until you review this report and approve.
