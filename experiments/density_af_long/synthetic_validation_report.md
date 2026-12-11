# Synthetic qualification in progress

The SAP's clinical source mapping remains unresolved. The following preliminary work uses constructed data only. The Zenodo download is an explicit user-authorized deviation from the SAP acquisition order. No Zenodo patient file was opened for this work.

The initial HC3 simulation ran 2,000 draws in each of 27 settings. Gate-passing sample counts in the highly collinear design ranged from 17 to 61 per cell, below the SAP's 500-dataset minimum for informative calibration. Ordinary and saturated designs passed almost all replicates. This is an interim result. Gate implementation, simulation and independent verification require full review before protocol qualification.

Eighteen unit tests pass, including an independent statsmodels HC3 comparison and exhaustive eight-observation outcome-bound enumeration. An independent grid oracle now agrees within 0.001 for one standard two-run example. Near-saturation and the remaining required density examples have not yet been qualified. The full synthetic interval, regression, bootstrap, prediction and calibration suites remain incomplete.

The focused restricted wild-bootstrap null calibration completed 500 attempted datasets for each combination of n=20 or 39 and ordinary or saturated density. Each used 999 Rademacher draws. Gate-passing valid counts were 493, 493, 500 and 500, with observed rejection rates 0.0588, 0.0609, 0.0580 and 0.0440 respectively. The two n=20 cells fall just below the protocol's 500 passing-replicate threshold. A synthetic fixed-draw test agrees with an independent statsmodels implementation. The vectorized calibration generator and gate implementation still require independent verification.

Prediction isolation now has synthetic tests for held-out outcome mutation, exclusion of duplicate copies, and deterministic bootstrap resampling. Complete protocol qualification remains pending.

Added synthetic analytic checks for 0.001 and 0.999 AF occupancy, a mutation of all post-landmark beat times and labels, a beat exactly at the landmark, and the 2.000 versus 2.001 second outer-edge rule. The history reconstruction currently tests beat timestamps and rhythm labels only. Waveform-gap and quality-flag mutation and source-specific semantics remain unverified, so these tests do not establish full leakage protection.

Added synthetic interval overlay tests for waveform or quality exclusions and confirmed that changes entirely after the landmark do not affect historical features. Explicit zero- and one-based sample index conversions are tested. These operate on supplied synthetic exclusion intervals. The source-specific identification of invalid waveform and quality flags is not yet implemented or verified.

An outcome-blind feasibility function now checks patient uniqueness, the two landmark-state counts, raw and standardized design rank, density range, saturation counts, residual density SD, leverage, and residual degrees of freedom. Synthetic tests cover support failure, absent states, collinearity and duplicate patient IDs. Covariate overlap remains a qualitative review item. The 54,000 simulations were rerun with this gate. There were zero gate disagreements, and all original cell outputs were reproduced. Independent verification beyond this codebase remains open.

Fixed-window coverage now sums AF, known non-AF and unknown separately and rejects gaps in the supplied partition. Synthetic tests verify the 48-hour-style boundary and the partial outcome burden bounds.
