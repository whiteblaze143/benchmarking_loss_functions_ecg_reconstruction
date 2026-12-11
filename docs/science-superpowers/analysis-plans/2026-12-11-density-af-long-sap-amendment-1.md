# DENSITY-AF-LONG — SAP V1.0 Amendment 1 (qualification sequence)

Date: 2026-12-11. Recorded before any Zenodo MAT file was opened for structure inspection.

**Authorization (investigator).** Proceed to a restricted Stage A source-provenance inspection of the acquired Zenodo v6 ECG files, without waiting for a further round of generic synthetic testing. Basis: review of commit e64de5fe47007c01568dead7edd93b6c4584cef8 and an independent 54,000-dataset HC3 replication (SVD/pseudoinverse OLS, seed 20261211; reported null rejection 3.46–5.00%, informative-cell coverage 94.55–96.54%, 18/27 informative cells, collinear-design gate-passing counts 14–52). This supports restricted technical progression, not unconditional statistical qualification.

**What changes.** The SAP sequence "complete synthetic qualification, then acquire/inspect source" is amended to: Stage A source provenance proceeds in parallel with closing the remaining synthetic items. The data were already downloaded under the earlier logged deviation (ACQUISITION_DEVIATION_LOG.md).

**What does not change.** All hypotheses, the 48 h/48 h windows, outcome definition, models, research margin, feasibility thresholds and stopping rules in SAP V1.0.

**Permitted in Stage A.** MAT structure, dimensions, dtypes, header fields, sampling and timing fields, annotation code values and short technical examples needed to establish label semantics, file integrity, licensing.

**Prohibited in Stage A.** Future AF burden, patient-level exposure–outcome associations, label frequencies or AF occupancy, historical density distributions, the analysis manifest, any clinical statistical model, any prediction. Label meaning is never inferred from prevalence. Stage B (outcome-blind feasibility) and Stage C remain gated on investigator review of the Stage A report.

**Accepted limitations.** Collinear-design calibration remains unsupported and gates are not relaxed. Restricted wild-bootstrap n=20 cells had 493/500 gate-passing datasets (a fixed 50-dataset top-up per cell is scheduled). The synthetic generator has limited power (reported by the investigator: ~38% for a true 5 pp effect at n=39 under ordinary density support); an inconclusive primary result is anticipated and is not a reason to alter the protocol.
