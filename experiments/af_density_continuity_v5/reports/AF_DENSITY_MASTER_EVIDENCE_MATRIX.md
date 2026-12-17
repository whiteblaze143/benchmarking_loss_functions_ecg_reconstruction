# AF-density longitudinal phenotype: master evidence matrix

**As of:** 2026-12-17. Existing analyses are not independently revalidated by this matrix. “Not run” means this turn did not execute a new analysis.

| Question | Existing evidence | Current conclusion | Required next step | Status |
|---|---|---|---|---|
| What does density measure? | Charitos definition and prior mathematical audits; V5 measurement reports | Temporal concentration of AF within a fixed window conditional on burden; undefined at burden 0 or 1, and does not encode episode order/direction | Preserve definition and report burden, undefined, and ceiling cases alongside it | Defined; interpret cautiously |
| Is density reproducible across independent windows? | V4 non-overlapping windows: 6 h ICC 0.000 (60 patients/186 windows), 12 h ICC 0.049 (37/105), with broad intervals. V5 separately reports cross-horizon ICC 0.530 and Spearman 0.723. | Short-window reproducibility appears weak in V4; reports disagree because the estimands/populations differ. No qualified 24–72 h reliability estimate. | Audit source scripts and definitions; run patient-clustered independent-window analysis on verified sources | Incomplete; no unified estimate |
| Does estimate converge with monitoring duration? | V5 reports category migration from 12 h to full record (36.2%) and 6 h start shift (40.3%); denominator discrepancy is unresolved (59/163 vs displayed table n=165). | Window length and placement may change categories; continuous error/convergence curve is not established. | Reconcile migration denominator; quantify continuous error over 6–144 h with patient denominators | Incomplete |
| Does timing add information beyond burden and episode composition? | Prior neighborhood, duration, and clinical phenotype studies | Existing work does not use the specified constrained surrogate; independent temporal information under this null is unknown. | Freeze null generator, then exploratory patient-level analysis on authorized source | Not run |
| Does Zenodo improve training? | Existing provisional internal CV and external prediction artifacts | No matched fixed-test incremental training estimate; source annotation gate remains open | Resolve annotation and clock semantics, complete qualification/review/sign-off, then execute frozen paired design | Blocked |
| Does early density predict later burden/persistence? | DENSITY-AF-LONG SAP v1.0 proposes 0–48 h to 48–96 h outcome; older termination work is a different endpoint | No approved result. The fixed-window outcome analysis remains gated. | Complete required source review, synthetic qualification, independent review, and investigator approval; preserve existing SAP | Blocked |
| Can density define patient-specific deviations? | Short-window variability and historic within-patient summaries | No calibrated individual reference or change threshold | First establish reliability and duration convergence, then freeze a patient-level reference rule | Deferred |

## Governance and cohort notes

- The user-supplied subject-level clinical-characteristics table was read on 2026-12-17; exposure is recorded in `experiments/density_af_long/ACQUISITION_DEVIATION_LOG.md`. Its row-level values were not analyzed for this report. It does not replace the Zenodo v6 workbook or source verification.
- Prior outcomes in original Holter cohorts have been viewed. New outcome extensions on those cohorts must be described as retrospective/exploratory, regardless of a new plan date.
- Zenodo patient-level data and outcomes remain gated. Existing provisional Zenodo-derived estimates do not count as qualified evidence for the requested experiments.
- No new analysis was run to create this matrix. Each supporting statement points to historical reports; all reported limitations remain in force.

## Source reports

- `experiments/af_density_v4/reports/v41_patient_clustered_inference.md`
- `experiments/af_density_continuity_v5/reports/comprehensive_four_dataset_eda_metrics_compendium.md`
- `experiments/af_density_continuity_v5/reports/AF_DENSITY_MASTER_KNOWLEDGE_BASE.md`
- `experiments/af_density_multiday_termination/reports/MULTIDAY_DENSITY_MASTER_REPORT.md`
- `docs/science-superpowers/analysis-plans/2026-12-09-density-af-long-sap-v1.md`
- `docs/science-superpowers/analysis-plans/2026-12-11-density-af-long-sap-amendment-1.md`

The deferred `FUTURE_RHYTHM_DYNAMICS_REPORT.md` is not created until the explicit DENSITY-AF-LONG gate is satisfied.
