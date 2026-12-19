# AF-density longitudinal audit and correction log

**Audit date:** 2026-12-18  
**Baseline:** feature branch commit `b7372ec708643530b2ec569d2c5b1884a20326e1`  
**Scope:** focused review of the conditional-surrogate endpoint, fixed-effects estimand, unknown-rhythm imputation sensitivity, and density-specific Zenodo contribution. All new outcome analyses remain retrospective and exploratory.

## Corrections made in this worktree

### 1. Immediate AF-episode successor

The original `06_conditional_surrogate.py` searched all interval starts with `np.isclose(..., atol=1e-6)` while leaving NumPy's default relative tolerance enabled, then used the first match. At 144 hours the relative tolerance spans about 5.18 seconds. In the current mapped timeline, the old first approximate match was an earlier AF interval for 34 otherwise eligible episodes, so those histories were skipped even though the immediately succeeding interval was adjacent non-AF. A fresh comparison of saved v1 event keys with current source-derived keys found 494 v1 histories and 528 corrected histories, all from the same 11 records; 34 histories were added and none removed.

The corrected code checks only the next interval in time-ordered source rows and requires temporal adjacency within 1 microsecond and a non-AF label. Corrected private rows are saved outside Git as `conditional_surrogate_event_rows_private_v2.parquet`. Corrected aggregate files carry the `_v2` suffix; the earlier v1 aggregate files remain in Git as the historical result. The rerun used 250 surrogates per history and repeated the grouped prediction and patient bootstrap summaries. Five synthetic tests passed, including two new adjacency regressions.

### 2. Fixed-effects exposure and interpretation

The previous code used recent-minus-baseline density as the exposure and then demeaned it within patient. Because the 48-hour baseline is constant within patient, it cancels exactly. The corrected analysis uses recent 24-hour density directly, demeaned within patient. The 48-hour density remains a baseline eligibility descriptor; the two 24-hour baseline densities still define the exploratory disagreement moderator. The report now describes a within-patient recent-density association and does not claim a prognostic contribution from personalization.

Using the same source-derived patient windows, recent density and recent-minus-baseline parameterizations matched for all 20 estimable combinations (two imputation scenarios, five outcomes, and with/without the disagreement interaction); the maximum absolute coefficient difference was 2.5×10⁻¹⁴. Strict complete-coverage fits remained non-estimable. Versioned v2 outputs preserve the previous v1 tables.

### 3. Matched unknown-rhythm comparison

Script `12_matched_imputation_windows.py` compares unknown→AF and unknown→non-AF on the exact same disjoint patient/window/horizon keys accepted by both 95%-coverage rules and having defined density under both. Each assumption's eligibility and the common set are reported separately. Patient-level bootstrap intervals are calculated for matched paired density differences. Among partial-unknown windows, the mean patient-level difference (AF minus non-AF) ranged from -0.111 to -0.130 over 24–72 hours; differences were zero in complete-known windows. AF imputation also admitted more density-defined windows. This comparison does not identify the true rhythm during unknown time.

### 4. Density-specific Zenodo contribution

Script `13_zenodo_density_did.py` used the existing 100 paired M03 patient-cluster refits and calculated `(A4_Z - A3_Z) - (A4_noZ - A3_noZ)` for each matched draw. It made no new model fits. The density-specific AUROC differences were +0.009 (IRIDIA), +0.006 (LTAFDB), and +0.006 (SHDB); all percentile intervals included zero.

## Historical report versions

The feature-branch commit `b7372ec7` changed 19 report files relative to its parent `81d5551e`: eight existing AF-persistence reports and two multiday-density reports were updated to document the empirically confirmed `AF_annotation` polarity and separate timing/taxonomy limitations; the longitudinal V5 synthesis reports were updated or added as the new Zenodo analyses were incorporated. The exact paths, change status, before/after Git blob IDs, and SHA256 hashes are in `AF_DENSITY_HISTORICAL_REPORT_VERSION_LEDGER.csv`.

Those directories were not byte-identical across the commit boundary. A regenerated checksum represents the files hashed at that point; it does not establish that earlier versions remained unchanged. Use Git's parent-to-commit diff and the version ledger for provenance. This correction log does not assert that historical directories were untouched.

## Current artifacts and reproduction

- Conditional-surrogate v2: `experiments/af_density_longitudinal_phenotype/results/zenodo_conditional_surrogate_*_v2.csv`.
- Within-patient lagged-analysis v2: `zenodo_patient_density_outcome_*_v2.csv` and `zenodo_patient_density_parameterization_equivalence_v2.csv`.
- Matched imputation: `zenodo_matched_imputation_eligibility_v1.csv` and `zenodo_matched_imputation_density_difference_v1.csv`.
- Density-specific Zenodo contrast: `zenodo_density_specific_increment_did_v1.csv`.
- Private patient-level analysis rows and bootstrap draws remain under `/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local/`; they are not in Git.

Reproduction commands from the repository root:

```bash
/home/mithunmanivannan/.venv/bin/pytest -q experiments/af_density_longitudinal_phenotype/test_conditional_surrogate.py
/home/mithunmanivannan/.venv/bin/python experiments/af_density_longitudinal_phenotype/06_conditional_surrogate.py
/home/mithunmanivannan/.venv/bin/python experiments/af_density_longitudinal_phenotype/11_density_deviation_future_associations.py
/home/mithunmanivannan/.venv/bin/python experiments/af_density_longitudinal_phenotype/12_matched_imputation_windows.py
/home/mithunmanivannan/.venv/bin/python experiments/af_density_longitudinal_phenotype/13_zenodo_density_did.py
```

The fixed `[0,48 h)` to `[48,96 h)` future-burden analysis remains unfit because its support gate failed. No landmark, endpoint, or eligibility rule was changed to create support.

## Manuscript and cohort-denominator correction (2026-12-18)

The submission draft initially surfaced a mismatch in the V5 narrative: one generated executive summary reported 379 recordings, 358 patients, and 11,701.4 hours, while the reconciled rhythm-annotated inventory records 349 recordings, 329 patients, and 10,981.8 hours. The latter is the analysis cohort: IRIDIA-AF 167 recordings/152 patients, SHDB-AF 98/93, and LTAFDB 84/84. The larger figure included unannotated SHDB recordings and a non-reconciled patient count. The V5 master-report executive summary and Figure 1 source label were corrected to use the annotated analysis cohort. The full source inventory remains distinguishable from the annotated analysis cohort in the underlying registry.

`AF_DENSITY_MEASUREMENT_MANUSCRIPT_DRAFT.md` is a separate Study B draft. It reports the three Holter cohorts and the 39-record Zenodo longitudinal cohort separately, retains exploratory/inconclusive prognosis language, and preserves the unfit fixed-horizon model. It does not merge Study A (the HRS abstract) into this manuscript. Six manuscript draft figures were generated from aggregate Zenodo outputs by `14_publication_figures.py`.

The AF label mapping is confirmed as `AF_annotation` 0=non-AF and 1=AF and is stated directly. This mapping is used consistently in the manuscript and analysis reports. Separate timing, unknown-interval, signal-quality, and rhythm-taxonomy limitations remain described where relevant.
