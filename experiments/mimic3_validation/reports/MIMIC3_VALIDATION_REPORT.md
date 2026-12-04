# MIMIC-III Expert-Annotated Validation Cohort (Bashar 45 Patients) & Phase 4 Expansion Readiness

**Date:** 2026-12-03  
**Annotation Source:** `Annotations_MIMIC_III_batch1.xlsx` ([doi:10.6084/m9.figshare.12149091.v1](https://doi.org/10.6084/m9.figshare.12149091.v1))  
**Waveform Source:** MIMIC-III Waveform Database Matched Subset v1.0 (`https://physionet.org/content/mimic3wdb-matched/1.0/`)  
**Local Destination:** `/data/mithunmanivannan/datasets/mimic3wdb_matched` (symlinked to `/home/mithunmanivannan/data/mimic3wdb_matched`)

---

## Executive Summary & Phase 4 Decision

**Validation Verdict: GO for Phase 4 expansion using frozen `ArNet2` (with `bridge60s_min60s` temporal decoding) as the primary ICU AF detector, cross-checked by `ArNetECG` (`RawECGNet`).**

1. **100% Cohort Acquisition & Reconciliation:** All **45 / 45** patients (**68 / 68** waveform records; `2,417` files + `p078685`; `5.24 GB`; `0` download failures) were acquired and verified. Header reconciliation caught **1** workbook `SUBJECT ID`/`WF_FILENAME` mismatch (`subject_id = 87275` vs `p078685-2120-10-23-19-11`), **1** overlapping recording pair (`subject_id = 68956`, `24.22 h` overlap -> `1,914.12 h` non-overlapping union vs `1,938.34 h` nominal sum), and `13.25 h` of `~` null-segment gaps.
2. **ICU Detector Accuracy & False Interruption Audit:**
   - **`ArNet2`** achieved the best overall balance in ICU ECG (`AUROC = 0.9944`, `AUPRC = 0.9938`), with **`95.6%`** AF sensitivity (`95% CI: 91.4–98.7%`) and **`99.3%`** non-AF specificity (`98.6–99.8%`) raw, improving to **`96.0%`** sensitivity and **`99.4%`** specificity with `bridge60s_min60s` decoding, while cutting false interruptions from `1.22` to **`0.48 / AF h`** (`95% CI: 0.10–0.94`) and false episodes to **`0.030 / non-AF h`** (`0.010–0.069`).
   - **`ArNetECG` (`RawECGNet`)** achieved the lowest false interruption rate (**`0.27 / AF h`** raw; **`0.094 / AF h`** decoded) and highest specificity (**`99.5%`**), at lower sensitivity (**`85.9%`** patient-weighted, **`79.9%`** exposure-weighted).
   - **`ECGFounder_ZNorm_10s`** (frozen encoder + IRIDIA-AF linear probe) had high window AUROC (`0.9697`) but **`29.19` false interruptions / AF h** raw (`5.47` false episodes / non-AF h), demonstrating why window-level classification accuracy alone cannot justify unsmoothed AF-density or termination inference. Temporal decoding (`bridge60s_min60s`) reduced its false interruptions by 40× (`0.72 / AF h`).
   - **`RR_GBDT_AutoQRS`** achieved `94.5%` sensitivity (`AUROC = 0.9773`) but lower ICU specificity (`90.2%`) and `2.85` false episodes / non-AF h (`0.94` decoded).
   - **`SE-ResNet-34`:** Authentic published checkpoint is not available locally; no locally trained substitute was used.
3. **Independent Expansion Cohort Prepared:** Of `1,132` AF-enriched patients identified from `MIMIC-III-Ext-PPG` metadata (`834` Primary with AF + non-AF chart labels; `298` Secondary), `19` overlap with the Bashar-45 validation cohort (`9` Primary, `10` Secondary), leaving **`825` independent Primary** and **`288` independent Secondary** patients.

---

## 1. Phase 1 — Cohort Acquisition & Header Reconciliation

| Metric | Value | Notes |
|---|---:|---|
| Patients | 45 | 23 AF+, 22 AF− |
| Workbook recordings (`WF_FILENAME`) | 68 | 68 / 68 found on PhysioNet |
| Subject ID / filename mismatch | 1 | `SUBJECT ID = 87275` linked to `WF_FILENAME_3 = p078685-2120-10-23-19-11` (`p078685`) |
| Sum of header durations | 1,938.34 h | Workbook nominal sum: 1,937.53 h |
| Overlapping recording pairs | 1 | `subject_id = 68956`: `24.22 h` overlap (`2107-04-21-16-05` vs `16-10`) |
| Non-overlapping physical union | 1,914.12 h | Deduplicated across overlapping recordings |
| Null-segment (`~`) gap duration | 13.25 h | Preserved explicitly; segments never concatenated across gaps |
| Non-null segments | 1,245 | ECG: `1,194` (Lead II: `1,059`); ABP: `359`; PPG: `778` |
| Annotated AF intervals (23 AF+ patients) | 23 | Total `439.09 h`; `8` touch start, `9` touch end, `4` touch both (`AF throughout`) |

Tables: `tables/bashar_45_workbook_parsed.csv`, `tables/bashar_45_records_reconciled.csv`, `tables/bashar_45_segments_reconciled.csv`, `tables/bashar_45_download_manifest.csv`.

---

## 2. Phase 2 — Frozen Detector Validation (45 Patients, 1,000-Resample Patient-Bootstrap 95% CIs)

Provenance registry: `tables/detector_provenance_registry.csv`. Total usable ECG exposure evaluated: `1,906.6 h` (`ArNet2`), `1,909.8 h` (`ArNetECG`), `1,909.2 h` (`ECGFounder`), `1,922.9 h` (`RR_GBDT`).

| Detector | Strategy | AF Sens (Pat-Wt, 95% CI) | AF Sens (Exp-Wt) | Non-AF Spec (Pat-Wt, 95% CI) | False Int / AF h (95% CI) | False Ep / Non-AF h (95% CI) | AUROC / AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|
| `ArNet2` | `raw` | **0.956** (0.914–0.987) | 0.952 | **0.993** (0.986–0.998) | 1.22 (0.29–2.37) | 0.16 (0.10–0.27) | **0.9944 / 0.9938** |
| `ArNet2` | `bridge60s_min60s` | **0.960** (0.919–0.989) | **0.957** | **0.994** (0.988–0.999) | **0.48** (0.10–0.94) | **0.030** (0.010–0.069) | — |
| `ArNetECG` | `raw` | 0.859 (0.711–0.972) | 0.799 | **0.995** (0.988–1.000) | **0.27** (0.11–0.44) | **0.031** (0.005–0.081) | 0.9896 / 0.9809 |
| `ArNetECG` | `bridge60s_min60s` | 0.860 (0.712–0.973) | 0.801 | **0.995** (0.988–1.000) | **0.094** (0.029–0.158) | **0.015** (0.003–0.035) | — |
| `ECGFounder_ZNorm_10s` | `raw` | 0.850 (0.771–0.916) | 0.820 | 0.966 (0.926–0.989) | 29.19 (17.32–41.76) | 5.47 (2.92–9.82) | 0.9697 / 0.9432 |
| `ECGFounder_ZNorm_10s` | `bridge60s_min60s` | 0.941 (0.892–0.981) | 0.943 | 0.950 (0.890–0.986) | 0.72 (0.26–1.27) | 0.60 (0.34–0.97) | — |
| `RR_GBDT_AutoQRS` | `raw` | 0.945 (0.904–0.979) | 0.935 | 0.902 (0.855–0.940) | 2.87 (0.82–5.17) | 2.85 (1.52–4.94) | 0.9773 / 0.9675 |
| `RR_GBDT_AutoQRS` | `bridge60s_min60s` | 0.961 (0.923–0.989) | 0.958 | 0.904 (0.857–0.942) | 0.60 (0.10–1.23) | 0.94 (0.49–1.66) | — |

### Non-Boundary-Censored Onset & Offset Timing Errors (`bridge60s_min60s`)
- **`ArNet2`:** Onset (`n = 15`) median abs error `0.15 s` (IQR `0.00–0.80 s`); Offset (`n = 14`) median `10.24 s` (IQR `4.28–38.47 s`).
- **`ArNetECG`:** Onset (`n = 14`) median `0.00 s` (IQR `0.00–2.25 s`); Offset (`n = 14`) median `12.00 s` (IQR `0.00–62.50 s`).
- **`ECGFounder_ZNorm_10s`:** Onset (`n = 15`) median `3.00 s` (IQR `0.50–9.50 s`); Offset (`n = 14`) median `1.00 s` (IQR `0.00–5.00 s`).
- **`RR_GBDT_AutoQRS`:** Onset (`n = 15`) median `0.00 s` (IQR `0.00–0.31 s`); Offset (`n = 14`) median `0.22 s` (IQR `0.00–0.61 s`).

---

## 3. Phase 3 — Temporal Decoding & Highlighted Case Audits

See `figures/fig1_detector_validation_comparison.png` and `figures/fig2_case_timelines_bashar.png`.

- **Patient `004490` (`25.3 h`, AF onset `0 h`, offset `8.91 h`):** All detectors detected continuous AF from `0 h` to `~6.32 h`, after which `ArNet2` and `ArNetECG` ceased calling AF (`0` false positives after offset), whereas unsmoothed `ECGFounder` emitted `138` short false-positive spikes between `6.3 h` and `25 h` (reduced to `20` episodes under `bridge60s_min60s`).
- **Patient `022954` (`22.9 h`, AF annotated throughout):** Unsmoothed `ECGFounder` fragmented the continuous AF episode into `188` separate calls (longest `2.77 h`), whereas `bridge60s_min60s` reconstructed a single `22.90 h` AF episode (`99.99%` burden). `ArNet2` (`bridge60s_min60s`) reconstructed `2` episodes (`22.84 h`, `99.7%` burden, separated only by a `~` null-segment gap).
- **Patient `014079` (`212 h` recording, `3.96 h` annotated AF):** All 4 detectors independently identified AF across `210.9–211.4 h` (`99.7–100%` of usable recording), confirming that the workbook's `3.96 h` interval is a single-window sample annotation rather than an exhaustive full-record ground truth.

---

## 4. Phase 4 — Expansion Readiness (`825` Independent Primary Patients)

- **Independent Cohort (`tables/mimic3_expansion_1132_cohort.csv`):** `834` Primary (AF + non-AF chart labels) minus `9` overlapping Bashar-45 subjects = **`825` independent Primary patients** (`298 - 10 = 288` Secondary).
- **Frozen Pipeline for Expansion:** Use **`ArNet2` (`bridge60s_min60s`)** as the primary timeline estimator, with **`ArNetECG`** for morphology-based sensitivity checks (and `ECGFounder` only with `bridge60s_min60s` decoding). Keep expert-annotated intervals, algorithm-derived timelines, and chart-derived labels strictly separated.
- **Storage Prerequisite:** Local disk (`/dev/vda1`) has `3.6 GB` free and `/data` NFS has `14 GB` free (`500 GB` total). Expanding to 50–200+ multi-day patients will require freeing additional space on `/data` (e.g., archiving/removing unused `pulsedb/` `161 GB`, `ppg_dalia/` `34 GB`, or `figshare_31229326_v3/` `37 GB` upon your approval).
