# Final Frozen Report — AF Density and Episode Dynamics Measurement Validity

**Status:** Research Scope Frozen (No additional downloads, model training, decoding tuning, or exploratory p-hacking)  
**Date:** 2026-12-08  
**Authoritative Cohorts:**  
- **Annotated Holter Benchmark:** `246` independent records (`IRIDIA-AF` test split, `SHDB-AF`, `LTAFDB`)  
- **Reconciled Bashar ICU Cohort:** `44` clean patients (`66` records, `1,901.84 h` deduplicated physical union; `87275` excluded for workbook ID mismatch)  
- **Authoritative Locked Pilot-50 ICU Cohort:** `50` independent patients (`50` records in `pilot50_authoritative_manifest.csv`; `39` stale prediction files isolated in `stale_predictions_pilot50/`)

---

## Executive Closure & Research Priorities

| Research Direction | Assessment | Decision |
|---|---|---|
| Descriptive AF temporal clustering (AF density beyond burden) | Established | **Continue** |
| Automated density & boundary measurement validity | Primary methodological finding | **Continue** |
| Independent termination prediction using pre-onset AF density | Inconclusive / null in matched & patient-weighted models | **Deprioritize** |
| Blinded ECG adjudication of `86` sampled Pilot-50 events | Pending clinical review | **Complete before any ICU claims** |
| MIMIC expansion to `200–825` patients | Not justified without validated transition metric & clinical question | **Hold** |

---

## 1. Cohort Integrity & Reconciled Denominators

- **Locked Pilot-50 Integrity (`01_lock_cohort_integrity.py`):** `39` stale `.parquet` files from prior cohort iterations were isolated into `stale_predictions_pilot50/`, leaving **exactly `50` patients and `50` records** in `predictions_pilot50/` (`pilot50_authoritative_manifest.csv`). Every downstream model (`pilot50_landmark_survival_models.csv`, `pilot50_patient_influence.csv`, `pilot50_window_eligibility_ledger.csv`, `blinded_clinical_review_manifest.csv`) enforces `n_patients <= 50`.
- **Offset Count Reconciliation (`671` vs `567`):** In the locked Pilot-50 `ArNet2_decoded` timeline, there are **`671` total episodes with an observed offset** (`has_off`, including left-censored onsets) and **`567` complete episodes** (both onset and offset strictly interior to a contiguous usable ECG block).
- **Window Eligibility Ledger (`pilot50_window_eligibility_ledger.csv`):** Using uniform `>= 0.90 × horizon` eligibility, counts decrease monotonically across all horizons (e.g., `ArNet2_decoded` at `72 h`: `14` header-eligible → `14` physical ECG `>=90%` → `13` detector `>=90%` → `0` `100%` observed → `11` mixed/defined density → `137` eligible index episodes → `125` observed offsets, `12` right-censored).

---

## 2. Harmonized Holter Transition Benchmark

Table: `validity/harmonized_holter_transition_benchmark.csv` (`246` independent records; identical known + usable masks; `bridge = 60 s`, `tol = ±60 s`, never bridging unknown ECG).

- **Denominator Reconciliation:** `canonical_af_runs` (`8,540` total: `7,358` LTAFDB, `794` SHDB, `388` IRIDIA) → `8,202` in `<=24 h` → `1,480` (`60 s` bridge) → `727` (`>=60 s`) → `284` (`>=6 min`).
- **Sustained Episodes (`>=6 min`, `ref_n = 284` offsets):**
  - **`ArNet2`:** Offset sensitivity **`52.8%`** (`150 / 284`, 95% CI `43.9–63.5%`), PPV **`27.5%`** (`150 / 545`, 95% CI `20.4–36.7%`), F1 **`0.362`**, median abs error `13.8 s`, longest-run MAE `0.89 h`. Cohort F1 heterogeneity: `IRIDIA-AF 0.514` (`64.3%` sens / `42.9%` PPV) → `SHDB-AF 0.391` (`53.9%` / `30.7%`) → `LTAFDB 0.291` (`47.4%` / `21.0%`).
  - **`ArNetECG`:** Offset sensitivity `13.7%`, PPV `9.5%`, F1 `0.112`.
  - **`ECGFounder_ZNorm_10s`:** Offset sensitivity `63.5%`, PPV `16.5%`, F1 `0.262`.
  - **`RR_GBDT_AutoQRS`:** Offset sensitivity `54.0%`, PPV `16.2%`, F1 `0.250`.

---

## 3. Selection-Bias Assessment & Crossed Density–Termination Models (`2,000` Bootstraps)

Tables: `validity/crossed_density_termination_models.csv`, `validity/crossed_density_termination_support.csv`, `validity/selection_bias_matched_vs_unmatched.csv`.

### A. Selection Bias: Matched vs Unmatched Reference Episodes
- For `ArNet2` at `>=60 s` (`464` reference episodes with `>=90%` 6-h pre-onset history), `228` matched episodes (`50` pts) were longer (`median 5.79 min` vs `2.16 min` for `236` unmatched) and shifted away from LTAFDB (`55.7%` vs `81.8%` LTAFDB). At `>=6 min` (`146` full-eligible episodes), `91` matched episodes had median `30.50 min` vs `10.18 min` for `55` unmatched.
- Fitting the **Reference-only (`Ref -> Ref`) Cox model on the FULL eligible population** gives `HR = 0.975 (0.923–1.030)` at `>=60 s` (`n = 464`) and **`HR = 0.947 (0.880–1.018)`** at `>=6 min` (`n = 146`), confirming no statistically significant independent density effect in either the full eligible reference population or the matched subset.

### B. Crossed Arms (`2,000` Paired Patient-Bootstrap Replicates)
- **`ArNet2` (`>=60 s`, `n = 228`):** `A_Ref_to_Ref HR = 0.965 (0.880–1.059)` vs `D_Det_to_Det HR = 0.962 (0.878–1.056)` (`obs Δ log HR = −0.00319`, `boot mean = −0.00098`, 95% CI `−0.068 to +0.080`).
- **`ArNet2` (`>=6 min`, `n = 91`):** `A_Ref_to_Ref HR = 0.956 (0.833–1.097)` vs `D_Det_to_Det HR = 0.958 (0.866–1.061)` (`obs Δ log HR = +0.00232`, `boot mean = −0.01263`, 95% CI `−0.213 to +0.129`). Note: preserves the point estimate *within matched episodes*, without establishing population-wide statistical equivalence.
- **`ArNetECG` (`>=60 s`, `n = 108`):** `A HR = 0.957 (0.891–1.028)` vs `D HR = 1.074 (0.940–1.227)` (`obs Δ log HR = +0.11502`, `boot mean = +0.12024`, 95% CI `−0.071 to +0.309`); drops `76.7%` of full-eligible episodes.

---

## 4. Locked Pilot-50 Survival & Patient Influence (`n <= 50` Verified)

Tables: `validity/pilot50_landmark_survival_models.csv`, `validity/pilot50_patient_influence.csv`. All Cox models include known-onset right-censored episodes, `robust=True` variance, and delayed entry (`30 s, 60 s, 6 min, 30 min`). Detector offsets are algorithmic transition calls, not confirmed spontaneous conversion.

- **`ArNet2_decoded` (`6 h` complete `100%` coverage):**
  - `60 s` (`330` ep, `309` offsets, `21` censored, `24` pts): episode-weighted `HR = 1.083 (0.981–1.195, p = 0.115)` vs **patient-weighted `HR = 0.980 (0.948–1.013, p = 0.238)`**; top-3 excluded (`172` ep, `21` pts): `HR = 1.062 (0.923–1.221, p = 0.401)`.
  - `6 min` (`170` ep, `152` offsets, `18` censored, `21` pts): episode-weighted `HR = 1.063 (0.954–1.184, p = 0.269)` vs **patient-weighted `HR = 0.984 (0.938–1.033, p = 0.521)`**; **top-3 excluded (`89` ep, `18` pts): `HR = 1.119 (1.006–1.244, p = 0.039)`** (and `HR = 1.126 [1.016–1.248]` prior to stale-file removal, explicitly retained here for transparency).
- **`ArNetECG_decoded` (`6 h` complete `100%` coverage):**
  - `60 s` (`213` ep, `21` pts): episode-weighted `HR = 1.030 (0.976–1.086)` vs patient-weighted `HR = 0.984 (0.963–1.005)`.
  - `6 min` (`138` ep, `20` pts): episode-weighted `HR = 0.962 (0.887–1.042)` vs patient-weighted `HR = 0.967 (0.939–0.997, p = 0.029)` (reversed direction `<1`).

---

## 5. Blinded Clinical Adjudication Readiness & Limitations

- **Strictly Blinded Reviewer Packet:** `validity/blinded_reviewer_sheet.csv` (`86` randomized `BLIND_001`–`BLIND_086` cases across `34` locked Pilot-50 patients; ZERO detector labels or subject IDs) paired with `±15 s` detail + `±60 s` (2-min) context Lead ECG strips (`validity/blinded_review_strips/BLIND_*.png`).
- **Analytical Manifest (Unblinded Key):** `validity/blinded_clinical_review_manifest.csv`, including `concordant_offset_sustained` (`5`), `concordant_offset_short` (`8`), `intermediate_offset_60_120s` (`10`), `discordant_offset_sustained` (`15`), `discordant_offset_short` (`12`), **`arnetecg_only_offset_gt120s` (`12`)**, `sustained_af_interior` (`12`), and `non_af_interior` (`12`), with exact `sample_prob` and `sample_weight`.
- **Verification Boundary:** All numerical results in this report are computationally verified from locked manifests and saved model outputs; **human clinical adjudication of the `86` blinded ICU strips remains pending** and has not been fabricated or auto-populated.
