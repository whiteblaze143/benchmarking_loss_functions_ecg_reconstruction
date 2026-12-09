# Final Measurement Validity Report — MIMIC-III & Annotated Holter Benchmark

**Date:** 2026-12-07  
**Scope:** Computational verification across `246` independent annotated Holter records (`IRIDIA-AF` test, `SHDB-AF`, `LTAFDB`) and `50` independent MIMIC-III ICU Pilot patients (`mimic3wdb_pilot50`), plus reconciled `44`-patient Bashar audit. **No additional patients were downloaded and no new models were trained.**

---

## Executive Summary & Expansion Decision

**Expansion Decision: HOLD expansion to 200–825 patients** pending blinded clinical adjudication of the `94`-event Pilot-50 ECG review set (`blinded_clinical_review_manifest.csv`).

1. **Harmonized Holter Transitions (`harmonized_holter_transition_benchmark.csv`):** Under identical observation masks and equivalent episode definitions (`bridge=60 s`, `min_dur=60 s` / `360 s`), `ArNet2` offset sensitivity improves from `5.5%` (against unharmonized raw LTAFDB micro-runs) to **`45.7%`** (`>=60 s`, `F1 = 0.341`, `median abs = 13.4 s`) and **`52.8%`** (`>=6 min`, `F1 = 0.362`, `median abs = 13.8 s`, `longest_h_mae = 0.89 h`). Raw `canonical_af_runs` (`8,540` total: `7,358` LTAFDB, `794` SHDB, `388` IRIDIA) reconciles to `8,202` in `<=24 h`, `1,480` after `60 s` bridging, `727` after `>=60 s`, and `284` after `>=6 min`.
2. **Crossed Exposure–Outcome Analysis (`crossed_density_termination_models.csv`, `crossed_density_termination_support.csv`):** On `227` matched `>=60 s` episodes (`49` Holter patients), **`ArNet2` preserves the reference density–termination Cox coefficient** (`A Ref->Ref HR = 0.963 [0.878–1.058]` vs `D Det->Det HR = 0.965 [0.879–1.058]`; paired `Δ log HR = +0.002`, 95% CI `−0.068 to +0.070`), and similarly at `>=6 min` (`90` episodes, `40` patients: `A HR = 0.958` vs `D HR = 0.965`; `Δ log HR = −0.008`, CI `−0.186 to +0.132`). By contrast, `ArNetECG` loses `80.8%` (`449 / 556`) of eligible episodes and flips the sign (`A HR = 0.959` vs `D HR = 1.073`, `Δ log HR = +0.106`).
3. **Pilot-50 ICU Survival & Patient Influence (`pilot50_landmark_survival_models.csv`, `pilot50_patient_influence.csv`):** Including known-onset right-censored episodes with delayed entry (`30 s, 60 s, 6 min, 30 min`), episode-weighted `ArNet2_decoded` (`6 h` complete coverage) yields `HR = 1.089 (1.006–1.180, p = 0.036)` at `60 s` and `1.081 (0.985–1.186, p = 0.100)` at `6 min`, **whereas patient-weighted models are null (`HR = 0.979 [0.948–1.011]` at `60 s`; `0.983 [0.939–1.029]` at `6 min`)**, and `ArNetECG_decoded` is null in both (`HR = 0.986–0.994` at `6 min`). Thus, **6-h pre-onset Charitos density is not an established independent predictor of termination** in either Holters or ICU Pilot-50.
4. **Blinded Clinical Adjudication Set (`blinded_clinical_review_manifest.csv`):** Probability-sampled **`94` events across `39` Pilot-50 patients** (`15` concordant sustained offsets, `14` concordant short offsets, `20` discordant sustained offsets, `15` discordant short offsets, `15` sustained AF interiors, `15` non-AF interiors) with inverse-probability weights and blinded `±15 s` ECG strips (`blinded_review_strips/BLIND_001.png`–`BLIND_094.png`). **Clinical adjudication has not yet been performed** (computational verification only).

---

## 1. Harmonized Holter Transition Benchmark (Part 1)

Table: `validity/harmonized_holter_transition_benchmark.csv` (`246` independent Holter records, `POOLED` and per-cohort, `±30 s`, `±60 s`, `±120 s`, `min_dur` ∈ `{0, 30, 60, 360} s`, `bridge` ∈ `{0, 30, 60, 120} s`).

| Detector | Harmonization (`min_dur`, `bridge`) | Offset `ref_n` | Offset `pred_n` | Matched (`±60 s`) | Sensitivity | PPV | F1 | Median Abs Err | Ep Count MAE | Longest Run MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ArNet2` | `0 s`, `60 s` | 1,480 | 1,763 | 486 | 0.328 | 0.276 | 0.300 | 13.3 s | 6.41 | 0.89 h |
| `ArNet2` | `30 s`, `60 s` | 910 | 1,696 | 461 | 0.507 | 0.272 | 0.354 | 13.4 s | 4.71 | 0.89 h |
| `ArNet2` | `60 s`, `60 s` | 727 | 1,220 | 332 | 0.457 | 0.272 | 0.341 | 13.4 s | 3.57 | 0.89 h |
| `ArNet2` | `360 s`, `60 s` | 284 | 545 | 150 | **0.528** | **0.275** | **0.362** | 13.8 s | 1.29 | 0.89 h |
| `ArNetECG` | `60 s`, `60 s` | 729 | 606 | 74 | 0.102 | 0.122 | 0.111 | 33.9 s | 2.60 | 1.06 h |
| `ArNetECG` | `360 s`, `60 s` | 285 | 409 | 39 | 0.137 | 0.095 | 0.112 | 37.0 s | 1.08 | 1.06 h |
| `ECGFounder` | `60 s`, `60 s` | 729 | 6,362 | 479 | 0.657 | 0.075 | 0.135 | 3.3 s | 23.34 | 1.73 h |
| `ECGFounder` | `360 s`, `60 s` | 285 | 1,098 | 181 | 0.635 | 0.165 | 0.262 | 3.3 s | 3.43 | 1.73 h |
| `RR_GBDT` | `60 s`, `60 s` | 729 | 3,584 | 406 | 0.557 | 0.113 | 0.188 | 10.6 s | 12.55 | 1.99 h |
| `RR_GBDT` | `360 s`, `60 s` | 285 | 949 | 154 | 0.540 | 0.162 | 0.250 | 10.8 s | 2.88 | 1.99 h |

---

## 2. Crossed Density → Termination Cox Models (Part 2)

Tables: `validity/crossed_density_termination_models.csv`, `validity/crossed_density_termination_support.csv`. Adjusted for 6-h burden, prior episode count, longest-run share, and recency, with patient-clustered SEs and 300-resample paired patient-bootstrap 95% CIs for `Δ log(HR)` vs Arm A (`Ref -> Ref`).

| Detector | Min Ep | Arm | `n_ep` (`n_ev` / `n_pts`) | HR per 0.10 Density (95% CI) | `p` | `Δ log(HR)` vs A (95% CI) |
|---|---|---|---:|---:|---:|---:|
| `ArNet2` | `>=60 s` | `A_Ref_to_Ref` | 227 (212 / 49) | 0.963 (0.878–1.058) | 0.435 | 0.000 (ref) |
| `ArNet2` | `>=60 s` | `B_Det_to_Ref` | 227 (212 / 49) | 0.953 (0.858–1.058) | 0.363 | −0.007 (−0.074 to +0.078) |
| `ArNet2` | `>=60 s` | `C_Ref_to_Det` | 227 (213 / 49) | 0.969 (0.878–1.068) | 0.524 | +0.008 (−0.040 to +0.071) |
| `ArNet2` | `>=60 s` | `D_Det_to_Det` | 227 (213 / 49) | 0.965 (0.879–1.058) | 0.445 | +0.002 (−0.068 to +0.070) |
| `ArNet2` | `>=6 min` | `A_Ref_to_Ref` | 90 (78 / 40) | 0.958 (0.835–1.098) | 0.535 | 0.000 (ref) |
| `ArNet2` | `>=6 min` | `D_Det_to_Det` | 90 (79 / 40) | 0.965 (0.873–1.068) | 0.493 | −0.008 (−0.186 to +0.132) |
| `ArNetECG` | `>=60 s` | `A_Ref_to_Ref` | 107 (100 / 37) | 0.959 (0.892–1.032) | 0.261 | 0.000 (ref) |
| `ArNetECG` | `>=60 s` | `D_Det_to_Det` | 107 (98 / 37) | 1.073 (0.934–1.232) | 0.320 | +0.106 (−0.071 to +0.319) |

---

## 3. Pilot-50 Landmark Survival & Influence (Part 3)

Tables: `validity/pilot50_landmark_survival_models.csv`, `validity/pilot50_patient_influence.csv`. All detector-defined offsets are treated strictly as algorithmic transition calls (not spontaneous clinical conversion), with known-onset right-censored episodes retained.

- **`ArNet2_decoded` (`6 h` complete `100%` coverage):**
  - `60 s` landmark (`442` ep, `412` offsets, `30` censored, `35` pts): episode-weighted `HR = 1.089 (1.006–1.180, p = 0.036)` vs **patient-weighted `HR = 0.979 (0.948–1.011, p = 0.204)`**; excluding top-3 contributors (`279` ep, `32` pts): `HR = 1.061 (0.974–1.156, p = 0.172)`.
  - `6 min` landmark (`233` ep, `207` offsets, `26` censored, `31` pts): episode-weighted `HR = 1.081 (0.985–1.186, p = 0.100)` vs **patient-weighted `HR = 0.983 (0.939–1.029, p = 0.473)`**.
- **`ArNetECG_decoded` (`6 h` complete `100%` coverage):**
  - `60 s` (`266` ep, `29` pts): episode-weighted `HR = 1.028 (0.968–1.092)`; patient-weighted `HR = 0.997 (0.966–1.030)`.
  - `6 min` (`180` ep, `28` pts): episode-weighted `HR = 0.986 (0.896–1.085)`; patient-weighted `HR = 0.994 (0.950–1.039)`.
- **Crossed Pilot-50 (`6 h`, `>=90%` coverage, episode-weighted):** `ArNet2` density → `ArNetECG` termination (`60 s`: `HR = 0.955 [0.871–1.048]`; `6 min`: `HR = 0.991 [0.895–1.099]`); `ArNetECG` density → `ArNet2` termination (`60 s`: `HR = 1.041 [0.959–1.129]`; `6 min`: `HR = 1.065 [0.972–1.167]`).

---

## 4. Reconciled Denominator Ledgers (Part 5)

Table: `validity/pilot50_window_eligibility_ledger.csv`.
- **Bashar Reconciled Cohort (`44` clean patients, `66` records):** `1,926.06 h` header duration (`1,901.84 h` deduplicated physical union excluding `68956` `24.22 h` overlap) → `1,912.74 h` physical ECG header (`136` `~` null gaps, `51` missing-ECG gaps) → `1,897.41 h` usable physical ECG (`15.33 h` flatline/NaN excluded).
- **Pilot-50 (`50` independent patients):** `ArNet2_decoded` `12 h` yields `34` mixed / defined-density windows (`33` multirun, `199` eligible index episodes: `177` offsets, `22` right-censored); `24 h` yields `36` defined-density windows (`37` multirun, `310` eligible episodes: `282` offsets, `28` right-censored).

---

## 5. Blinded Clinical Review Set & Verification Status (Part 4)

- **Blinded Review Manifest:** `validity/blinded_clinical_review_manifest.csv` (`94` probability-sampled events across `39` patients; `29` concordant offsets with `sample_prob = 1.0`, `35` discordant offsets, `15` sustained AF interiors, `15` non-AF interiors) with `94` blinded `±15 s` ECG strips in `validity/blinded_review_strips/BLIND_001.png`–`BLIND_094.png`.
- **Computational vs Clinical Distinction:** All metrics in this report are computationally verified from saved detector outputs and reference manifests. **Clinical rhythm adjudication of the `94` blinded ICU strips remains pending human review**; therefore, expansion to `200–825` patients is **NOT justified yet**.
