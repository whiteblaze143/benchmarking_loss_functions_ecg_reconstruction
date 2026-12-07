# MIMIC-III Corrective Forensic Boundary Audit & Pilot-50 Density Feasibility Report

**Date:** 2026-12-07  
**Cohorts:** Reconciled Bashar Validation Cohort (`44` clean patients, `66` records) · Independent Holter Benchmark (`246` records) · Pilot-50 ICU Cohort (`50` independent patients)

---

## Executive Decision: HOLD Expansion to 200 / 825 Patients

**Do NOT expand to 200 or 825 patients yet.** Although the Pilot-50 cohort reproduces the primary Holter termination pattern (`Weibull k = 0.543` for `ArNet2_decoded`, `0.546` for `ArNetECG_decoded`, and monotonically declining 1-h conditional termination from `73.7%` at `6 min` to `28.3%` at `2 h`), three findings require clinical and storage resolution first:
1. **ICU Transition Specificity Requires Clinical Adjudication:** Visual inspection of Pilot-50 adjudication strips (`figures/fig4_pilot50_adjudication_strips.png`) shows that some concordant and discordant transitions involve frequent ectopy (`Pt 001158`), regular tachycardia/flutter (`Pt 008141`), or PVC-triggered RR jitter (`Pt 001840`), and `31.0%` (`176 / 567`) of `ArNet2_decoded` complete episodes come from the top 3 patients.
2. **Bashar Reference Boundary Limitations:** Of `46` populated workbook boundaries, only `7` non-edge reference boundaries fall inside usable coverage, and only **`1`** (`Pt 043613` offset `108,976 s`) is a verified interior rhythm transition (`ArNet2 +16.1 s`, `ArNetECG +22.7 s`, `RR-GBDT −21.0 s`).
3. **Storage Constraint:** Local root (`/dev/vda1`) has only **`91 MB`** free (`100%` full, holding `5.3 GB` of `mimic3wdb_matched`), and `/data` NFS has **`19 GB`** free (`mimic3wdb_pilot50` occupies `21 GB` on disk).

---

## Priority 1 — Retraction of Invalid Reference-Clipped Timing Metrics

All previous timing error numbers derived by clipping predicted AF intervals to the reference interval (`0.15 s` median onset error, `10.24 s` median offset error in `tables/bashar_45_timing_errors*.csv`) are **RETRACTED AS INVALID**. Reference clipping forced early predicted onsets to `0 s` and late predicted offsets to `0 s`, making the evaluator structurally incapable of measuring negative onset errors or positive offset errors. Original files are retained solely for auditability.

---

## Priority 2 — Independent Coverage Reconstruction & Discontinuity Audit

Script: `forensic/01_coverage_audit.py`  
Tables: `forensic/physical_ecg_availability.csv`, `forensic/prediction_availability_discontinuities.csv`

### 1. Physical ECG vs Prediction Availability (`44` clean patients, `66` records)
- **Header duration:** `1,926.06 h` (`1,901.84 h` deduplicated physical union excluding `68956` `24.22 h` overlap).
- **Physical ECG header availability:** `1,912.74 h` (`136` `~` null-segment gaps; `51` missing-ECG segment gaps).
- **Flatline / NaN excluded:** `15.33 h` -> **Usable physical ECG: `1,897.41 h`**.
- **Prediction masks verified NOT AF-only:** Every detector's usable mask includes both AF-positive and AF-negative windows:
  - `ArNet2`: `68,094` pos + `92,768` neg (`1,804.57 h` across `63` records; `9` `<=1s` rounding gaps, `49` within-block gaps, `2,544` cross-block gaps).
  - `ArNetECG`: `76,667` pos + `141,034` neg (`1,814.18 h` across `64` records; `84` rounding, `23` within-block, `2,979` cross-block).
  - `ECGFounder_ZNorm_10s`: `245,033` pos + `413,931` neg (`1,830.51 h` across `65` records; `365` rounding, `50` within-block, `5,267` cross-block).
  - `RR_GBDT_AutoQRS`: `75,116` pos + `88,390` neg (`1,822.04 h` across `63` records; `355` rounding, `0` within-block, `2,198` cross-block).

### 2. Why All 27 Max-Overlap `ArNet2` Endpoints Coincided with Usable-Coverage Edges
In recordings with frequent `~` null gaps (e.g., `p050089` has `554` cross-block gaps; `p004490` has a `~` null gap at `13,784.4 s`), a single sustained AF episode is split into multiple `block_idx` pieces. The maximum-overlap episode matcher selected the longest piece (e.g., `p004490` `[0.7 s, 13,784.4 s]` instead of the later piece ending at `22,855 s`, and `p025117` `[95,385 s, 131,909 s]` instead of `[0 s, ...]`), whose endpoints lie directly on `~` null-gap boundaries or recording edges, causing `0 / 27` strict-interior matches.

---

## Priority 3 & 4 — Transition-Local Matching & Reconciled Denominator Flowchart

Scripts: `forensic/02_transition_local_eval.py`, `forensic/03_review_27_boundaries.py`  
Tables: `forensic/transition_local_summary.csv`, `forensic/boundary_27_adjudication.csv`  
Strips (`±15 min` context + `±30 s` raw & filtered ECG): `forensic/boundary_strips/interior_*.png`

### Reconciled Denominator Flowchart (136 Workbook Boundary Slots)
1. **`136`** total workbook boundary slots (`45` patients × `3` slots × `2` endpoints, minus headers)
2. → **`46`** populated reference boundaries (`23` annotated AF intervals)
3. → **`−2`** excluded for workbook subject ID mismatch (`subject_id = 87275` vs `p078685`) → **`44`** clean populated boundaries
4. → **`−17`** touching recording start/end edges (`ann_touches_start` or `ann_touches_end`) → **`27`** candidate non-edge boundaries (`14` onsets, `13` offsets)
5. → **`20 / 27`** lie **outside** `ArNet2` usable-coverage interior (`10` near recording start/end margins, `10` at physical `~` null or RR-rejection gaps)
6. → **`7 / 27`** lie **inside** `ArNet2` usable-coverage interior:
   - **`4 / 7`** interior onsets (`009526 @ 28 s`, `025117 @ 90 s`, `075371 @ 1,687 s`, `079998 @ 71 s`): **`AF_ALREADY_PRESENT_BEFORE_REF_ONSET`** (`ArNet2_pre = 1.0`, `ArNet2_post = 1.0`; e.g., `075371` strip shows `-0.5 mV` flatline until `-2 s`, resuming directly in AF).
   - **`2 / 7`** interior offsets (`004490 @ 32,093 s`, `089565 @ 46,829 s`): **`EARLIER_TERMINATION_OR_ANN_DISAGREEMENT`** (`0.0` AF before and after in both `ArNet2` and `ArNetECG`; `004490` strip shows regular P-wave rhythm by `6.5 h`; `089565` strip shows regular tachycardia slowing from ~105 to ~75 bpm at `t = 0 s`).
   - **`1 / 7`** interior offset (`043613 @ 108,976 s`): **`VERIFIED_OFFSET_TRANSITION`** — ECG strip confirms abrupt conversion from irregular AF to regular sinus rhythm at `t = 0 s`, matched by `ArNet2` (`+16.11 s`), `ArNetECG` (`+22.70 s`), and `RR-GBDT` (`−21.04 s`).

### Transition-Local Matching Summary (`bridge60s_min60s`, `±30 s` to `±300 s`)
- Across the `3` interior reference offsets: **`1 / 3` (`33.3%`)** matched (`043613`: `ArNet2 +16.11 s`, `ArNetECG +22.70 s`, `RR-GBDT −21.04 s`).
- Across the `4` interior reference onsets: `0 / 4` matched by `ArNet2` because AF was already present before the reference timestamp in all 4 cases (`ECGFounder` matched `4 / 7` at `±10 s` due to flicker/gaps).

---

## Priority 5 — Independent Annotated Holter Benchmark (`246` Records)

Script: `forensic/04_holter_complete_benchmark.py`  
Tables: `tables/stage2_holter_density_summary.csv`, `forensic/holter_transition_local_benchmark.csv`, `tables/stage2_holter_weibull_recovery.csv`

1. **Transition-Local Recovery (`±60 s` / `±300 s`, `bridge60s_min60s`):**
   - `ArNet2`: `429` onsets (`median abs 14.8 s`, `MAE 19.0 s`, `bias +9.4 s`) and `451` offsets (`median abs 12.5 s`, `MAE 16.2 s`, `bias +6.2 s`) matched within `±60 s` (`PPV 42.0%` onset, `40.8%` offset at `±300 s`).
   - `ECGFounder`: `721` onsets (`median 3.7 s`) and `694` offsets (`median 3.5 s`) at `±60 s`, but low `PPV` (`8.9%` / `8.6%`) due to `8,130` predicted transitions.
   - `RR_GBDT`: `761` onsets (`median 10.9 s`) and `762` offsets (`median 10.9 s`) at `±60 s` (`PPV 19.9%`).
   - `ArNetECG`: `110` onsets (`median 23.3 s`) and `126` offsets (`median 27.4 s`) at `±60 s` (`PPV 46.4–48.0%` at `±300 s`).
2. **`24-h` Density Reconstruction (`bridge60s_min60s`):**
   - **`ArNet2` achieved the best `24-h` accuracy:** `burden MAE = 0.022`, **`density MAE = 0.054`** (`bias −0.017`, `Spearman ρ = 0.691`), `longest-run MAE = 1.05 h`. (`120 s` and `300 s` bridging sensitivity gave similar density MAE `0.055` and `0.053` with slightly worse longest-run MAE `1.44 h` and `1.50 h`).
3. **Termination Weibull Shape Recovery (`24-h` completed `>=60 s` episodes):**
   - **Reference Holter annotations (`n = 2,112`):** **`k = 0.522`**
   - **`ArNet2` (`bridge60s_min60s`, `n = 81`):** **`k = 0.556`**
   - **`ArNetECG` (`bridge60s_min60s`, `n = 99`):** **`k = 0.499`**
   - **`RR_GBDT` (`bridge60s_min60s`, `n = 548`):** **`k = 0.578`**
   - **`ECGFounder` (`bridge60s_min60s`, `n = 1,038`):** **`k = 0.612`**

---

## Priority 6 — Pilot-50 ICU Cohort Results & Adjudication Packet

Scripts: `13_pilot50_density_and_e01_e06.py`, `forensic/05_pilot50_adjudication_packet.py`  
Tables: `tables/pilot50_density_windows.csv`, `tables/pilot50_episodes.csv`, `tables/pilot50_detector_agreement.csv`, `tables/pilot50_adjudication_packet_manifest.csv`  
Figure: `figures/fig4_pilot50_adjudication_strips.png`

### 1. Fixed-Window Density (`ArNet2_decoded`)
- **6 h (`n = 46` pts):** `17` defined `D`, `8` saturated (`D >= 0.99`), `14` multirun, median burden `0.101`, median `D = 0.919`, `54` offsets.
- **12 h (`n = 46` pts):** `27` defined `D`, `9` saturated, `24` multirun, median burden `0.201`, median `D = 0.851`, `188` offsets.
- **24 h (`n = 45` pts):** `17` defined `D`, `5` saturated, `33` multirun, median burden `0.372`, median `D = 0.890`, `272` offsets.
- **48 h (`n = 27` pts):** `1` defined `D`, `1` saturated, `22` multirun, median burden `0.219`, `229` offsets.
- **72 h (`n = 13` pts):** `0` defined `D` (`>=90%` usable threshold), `11` multirun, `143` offsets.

### 2. Cross-Detector Agreement & Termination Consistency
- **`ArNet2` vs `ArNetECG` agreement (`50` pts, `mean 48.0 h` common usable ECG):** median **`95.5%`** (IQR `71.5%–99.7%`, mean `82.0%`).
- **Complete episode termination (`ArNet2_decoded`):** `567` complete episodes across `31` patients (`260` sustained `>=6 min`, `307` short `<6 min`; top 3 patients account for `176 / 567 = 31.0%`), **`Weibull k = 0.543`**, `6-min` rapid recurrence `0.563`, conditional 1-h termination `73.7%` (`6 min`) → `53.5%` (`30 min`) → `39.1%` (`1 h`) → `28.3%` (`2 h`).
- **Agreement across estimators:** Negative duration dependence (`k = 0.519–0.576`) and declining conditional 1-h termination hold across `ArNet2_raw`, `ArNet2_decoded`, `ArNetECG_decoded`, and `ECGFounder_decoded`.

### 3. Storage & Compute Status
- `mimic3wdb_pilot50`: `21 GB` on `/data` (`19 GB` remaining on `/data`).
- `mimic3wdb_matched` (Bashar-45): `5.3 GB` on `/` (`91 MB` remaining on `/`).
- **Next Action:** Review `figures/fig4_pilot50_adjudication_strips.png` and `tables/pilot50_adjudication_packet_manifest.csv`, move `mimic3wdb_matched` from `/` to `/data` (freeing `5.3 GB` on `/`), and clear approved datasets on `/data` before any `200`/`825`-patient expansion.
