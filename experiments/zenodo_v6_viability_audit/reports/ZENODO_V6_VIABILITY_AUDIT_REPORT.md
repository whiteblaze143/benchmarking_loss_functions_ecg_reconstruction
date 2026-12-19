# Zenodo v6 (`10.5281/zenodo.23921320`) Viability & AF-Label Mapping Audit (`ZENODO_V6_VIABILITY_AUDIT_REPORT.md`)

**Confirmed AF-Label Polarity:** `AF_annotation == 0` -> `non-AF`; `AF_annotation == 1` -> `AF`. NaN annotations, NaN-ECG overlap, and long `RR` gaps are handled as unknown in the mapped timeline.
**Scope & Preservation:** Executed in isolated directory `experiments/zenodo_v6_viability_audit/` without modifying `experiments/density_af_long/` or `experiments/af_termination_survival_benchmark/`. All `DENSITY-AF-LONG` checks remained **strictly blinded** to `48–96 h` AF burden/outcomes, and no raw `.mat` files, `subject_info.xlsx`, or per-patient tables are stored in this repository.

---

## 1. Executive Verdict

| Question / Use Case | Verdict | Key Quantitative Basis |
| --- | --- | --- |
| **Confirmed AF-Label Mapping (`0 = non-AF`, `1 = AF`)** | **EMPIRICALLY CONFIRMED** (with publication caveats) | Across `342,799` clean 60-beat `Code 0` vs `57,278` `Code 1` windows (`39/39` files), `Code 1` exhibits **14.4× higher `dRR IQR/med`** (`0.2865` vs `0.0200`, pooled **AUROC = `0.8795`**) and higher RR RMSSD (`218.02` vs `38.11 ms`, AUROC = `0.8320`). Paired within-patient comparisons confirm `RMSSD(1) > RMSSD(0)` and `dRR_IQR(1) > dRR_IQR(0)` in **`27/29 (93.1%)`** dual-rhythm patients (median within-patient AUROC `0.8602`). Textbook P-waves in `Code 0` vs fibrillatory irregularity in `Code 1` are confirmed on 500-Hz ECG strips (`Fig1`). |
| **Use Case A — External 4th Cohort for AF Episode Termination Benchmark** | **CONDITIONAL GO** (Post-HRS Full Manuscript Cohort) | `6,283.62 h` known rhythm across `39` intermittent-AF patients (`711.75 h` AF, `1,954` runs at `gap=10s`) yields **`116` 6-min landmark episodes (`16` patients; `101` defined 6h-density episodes, `11` patients)** at strict `0%` unknown, or **`175` 6-min landmark episodes (`20` patients; `149` defined density, `14` patients)** allowing `<= 5%` unknown, with **`63–97` episodes having `> 5` prior resolved episodes**. Excellent for out-of-cohort sequential personalization testing (`M17_LogisticHazard`, `M23_SurvivalPFN`) in the full paper; retain frozen 3-cohort benchmark for Dec 16 HRS 2027 abstract. |
| **Use Case B — `DENSITY-AF-LONG` (`0–48h -> 48–96h`) Confirmatory Study** | **NO-GO (Confirmatory) / EXPLORATORY ONLY** | All `39/39` patients pass the `>= 96h` duration and `>= 80%` valid-coverage gates (`gap=10s`), but **only `N = 22` patients** have defined `0–48 h` AF density (`0 < B < 1`). With `df = 18` (adjusting for 3 covariates), two-sided `alpha = 0.05` at `80%` power can only detect **`partial R^2 >= 0.285` (`partial |r| >= 0.534`)**, leaving `DENSITY-AF-LONG` severely underpowered for realistic incremental density effects. |

---

## 2. Empirical Physiological & Waveform Verification (`results/physiological_code_verification_summary.csv`)

1. **Structural Integrity (`39/39` MAT files):** Every recording satisfies `len(AF_annotation) == len(rr) == len(QRSindex) - 1` with `max(|diff(QRSindex)/500 - rr| median) = 0.0000 s` and **zero** unexpected codes outside `{0, 1, NaN}`.
2. **Single `NaN` Annotation Diagnostic:** Across all 39 recordings, exactly **one** beat (`beat_idx = 194,660` in one subject, `207,959.916–208,167.108 s`, duration `207.2 s`) has `AF_annotation == NaN` and `rr == NaN`. Streaming the underlying 500-Hz ECG shows **`70.95%` `NaN` ECG samples inside that beat** (`67.68%` in the surrounding 10-second context), confirming `AF_annotation == NaN` marks the joined-part ECG gap.
3. **Window-Level & Within-Patient RR Separation (`Fig2`):**
   - `Code 0` (`342,799` clean 60-beat windows): Median RMSSD = `38.11 ms` (IQR `16.43–140.89 ms`), Median `dRR IQR/med` = `0.0200` (IQR `0.0124–0.0628`).
   - `Code 1` (`57,278` clean 60-beat windows): Median RMSSD = `218.02 ms` (IQR `173.27–274.89 ms`), Median `dRR IQR/med` = `0.2865` (IQR `0.2277–0.3603`).
   - Pooled AUROC (`label == 1` higher irregularity): `dRR IQR/med = 0.8795`, `RR CV = 0.8738`, `RR RMSSD = 0.8320`.
   - Paired dual-rhythm patients (`n = 29` with `>= 5` windows in each code): **`27/29 (93.1%)`** have `RMSSD(1) > RMSSD(0)` and `dRR_IQR(1) > dRR_IQR(0)`. In the 2 discordant patients, `Code 1` still exhibits high AF-range irregularity (`med RMSSD = 202.6 ms` and `285.8 ms`; `dRR IQR/med = 0.303` and `0.358`) alongside elevated `Code 0` variability (`252.8 ms` and `353.9 ms`), consistent with frequent non-AF ectopy/noise rather than reversed label polarity.
4. **500-Hz ECG Strip Inspection (`Fig1`):** Visual inspection confirms upright sinus P-waves with regular RR intervals in `Code 0` segments (`Subject B`: `1,094–1,284 ms`), absent P-waves with irregularly irregular RR intervals in `Code 1` (`340–1,394 ms`), and sharp beat-aligned transitions at `0 -> 1` and `1 -> 0` boundaries.
5. **Other Source Details Pending Author Confirmation (Separate from the Confirmed AF-Label Polarity):**
   - Whether organized **atrial flutter / atrial tachycardia** is coded as `0`, `1`, or absent from `Code 1`.
   - Whether all finite noisy non-AF intervals without false QRS detections represent verified sinus/non-AF rhythm.
   - Exact device clock drift over 5–8 days (Zenodo v6 metadata notes minor sampling-rate variation).

---

## 3. 39-Patient Multi-Day Coverage & Gap Audit (`results/coverage_and_gap_audit_summary.csv`)

Streaming all 39 500-Hz ECG files (~34 GB compressed HDF5) in 5M-sample chunks confirms exceptional multi-day completeness:

| Metric (`n = 39` patients) | Total | Mean | Median [IQR] | Range `[Min, Max]` |
| --- | --- | --- | --- | --- |
| Nominal ECG duration (h) | `6,403.93` | `164.20` | `167.94 [165.24–182.45]` | `[96.28, 183.37]` |
| Joined `NaN`-ECG gaps (h) | `0.041` | `0.001` | `0.000 [0.000–0.000]` | `[0.000, 0.041]` |
| Long-RR (`> 10 s`) contact loss (h) | `104.70` | `2.68` | `0.69 [0.27–4.22]` | `[0.03, 28.42]` |
| Known rhythm hours (`max_rr_gap = 10 s`) | `6,283.62` | `161.12` | `166.58 [157.92–174.29]` | `[95.94, 183.06]` |
| Valid rhythm fraction (`gap = 10 s`) | — | `0.9820` | `0.9946 [0.9746–0.9981]` | `[0.8279, 0.9998]` |
| Valid rhythm fraction (`gap = 5 s`) | — | `0.9798` | `0.9938 [0.9695–0.9979]` | `[0.8173, 0.9997]` |
| Valid rhythm fraction (`gap = 30 s`) | — | `0.9849` | `0.9959 [0.9832–0.9985]` | `[0.8453, 0.99999]` |
| Harmonized AF hours (`gap = 10 s`) | `711.75` | `18.25` | `11.65 [0.08–29.61]` | `[0.001, 115.05]` |
| Harmonized `runs_g0` AF runs (`gap = 10 s`) | `1,954` | `50.10` | `18.0 [2.0–53.0]` | `[1, 380]` |

Every single patient (`39/39`) has `>= 96.28 h` nominal monitoring and `>= 82.79%` valid known-rhythm coverage at `max_rr_gap = 10 s`, and all `39/39` are intermittent AF (`0 < B < 0.99`).

---

## 4. Use Case A — Termination Survival Benchmark Viability (`results/termination_benchmark_viability.csv`, `zenodo_vs_holter_cohort_comparison.csv`)

| Cohort / Rule | Patients (Total) | Monitoring (Known h) | Harmonized Runs `g0` | 6m Landmark Eps (Pts) | Defined 6h Density Eps (Pts) | 60m Terminations / All Term | Seq `>5` Prior Eps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `IRIDIA` | `152` | `6,687.1` | `388` | `226` (`121`) | `80` (`37`) | — | — |
| `LTAFDB` | `84` | `1,934.9` | `3,286` | `255` (`37`) | `254` (`36`) | — | — |
| `SHDB` | `93` | `2,330.5` | `751` | `137` (`43`) | `118` (`33`) | — | — |
| `ZENODO_V6` (`gap=10s`, **Strict `0%` unk**) | `39` | `6,283.6` | `1,954` | **`116`** (`16`) | **`101`** (`11`) | `84` / `109` | `63` |
| `ZENODO_V6` (`gap=10s`, **`<=5%` unk**) | `39` | `6,283.6` | `1,954` | **`175`** (`20`) | **`149`** (`14`) | `116` / `149` | `97` |
| `ZENODO_V6` (`gap=5s`, `<=5%` unk) | `39` | `6,269.2` | `2,676` | `169` (`20`) | `143` (`14`) | `110` / `136` | `89` |
| `ZENODO_V6` (`gap=30s`, `<=5%` unk) | `39` | `6,303.2` | `1,429` | `178` (`21`) | `150` (`15`) | `121` / `158` | `101` |

- **Key Scientific Opportunity:** Because `Zenodo v6` records `5–8 days` continuously per subject (`6,283.6 h` across just `39` subjects), it yields **`116–175` 6-min landmark episodes** (comparable to `SHDB`'s `137`!) AND preserves multi-day lookbacks (**`149`** defined at `24 h`, **`136`** at `48 h`) plus deep sequential patient histories (**`63–97` episodes with `> 5` prior resolved episodes**). Conversely, its unique-patient denominator is modest (`16–20` patients reaching `> 6 min` AF runs; the remaining `19–23` have only `< 6 min` paroxysmal runs), and `8` (`gap=10s` strict) patients contribute `>= 2` defined-density episodes (`7` with within-patient density variation).
- **Assessment (`CONDITIONAL GO`):** Ideal as a **true unseen 4th external validation cohort** for our **full-length manuscript** (testing whether `M17_LogisticHazard`, `M23_SurvivalPFN`, and `A5` personalization generalize out-of-distribution to 5–8 day wearable-patch monitoring, alongside sensitivity check for `<=5%` unknown pre-onset gaps and `5s/10s/30s` RR thresholds). **Do not rush it into the Dec 16 HRS 2027 abstract** while formal author label-taxonomy confirmation is pending and while the frozen 3-cohort (`618` episodes / `201` patients) results are already submission-ready.

---

## 5. Use Case B — `DENSITY-AF-LONG` Blinded Eligibility & Power Audit (`results/density_af_long_eligibility_blinded.csv`)

Strict outcome-blinded eligibility (`gap = 10 s`, primary SAP requires `0–48 h` history + `48–96 h` outcome, `>= 80%` valid coverage in both windows, `0 < B_0_48h < 1`):

| Window Pair | `gap` (s) | Coverage Gate | Duration Pass | Valid Coverage Pass | Defined Hist Density (`N_elig`) | Min Detectable Partial $R^2$ (80% Power, `df=N-4`) | Min Partial $\|r\|$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0–24h -> 24–48h` | `10` | `>= 80%` | `39` | `38` | `16` | `0.368` | `0.607` |
| **`0–48h -> 48–96h` (SAP Primary)** | `10` | `>= 80%` | `39` | `39` | **`22`** | **`0.285`** | **`0.534`** |
| `0–48h -> 48–96h` (SAP Primary) | `10` | `>= 90%` | `39` | `37` | `22` | `0.285` | `0.534` |
| `0–72h -> 72–144h` | `10` | `>= 80%` | `33` | `33` | `25` | `0.257` | `0.507` |

- **Assessment (`NO-GO` as standalone confirmatory study):** Although recording completeness is unexpectedly strong (`39/39` pass `>= 80%` coverage in `0–96 h`), `17/39` subjects spend `0%` time in AF during hours `0–48 h`, leaving only **`N = 22` eligible patients** (`25` in `0–72h -> 72–144h`). Detecting only effects with `partial R^2 >= 0.285` (`|r| >= 0.534`) means `DENSITY-AF-LONG` is severely underpowered for incremental AF density effects beyond burden. Do not unblind or launch `DENSITY-AF-LONG` as a primary hypothesis test; retain only as exploratory pilot context if needed alongside multi-day external data.

---

## 6. Verification & Artifacts
- **Tests (`tests/test_zenodo_viability.py`):** `4 passed in 0.53s` (physiological polarity `dRR IQR/med AUROC = 0.8795`, `27/29` dual-rhythm subjects; `39`-patient interval tiling & duration reconciliation; strict SAP blinding check; privacy hygiene check).
- **Figures:**
  - `figures/Fig1_ECG_Strips_0_vs_1_Verification.png` (500-Hz ECG waveforms & onset/offset transitions)
  - `figures/Fig2_RR_Irregularity_0_vs_1_Separation.png` (window & paired within-patient RR irregularity)
  - `figures/Fig3_Zenodo_V6_Viability_Overview.png` (coverage, phenotypes, `DENSITY-AF-LONG` eligibility, & termination benchmark yield)
