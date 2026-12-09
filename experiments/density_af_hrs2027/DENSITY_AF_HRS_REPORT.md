# DENSITY-AF — History-Dependent Termination and Reinitiation Dynamics (Heart Rhythm 2027 Report)

**Date:** 2026-12-09  
**Cohorts:** Annotated ambulatory Holter ECG from `IRIDIA-AF` (`167` records, `152` patients, `6,690.5 h`), `SHDB-AF` (`98` records, `93` patients, `2,330.7 h`), and `LTAFDB` (`84` records, `84` patients, `1,960.6 h`) — total `349` recordings, `329` patients (`10,981.8 h`).  
**Scope:** Strictly uses frozen canonical annotations (`entrench_af/results/run_20261128T042010Z_cc84d8b0`) and raw ambulatory ECG waveforms. Preserves the December 8 MIMIC-III frozen report without expanding MIMIC or training AF detectors.

---

## 1. Experiment 0 — Canonical Eligibility & Reconciliation (`density_af_eligibility.csv`, `density_af_landmark_manifest.csv`)

- **Reconciliation:** `8,540` raw AF intervals (`IRIDIA: 388`, `SHDB: 794`, `LTAFDB: 7,358`) harmonize (`g=0`) into `4,425` AF runs, of which `4,337` have known onset and `3,299` have full `6-hour` (`21,600 s`) known pre-onset observation (`unknown_sec = 0`).
- **6-Minute Primary Landmark (`360 s`):** **`618` eligible episodes** across `201` patients (`216` recordings): `452` with defined Charitos density (`106` patients: `IRIDIA 80`, `SHDB 118`, `LTAFDB 254`) and `166` with `zero_af_burden` (`IRIDIA 146`, `SHDB 19`, `LTAFDB 1`). `347` episodes terminate within `60 min` (`205` `AF_to_sinus`, `142` `AF_to_other_nonAF`), `12` are right-censored within `60 min`, and `59` are right-censored overall.
- **Secondary Landmarks:** `30 min`: `345` episodes (`183` pts, `196` defined); `60 min`: `266` episodes (`162` pts, `135` defined); `120 min`: `187` episodes (`131` pts, `84` defined).

---

## 2. Experiment 1 (RQ1) — Burden-Conditioned Density–Termination Relationship (`density_burden_response.csv`)

- **Total Association Conditional on Burden (`M3`: Duration + Burden + Density, `n = 452`, `106` pts):** Higher `6 h` pre-onset density is associated with **slower** subsequent termination (`HR = 0.946` per `+0.10` density, 95% CI `0.899–0.996`, `p = 0.035`), directionally consistent across all three cohorts (`IRIDIA: 0.962`, `SHDB: 0.938`, `LTAFDB: 0.950`).
  - *Standardized 1-hour termination probabilities* (spline discrete-time survival, `1,000` patient-cluster bootstraps):
    - Moderate burden (`0.15–0.40`): `0.843 (0.680–0.928)` at `D = 0.50` vs `0.790 (0.654–0.885)` at `D = 0.80`.
    - High burden (`0.40–0.85`): `0.849 (0.693–0.931)` at `D = 0.50` vs `0.798 (0.656–0.897)` at `D = 0.80`.
- **Incremental Association Conditional on Conventional History (`M5`: + `log_runs`, `log_recency`, `longest_share`, `log_last_dur`):** Density attenuates to null (`HR = 1.039 [0.964–1.119], p = 0.317`; 1-h AUROC `0.7376` vs `0.7372`), showing that conventional episode descriptors absorb the between-patient/between-episode signal.
- **Within-Patient Comparison (`360` episodes, `46` patients):** Stratified by patient, higher pre-onset density shows the opposite direction (`HR = 1.082 [1.016–1.152], p = 0.014`), indicating that the burden-adjusted persistence signal (`HR = 0.946`) reflects between-patient / between-episode phenotype differences rather than a uniform within-patient effect.

---

## 3. Experiment 2 (RQ2) — Density and Early AF Entrenchment (`density_duration_interactions.csv`)

- **Dominant Entrenchment Effect:** Across elapsed AF duration, conditional 1-hour termination probability drops steeply from `81.8–87.6%` at `6 min` to `42.9–50.9%` at `60 min` and `21.8–28.5%` at `240 min`.
- **No Significant Density × Duration Interaction:**
  - Landmark-specific burden-adjusted HRs per `+0.10` density remain nearly constant across elapsed duration: `0.946 (p = 0.035)` at `6 min`, `0.950 (p = 0.103)` at `30 min`, `0.935 (p = 0.080)` at `60 min`, and `0.925 (p = 0.118)` at `120 min`.
  - Adding `q(D, t)` does not improve held-out prediction (`patient_5fold_cv`: `NoInteraction` AUROC `0.6392` / Brier `0.2195` vs `DensityXDuration` AUROC `0.6384` / Brier `0.2196`; `LightGBM` AUROC `0.6227` / Brier `0.2267`).

---

## 4. Experiment 3 (RQ3) — Termination (`AF→nonAF`) vs Reinitiation (`nonAF→AF`) (`alternating_transition_models.csv`)

- **Termination (`AF→nonAF`, `n = 452`, `428` offsets):** `HR = 0.946 (0.899–0.996, p = 0.035)`; attenuated when adding Hawkes transition memory (`HR = 0.971 [0.920–1.024], p = 0.278`). Cause-specific `AF→sinus` (`SHDB + LTAFDB`, `n = 372`): `HR = 0.949 (0.875–1.029, p = 0.203)`.
- **Reinitiation (`nonAF→AF`):**
  - *Frozen pre-onset 6 h* (`n = 3,029`, `128` pts, `2,927` reinitiations): `HR = 0.993 (0.944–1.044, p = 0.772)` overall; `0.992 (p = 0.750)` at `60 min`; `0.994 (p = 0.834)` at `15 min`; `0.988 (p = 0.610)` after confirmed sinus.
  - *Updated pre-offset 6 h* (`n = 3,223`, `192` pts, `3,055` reinitiations): `HR = 0.983 (0.937–1.030, p = 0.465)` overall; `0.981 (p = 0.417)` after confirmed sinus.
- **Conclusion:** Burden-adjusted Charitos density aligns modestly with **persistence** (slower termination), **not** faster AF reinitiation.

---

## 5. Experiment 4 (RQ4) — Multi-Timescale & Exponential Memory (`multiscale_history_ablation.csv`)

Evaluated on identical `6-h` full-lookback support (`n = 618` episodes, `201` patients):
- Under **Leave-One-Cohort-Out (LOCO)** validation, `30-min` (`AUROC 0.768`, `Δ = +0.065 [0.014–0.114]`, `Brier 0.195`) and `1-h` (`AUROC 0.766`, `Δ = +0.063 [0.007–0.112]`) windows, as well as `6h Primary + Exponential Memory` (`τ = 5–180 min`: `AUROC 0.779`, `Δ = +0.076 [0.036–0.115]`, `Brier 0.200`), substantially outperform `6h Primary Burden + Density` (`AUROC 0.703`, `Brier 0.216`) and `6h Burden` (`AUROC 0.652`, `Brier 0.223`).
- Naive concatenation of all `35–45` multi-timescale features overfits across cohorts (`LOCO AUROC 0.646 / 0.635`).

---

## 6. Experiment 5 (RQ5) — Quality-Gated ECG Electrophysiology (`electrophysiological_feature_analysis.csv`)

- **SQI Pass Rates (`0–300 s` pre-landmark, `bSQI >= 0.80`):** `IRIDIA 94.2% (213/226)`, `SHDB 95.6% (131/137)`, `LTAFDB 90.2% (230/255)`.
- **Associations with Pre-Onset Density (`n = 421`, `101` pts, adjusted for burden & cohort, clustered SE):** Higher density associates with higher `AFR` (`+0.071 Hz` per `+0.10` density, `p = 0.038`), higher `f-wave envelope` (`+0.00287 mV`, `p = 0.0006`), and higher `RR IQR/median` (`+0.0117`, `p = 0.034`).
- **No Attenuation:** Adding EP features to the Cox model leaves the density HR unchanged (`0.940 [0.893–0.989]` → `0.943 [0.898–0.991]`). Higher ventricular rate independently associates with slightly faster termination (`HR = 1.0055/bpm, p = 0.009`).

---

## 7. Experiment 6 (RQ6) — Compact ML & Internal-External Validation (`internal_external_prediction_results.csv`, `patient_bootstrap_contrasts.csv`)

- **Contrast 1 (`Arm C vs B`: Density beyond Burden):** Improves LOCO `DiscreteLogit` AUROC (`0.652 → 0.703`, `Δ = +0.0508 [+0.0123 to +0.0902]`) and Brier (`0.223 → 0.216`, `Δ = −0.0075 [−0.0130 to −0.0020]`).
- **Contrast 2 (`Arm E vs D`: Density beyond Conventional History):** Conventional episode history (`Arm D`) achieves `AUROC 0.797–0.805` (5-fold CV) and `0.779–0.787` (LOCO); adding density (`Arm E`) provides **no incremental gain** (`Δ AUROC = −0.0011` DiscreteLogit CV, `+0.0009` LightGBM CV, `−0.0008` SurvivalPFN CV; all 95% CIs span zero).
- **Model Families:** `DiscreteLogit`, `LightGBM`, `SurvivalPFN`, and `CompactGRU` (`Arm G`: 5-fold CV AUROC `0.802`, LOCO `0.760`, `cal_slope 1.11`) converge on the same conclusion: detailed short-term episode history drives termination predictability, while Charitos density summarizes part of that history beyond burden alone.

---

## 8. Draft Heart Rhythm 2027 Abstract (`<= 2,500` Characters Including Spaces)

**Title:** Does Atrial Fibrillation Density Characterize Episode Persistence or Reinitiation? A Multicohort Machine Learning Study

**Background:** Atrial fibrillation (AF) density quantifies temporal clustering beyond cumulative burden, yet whether higher density reflects prolonged episode persistence, rapid reinitiation, or modifies early AF entrenchment remains unknown.  
**Objective:** To determine whether preceding AF density is associated with subsequent AF termination and reinitiation, varies with elapsed AF duration, and adds predictive value beyond conventional episode history.  
**Methods:** We analyzed 349 continuous ambulatory ECG recordings (329 patients; 10,982 hours) across IRIDIA-AF, SHDB-AF, and LTAFDB. Known-onset AF episodes with 6-hour pre-onset observation were landmarked at 6, 30, 60, and 120 minutes (n=618 at 6 min; 452 with defined Charitos density). Patient-clustered Cox, spline discrete-time survival, LightGBM, SurvivalPFN, and compact GRU models evaluated 1-hour termination and post-offset reinitiation under 5-fold patient CV and leave-one-cohort-out (LOCO) validation.  
**Results:** Conditional on 6-hour burden, higher pre-onset density was associated with slower termination (HR 0.946 per +0.10 density, 95% CI 0.899–0.996, p=0.035), corresponding to lower standardized 1-hour termination probability at high vs moderate density (79.8% vs 84.9% at high burden), whereas within-patient comparisons showed HR 1.082 (1.016–1.152). Conditional 1-hour termination fell steeply with elapsed duration (87.6% at 6 min to 50.9% at 60 min at D=0.50), but density-by-duration interaction did not improve held-out prediction (5-fold CV AUROC 0.638 vs 0.639). In alternating transition models, density was unassociated with AF reinitiation (n=3,029; HR 0.993, p=0.772; updated pre-offset HR 0.983, p=0.465). Adding density to burden improved LOCO AUROC (0.652 to 0.703; +0.051, p<0.05), but adding density to conventional episode history yielded no incremental gain across DiscreteLogit (0.797 to 0.796), LightGBM (0.800 to 0.800), or SurvivalPFN (0.805 to 0.805). Short-window (30-min) and exponential-memory features outperformed 6-hour density in LOCO (AUROC 0.768–0.779). Quality-gated 5-minute ECG features (AFR, f-wave amplitude) differed modestly by density but did not attenuate the termination association.  
**Conclusion:** Conditional on burden, higher AF density modestly characterizes episode persistence rather than rapid reinitiation and does not alter early AF entrenchment trajectories, with its predictive information largely captured by recent episode-history descriptors.

*(Character count check: ~2,340 characters including spaces, excluding title — within the 2,500-character HRS limit.)*
