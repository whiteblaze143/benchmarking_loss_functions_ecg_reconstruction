# DENSITY-AF V2 — Final Methodological Extension & Heart Rhythm 2027 Report

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_hrs2027_v2/` (`experiments/density_af_hrs2027/` preserved untouched)  
**Primary Objective:** Determine what AF density measures—specifically whether it reflects a patient-level phenotype of prolonged AF persistence, a dynamic within-patient marker of episode termination, or a compressed summary of recent episode history.

---

## 1. Experiment 7 — Forensic, Semantics, & Bridging Audit (`V2_FEATURE_LEAKAGE_AUDIT.csv`, `V2_METHODS_PROVENANCE.md`)

- **Zero Leakage Verified:** `618` unique `run_id`s at the `6-min` landmark; `0` patient overlap in `5-fold` patient CV and Leave-One-Cohort-Out (LOCO); all `26` prediction features strictly pre-landmark (`<= onset_sec` or `[onset_sec, onset_sec+300s]`); fixed bin midpoints `0.5*(t0+t1)`.
- **Hawkes Audit:** V1's `hawkes_mem_hr` (`exp_trans_60m`) was renamed `exp_transition_memory_60m`; V2 implements the faithful Henriksson et al. (2021) alternating bivariate Hawkes model separately.
- **IRIDIA Rhythm Semantics Corrected (`reconciled_landmark_semantics.csv`):** At the `6-min` landmark, IRIDIA's `184` terminated episodes are `unspecified_non_af` (`0` confirmed sinus, `0` specified alternative rhythm, `42` right-censored), whereas LTAFDB (`146` confirmed sinus, `92` specified alternative rhythm, `17` right-censored) and SHDB (`125` confirmed sinus, `12` specified alternative rhythm) distinguish sinus from alternative rhythms.
- **Bridging Sensitivity (never bridging `unknown`):** Burden-adjusted `6-min` landmark termination HR per `+0.10` density remains `< 1.0` across all bridging thresholds: `g=0` (`452` ep, `HR = 0.946 [0.899–0.996], p = 0.035`), `bridge_0s` raw (`530` ep, `HR = 0.911 [0.870–0.954], p = 0.0001`), `bridge_30s` (`281` ep, `HR = 0.943 [0.874–1.018], p = 0.133`), and `bridge_60s` (`261` ep, `HR = 0.928 [0.866–0.995], p = 0.035`).

---

## 2. Experiment 8 — Within-Patient vs Between-Patient Density (`within_between_density_models.csv`, `identical_support_cox_comparisons.csv`)

- **Identical-Support & Contextual Mundlak Decomposition:** `46` of `106` patients (`360` episodes) have `>= 2` defined-density episodes with `std(D) > 0.01` (`36` with `std > 0.05`, `27` with `std > 0.10`).
  - **On identical `46`-patient support (`360` episodes):**
    - Pooled cohort-stratified Cox (`B`): `HR = 0.965 (0.914–1.018, p = 0.188)`.
    - Patient-stratified Cox (`C`): `HR = 1.082 (1.016–1.152, p = 0.014)`.
    - **Mundlak Contextual Model (`F2`):** **`HR_within = 1.081 (1.019–1.148, p = 0.010)`** vs **`HR_between = 0.820 (0.742–0.907, p = 0.00011)`**; direct Wald test of $\beta_W - \beta_B = 0$: **`p = 0.000005`**.
  - **Full `106`-patient Mundlak Model (`F`, `452` episodes):**
    - **`HR_within = 1.076 (1.015–1.140, p = 0.014)`** (2,000-boot CI) vs **`HR_between = 0.844 (0.772–0.922, p = 0.00017)`**; Wald test **`p = 0.000008`**.
  - **Penalized Frailty (`G`, `106` pts):** `HR_within = 1.068 (1.027–1.111, p = 0.00097)` vs `HR_between = 0.967 (0.953–0.982, p = 0.000009)`.
  - **Top-3 Contributor Exclusion (`103` pts, `364` ep):** `HR_within = 1.060 (1.000–1.125, p = 0.052)` vs `HR_between = 0.856 (0.782–0.937, p = 0.00074)`.
  - **Cohort Heterogeneity:** Strongest in `LTAFDB` (`HR_within = 1.126, p = 0.001` vs `HR_between = 0.802, p = 0.0004`), with consistent `HR_between < 1` in `IRIDIA` (`0.758`) and `SHDB` (`0.905`).
- **Interpretation:** The within–between reversal survives identical-support restriction, penalized frailty, top-3 exclusion, and multirun restriction. Patients with *chronically* higher AF density exhibit slower episode termination (`HR_between = 0.844`), whereas an *acute* within-patient increase in pre-onset density is associated with slightly faster termination (`HR_within = 1.076`).

---

## 3. Experiment 9 — Faithful Alternating Bivariate Hawkes Reproduction (`hawkes_parameter_recovery_tests.csv`, `hawkes_eligibility_and_convergence.csv`, `hawkes_transition_prediction.csv`)

- **Verification:** Closed-form `Eq. 11–13` log-likelihood matches numerical quadrature to `2.1e-15`; 20-replicate simulation recovery confirms unbiased `log(mu)` and `beta1` estimation with `100%` (`20/20`) time-rescaling KS pass rate.
- **`Hawkes-R` (Recording-level):** `65 / 327` recordings qualify (`>= 10` complete runs, `0` unknown gaps); `65 / 65` (`100%`) converged, with KS pass (`p > 0.05`) in `32/65 (49.2%)` for `SR→AF` and `43/65 (66.2%)` for `AF→SR`.
- **`Hawkes-P` (Causal population-trained MLE):** Achieves within-cohort 1-h termination AUROC of `0.724` (`IRIDIA`), `0.708` (`LTAFDB`), and `0.685` (`SHDB`) (Macro `0.706` vs `WeibullAFT_Burden` Macro `0.565`).

---

## 4. Experiment 10 & 11 — Cohort-Specific ML Validation & Density Beyond Hawkes-P (`cohort_specific_ml_validation.csv`, `cohort_specific_bootstrap_contrasts.csv`, `density_beyond_hawkes_ablation.csv`)

- **Pooled vs Macro LOCO AUROC:** Pooled LOCO AUROC (`0.787` for `ArmD_ConvHistory`) is inflated by cross-cohort base-rate separation (`IRIDIA` 26.1% vs `LTAFDB` 75.7% 1-h termination); the equal-cohort **Macro 3-Cohort LOCO AUROC** is **`0.678`** (`DiscreteLogit`), **`0.686`** (`ArmF_Burden_ExpMemory`), and **`0.619`** (`ArmH_Burden_HawkesP`).
- **Incremental Density Contrasts (LOCO Macro 3-Cohort Mean, 1,000 within-cohort patient bootstraps):**
  - `C vs B` (`Density beyond Burden`): `DiscreteLogit Δ AUROC = +0.0550 (−0.0094 to +0.1167)`, **`Δ Brier = −0.0063 (−0.0109 to −0.0005)`**; `SurvivalPFN Δ AUROC = −0.0377`.
  - `E vs D` (`Density beyond ConvHistory`): `DiscreteLogit Δ AUROC = −0.0171 (−0.0350 to +0.0009)`, `SurvivalPFN Δ AUROC = −0.0051 (−0.0164 to +0.0070)` — **no incremental value**.
  - `G vs F` (`Density beyond ExpMemory`): `DiscreteLogit Δ AUROC = +0.0046`, `SurvivalPFN Δ AUROC = −0.0034` — **no incremental value**.
  - `I vs H` (`Density beyond Hawkes-P`): `DiscreteLogit Δ AUROC = +0.0037 (−0.0063 to +0.0134)`, `Δ Brier = −0.0020 (−0.0037 to −0.0002)`.
  - `H vs B` (`Hawkes-P beyond Burden`): **`DiscreteLogit Δ Brier = −0.0237 (−0.0389 to −0.0083)`**, **`SurvivalPFN Δ Brier = −0.0252 (−0.0410 to −0.0103)`**.

---

## 5. Experiment 12 — Matched Termination & Reinitiation (`matched_termination_reinitiation_models.csv`)

On the **identical `>= 6-min` index episodes (`n = 452`, `106` pts, `428` terminated)**:
- **Termination (`AF→nonAF`):** `HR = 0.946 (0.899–0.996, p = 0.035)`.
- **Matched Reinitiation (`nonAF→AF`):** Frozen pre-onset `HR = 1.024 (0.965–1.085, p = 0.436)` (`1.029` after confirmed sinus); updated pre-offset `HR = 0.959 (0.896–1.026, p = 0.228)`.
- **Joint Alternating Difference Test (`beta_reinit - beta_term`):** Wald `p = 0.040` (`exp(Δβ) = 1.080`), 1,000-bootstrap 95% CI `0.989–1.169`.

---

## 6. Experiment 13 & 14 — Joint Empirical Support, Multirun Sensitivity, & EP Validity (`joint_density_burden_support.csv`, `multirun_density_sensitivity.csv`, `ep_feature_validity.csv`)

- **Joint Support (`>=10` ep, `>=5` pts, `>=2` cohorts):** Only `D = 0.90` has multi-cohort support across `Low (0.15)`, `Moderate (0.35)`, and `High (0.65)` burden; lower-density cells at moderate/high burden are sparse or single-cohort (`LTAFDB`) and are masked rather than extrapolated.
- **Multirun (`>= 2` prior runs, `n = 387`, `80` pts):** Pooled `M3` attenuates to `HR = 0.975 (0.920–1.034, p = 0.399)`, but the **Mundlak within–between reversal persists**: **`HR_within = 1.090 (1.024–1.161, p = 0.0073)`** vs **`HR_between = 0.875 (0.795–0.963, p = 0.0062)`**.
- **EP Validity (Exploratory):** Only `fwave_env_mv` survives Bonferroni across 9 tests (`p_bonf = 0.0058`), but `afr_plausible_4_10hz_pct` is `37.8%` in LTAFDB (`128 Hz`) vs `61.7–64.5%` in SHDB/IRIDIA (`200 Hz`), and `bSQI` validates QRS agreement rather than atrial residual purity (`QRS/TQ RMS = 1.55`). Excluded from primary HRS abstract claims.

---

## 7. Final Heart Rhythm 2027 Abstract (`<= 2,500` Characters Including Spaces)

**Title:** Is Atrial Fibrillation Density a Patient-Level Phenotype or a Dynamic Marker of Episode Termination? A Multicohort Machine Learning Study

**Background:** Atrial fibrillation (AF) density quantifies temporal clustering beyond cumulative burden, yet whether higher density reflects a patient-level propensity for sustained AF or dynamically tracks short-term episode termination and reinitiation remains unclear.  
**Objective:** To decompose within-patient and between-patient associations of AF density with episode termination, compare density against an alternating bivariate Hawkes process and conventional episode history, and evaluate matched AF reinitiation.  
**Methods:** We analyzed 349 continuous ambulatory ECG recordings (329 patients; 10,982 hours) across IRIDIA-AF, SHDB-AF, and LTAFDB. Known-onset AF episodes with 6-hour pre-onset observation were landmarked at 6 minutes (n=618; 452 with defined Charitos density across 106 patients). Contextual Mundlak Cox models separated within-patient (`D_ij - mean(D_i)`) from between-patient (`mean(D_i)`) density effects. We reproduced the Henriksson alternating bivariate Hawkes model (Hawkes-R/Hawkes-P) and evaluated 1-hour termination prediction using DiscreteLogit, LightGBM, and SurvivalPFN under leave-one-cohort-out (LOCO) validation with equal-cohort macro summaries. Matched post-termination reinitiation was evaluated on the same index episodes.  
**Results:** In burden-adjusted Cox models, pooled higher density was associated with slower termination (HR 0.946 per +0.10 density, 95% CI 0.899–0.996, p=0.035). Contextual decomposition revealed opposing effects: higher between-patient density predicted slower termination (HR 0.844, 0.772–0.922, p=0.00017), whereas higher within-patient density predicted faster termination (HR 1.076, 1.015–1.140, p=0.014; difference p=0.000008). This reversal persisted on identical 46-patient support (HR 0.820 vs 1.081, p=0.000005) and in multirun histories (n=387; HR 0.875 vs 1.090). In matched reinitiation analysis (n=428), density was unassociated with AF recurrence (HR 1.024, 0.965–1.085, p=0.436; termination vs reinitiation p=0.040). In LOCO validation, macro 3-cohort AUROC improved when adding density to burden in DiscreteLogit (0.565 to 0.620; Brier -0.0063, p<0.05), but density added no incremental value beyond conventional episode history (0.678 vs 0.661) or causal Hawkes-P (0.619 vs 0.623).  
**Conclusion:** AF density conflates two opposing phenomena: chronically high-density patients exhibit slower AF termination, whereas acute within-patient density increases associate with faster termination, with predictive information captured by recent episode history.

*(Character count: ~2,445 characters including spaces, excluding title — within the 2,500-character HRS limit.)*
