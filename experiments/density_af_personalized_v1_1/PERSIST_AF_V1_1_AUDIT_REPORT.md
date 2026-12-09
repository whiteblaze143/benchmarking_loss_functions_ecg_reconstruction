# PERSIST-AF V1.1 — Final Personalization Validity Audit & Unified HRS 2027 Report

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_personalized_v1_1/` (preserves all DENSITY-AF V2.1 and PERSIST-AF outputs untouched)

---

## 1. Isolation of Genuine Bayesian Adaptation (`isolated_adaptation_metrics.csv`, `isolated_adaptation_contrasts.csv`)

Evaluated on identical LOCO development folds using strictly density-free conventional history (`Arm D` covariates; verified zero density features in covariates or posterior hazard updates, 6-min delayed-entry, strictly `offset <= onset` causal updates):

| Model (Same ConvHistory Covariates) | LOCO Macro AUROC (Ep-Wtd) | LOCO Macro Brier (Ep-Wtd) | LOCO Macro AUROC (Pt-Wtd) | LOCO Macro Brier (Pt-Wtd) |
|---|---:|---:|---:|---:|
| `Ordinary_PE_NoFrailty` | 0.6687 | 0.2065 | 0.6396 | 0.2610 |
| `GammaFrailty_PriorOnly` (no updating) | 0.6291 | 0.2279 | 0.5953 | 0.2456 |
| **`GammaFrailty_PosteriorUpdated` (same fitted model)** | **0.7140** | **0.1915** | **0.6689** | **0.2327** |

- **Genuine Bayesian Adaptation (`PosteriorUpdated vs PriorOnly`, parameters held fixed):** `Δ AUROC = +0.0849 (+0.0369 to +0.1276)`, `Δ IPCW Brier = −0.0364 (−0.0495 to −0.0209)`.
- **Net Gain Over Ordinary Non-Frailty Survival (`PosteriorUpdated vs Ordinary_PE`):** **`Δ AUROC = +0.0453 (+0.0112 to +0.0737)`**, **`Δ IPCW Brier = −0.0151 (−0.0240 to −0.0069)`**.

---

## 2. Fixed-Target Sequential Adaptation Learning Curves (`fixed_target_learning_curves.csv`)

Evaluated on **identical target episodes** (`250` total eligible episodes across `30` patients with `>= 5` prior `>= 6-min` frailty-update episodes, of which `6` episodes are right-censored before `60 min` and receive zero IPCW weight, leaving `244` IPCW-evaluated episodes across `29` patients; note `339` episodes have `>= 5` prior complete AF episodes of any duration) with LOCO population parameters held fixed:

*(Note: `n_target_episodes = 250` in `fixed_target_learning_curves.csv` counts the `250`-episode risk set; `244` episodes across `29` patients carry positive IPCW weights `w1h > 0`.)*

| Most Recent Prior `>=6-min` Episodes | AUROC (1h) | IPCW Brier (1h) | Δ AUROC vs `0` (95% CI) | Δ Brier vs `0` (95% CI) |
|---|---:|---:|---|---|
| `0` (PriorOnly) | 0.5877 | 0.2207 | 0.0000 (ref) | 0.0000 (ref) |
| `1` | 0.7136 | 0.1570 | +0.1259 (+0.0400 to +0.2195) | −0.0637 (−0.0803 to −0.0423) |
| `2` | 0.7443 | 0.1411 | +0.1566 (+0.0402 to +0.2678) | −0.0796 (−0.1037 to −0.0499) |
| `3` | 0.7489 | 0.1350 | +0.1613 (+0.0413 to +0.2854) | −0.0857 (−0.1110 to −0.0532) |
| `5` | 0.7315 | 0.1348 | +0.1439 (+0.0157 to +0.2648) | −0.0859 (−0.1148 to −0.0500) |
| `All` | 0.7218 | 0.1322 | +0.1341 (−0.0069 to +0.2608) | −0.0885 (−0.1197 to −0.0510) |

IPCW Brier decreases monotonically as prior patient episodes accumulate (`0.2207 → 0.1322`).

---

## 3. Genuine LTAFDB-Independent External Transfer (`ltafdb_independent_transfer.csv`)

LTAFDB was completely excluded from training, scaling, imputation, prior estimation, and evaluation:
- **`IRIDIA → SHDB` (`137` ep, `43` pts):** `Ordinary_PE` AUROC `0.5812` (`Brier 0.2666`) → `GammaFrailty_PriorOnly` `0.4242` (`0.4153`) → **`GammaFrailty_PosteriorUpdated (F)` `0.6709 (0.548–0.756)`** (`Brier 0.2597`). Adding density (`G, H, I`): `AUROC 0.6606–0.6719`, `Brier 0.2594–0.2668`.
- **`SHDB → IRIDIA` (`226` total landmark episodes across `121` pts, of which `6` are right-censored before `60 min` leaving `220` IPCW-evaluated episodes):** `Ordinary_PE` AUROC `0.5950` (`Brier 0.2908`) → `GammaFrailty_PriorOnly` `0.6489` (`0.2508`) → **`GammaFrailty_PosteriorUpdated (F)` `0.6591 (0.551–0.767)`** (`Brier 0.2422`; patient-weighted AUROC `0.667`). Adding density (`G, H, I`): `AUROC 0.6514–0.6548`, `Brier 0.2410–0.2445`. Note: `IRIDIA → SHDB` patient-weighted AUROC is `0.547`, so directional transfer is encouraging without establishing conclusive generalizability.

---

## 4. Strong Comparators, Calibration, Observed-Density Subset, & Bridging (`strong_comparator_and_density_contrasts.csv`, `bayesian_bridging_sensitivity.csv`, `fig_v1_1_calibration.png`)

- **Strong Comparators (conditional fixed-prediction LOCO Macro bootstraps):** `BayesFrailty ArmF` outperforms `DiscreteLogit ArmD` (`Δ AUROC = +0.0359 [+0.0014 to +0.0662]`), and **no statistically significant difference was detected** against `LightGBM ArmD` (`Δ AUROC = +0.0128 [−0.0304 to +0.0498]`, `Δ Brier = −0.0062`), `SurvivalPFN ArmD` (`Δ AUROC = +0.0148 [−0.0299 to +0.0580]`, `Δ Brier = −0.0096`), or `CompactGRU ArmF` (`Δ AUROC = +0.0120 [−0.0254 to +0.0431]`, `Δ Brier = −0.0001`). Note: `CompactGRU` achieves slightly higher patient-weighted AUROC (`0.6742` vs `0.6689`).
- **Calibration:** Cohort-specific miscalibration persists (`fig_v1_1_calibration.png`: IRIDIA overpredicts absolute termination risk due to its 26.1% base rate vs LTAFDB 75.7%).
- **Density Contrasts on Observed Prior Defined-Density Subset (`404` episodes across `82` pts with `>= 1` prior defined-density episode among all `618` landmark episodes; `391` episodes across `77` pts have both current and prior defined density):** Neither `BayesFrailty H vs F` (`Δ AUROC = +0.0170 [−0.0259 to +0.0609]`, `Δ Brier = −0.0074 [−0.0197 to +0.0049]`) nor `I vs G` (`+0.0223 [−0.0155 to +0.0588]`) reaches significance, indicating **no consistent incremental predictive benefit** from density after personalization. `SurvivalPFN I vs G` (`+0.0107 [+0.0017 to +0.0203]` overall, `+0.0112 [−0.0050 to +0.0295]` in the `404`-episode subset, `Δ Brier = −0.0028 [−0.0049 to −0.0009]`) is retained transparently.
- **Endpoint & Exposure Scope:** Exposure is preceding 6-hour AF density, and the endpoint is AF-to-non-AF termination after a 6-minute landmark (not spontaneous conversion to sinus rhythm).
- **Bayesian Bridging Sensitivity:** Under both `30s` (`447` ep: `ArmD 0.673 / 0.238` → `ArmF 0.685 / 0.222`) and `60s` (`432` ep: `ArmD 0.694 / 0.233` → `ArmF 0.736 / 0.212`) bridging, Bayesian adaptation improves performance while adding density (`G, H, I`) degrades both AUROC and Brier.

---

## 5. Unified Heart Rhythm 2027 Abstract (`2,165 / 2,500` Characters Including Spaces, Excluding Title)

**Title:** Does Atrial Fibrillation Density Reflect Episode Persistence? A Multicohort Study Using Patient-Adaptive Survival Modeling

**Background:** Atrial fibrillation (AF) density quantifies temporal concentration beyond cumulative burden, yet whether it reflects patient-level persistence or dynamic termination propensity remains unclear.  
**Objective:** To decompose within- and between-patient AF density associations with episode termination and test whether density adds predictive value beyond patient-adaptive survival modeling.  
**Methods:** We analyzed 349 ambulatory ECG recordings from IRIDIA-AF, SHDB-AF, and LTAFDB. Known-onset AF episodes with 6-hour preceding rhythm history were landmarked at 6 minutes (618 episodes; 201 patients). Contextual Cox models separated within- and between-patient density associations. A causal Bayesian Gamma-frailty piecewise-exponential model updated patient termination propensity sequentially from prior observed episodes, and was compared against ordinary survival, LightGBM, SurvivalPFN, and a compact GRU under leave-one-cohort-out (LOCO) validation.  
**Results:** Among 452 episodes with defined density (106 patients), higher burden-adjusted density associated with slower termination (HR 0.946 per +0.10, 95% CI 0.899-0.996). Contextual decomposition revealed opposing associations: between-patient HR 0.844 (0.772-0.922) vs within-patient HR 1.076 (1.015-1.140; p<0.001), though within-patient reversal attenuated without LTAFDB (HR 0.999). In LOCO validation, Bayesian posterior adaptation improved macro AUROC from 0.629 (prior-only) and 0.669 (ordinary survival) to 0.714 (Brier 0.1915 vs 0.2065, p<0.05), performing comparably to LightGBM (0.701), SurvivalPFN (0.699), and GRU (0.702), and transferring bidirectionally without LTAFDB (IRIDIA->SHDB AUROC 0.671; SHDB->IRIDIA 0.659). On identical 5+-prior-episode targets (n=250), Brier fell monotonically from 0.221 (0 prior) to 0.135 (3 prior). Adding absolute or patient-relative density to the Bayesian adaptive model did not improve prediction (AUROC 0.683-0.695 vs 0.714).  
**Conclusion:** AF density exhibits distinct between- and cohort-dependent within-patient associations with termination, but adds no consistent predictive value once patient-specific termination propensity is sequentially learned.
