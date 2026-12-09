# PERSIST-AF — Patient-Adaptive Rhythm History Survival Modeling Final Report

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_personalized/` (V2.1 submission package preserved untouched)  
**Primary Objective:** Determine whether explicitly modeling patient-specific AF termination propensity changes the incremental predictive value of absolute or patient-relative AF density.

---

## 1. Experiment 0 — Personalization Feasibility (`personalization_eligibility.csv`)

- **All `6-min` Landmark Episodes (`n = 618`, `201` patients):** `491` episodes (`127` patients) have `>= 1` prior complete AF episode; `438` (`94` pts) have `>= 2`; `403` (`83` pts) have `>= 3`; `339` (`59` pts) have `>= 5`; `277` (`38` pts) have `>= 10`.
- **Past-Only Relative Density Support:** `404` episodes (`82` pts) have `>= 1` prior defined-density episode; among the `452` defined-density episodes (`106` pts), `391` (`77` pts) have `>= 1` prior defined-density episode.

---

## 2. Experiment 1–3 — Hierarchical Patient-Adaptive Survival & Density Ablations (`personalized_survival_ablation.csv`, `density_contextual_incremental_value.csv`)

Evaluated under **Leave-One-Cohort-Out (LOCO) Macro 3-Cohort Mean** (episode-weighted; primary metric = **1-h IPCW Brier score**):

| Model & Arm | LOCO Macro AUROC | LOCO Macro IPCW Brier | Calibration Slope |
|---|---:|---:|---:|
| `DiscreteLogit ArmD` (Conv. History) | 0.6781 | 0.1942 | 0.899 |
| `LightGBM ArmD` (Conv. History) | 0.7012 | 0.1976 | 0.915 |
| `SurvivalPFN ArmD` (Conv. History) | 0.6992 | 0.2010 | 1.729 |
| `BayesianGammaFrailty ArmD_Pop` (No Frailty) | 0.6291 | 0.2142 | 0.753 |
| **`BayesianGammaFrailty ArmF` (Personalized)** | **0.7140** | **0.1915** | **1.027** |
| `CompactGRU ArmF` (Personalized) | 0.7020 | 0.1916 | 1.052 |
| `BayesianGammaFrailty ArmG` (+Abs Density) | 0.6871 | 0.1937 | 0.894 |
| `BayesianGammaFrailty ArmH` (+Rel Density) | 0.6948 | 0.1912 | 0.836 |
| `BayesianGammaFrailty ArmI` (+Abs & Rel Density) | 0.6834 | 0.1934 | 0.818 |

- **Primary Contrast `F vs D` (Value of Personalization):**
  - `BayesianGammaFrailty`: **Δ AUROC = `+0.0849` (`95% CI +0.0326 to +0.1275`)**, **Δ IPCW Brier = `−0.0228` (`95% CI −0.0319 to −0.0136`)**!
  - `BayesianGammaFrailty ArmF` also outperforms all population-trained ML models on both episode-weighted (`AUROC 0.7140`, `Brier 0.1915`) and patient-weighted (`AUROC 0.6689`, `Brier 0.2327` vs `LightGBM ArmD 0.6583 / 0.2374`) LOCO macro metrics, and holds under **Leave-LTAFDB-Out (`IRIDIA + SHDB` macro)**: `AUROC 0.6803 → 0.7086`, `Brier 0.2224 → 0.2087`.
  - In contrast, adding 10 un-regularized contextual summary features to `DiscreteLogit` (`ArmF_Personalized`) overfits across cohorts (`AUROC 0.5979`, `Brier 0.3042`), demonstrating that **hierarchical Bayesian partial pooling** is the key mechanism for personalization in small patient samples.
- **Primary Contrasts `G vs F`, `H vs F`, `I vs G` (Does Density Add Value After Personalization?):**
  - In `BayesianGammaFrailty`: `G vs F` (+AbsDensity): `Δ AUROC = −0.0269 (−0.0510 to −0.0057)`, `Δ Brier = +0.0023`; `H vs F` (+RelDensity): `Δ AUROC = −0.0192 (−0.0468 to +0.0067)`, `Δ Brier = −0.0003 (−0.0059 to +0.0055)`; `I vs G`: `Δ AUROC = −0.0036`, `Δ Brier = −0.0003`.
  - In `SurvivalPFN`: `I vs G` gives `+0.0107` AUROC / `−0.0033` Brier, but `ArmI_SurvivalPFN` (`0.6992`, `Brier 0.2022`) still trails `BayesianGammaFrailty ArmF` (`0.7140`, `Brier 0.1915`).

---

## 3. Sequential Patient Adaptation Learning Curves (`adaptation_learning_curves.csv`)

Evaluated on **identical target episodes within each prior-episode stratum** (`LOCO`):
- `0` prior episodes (`127` ep, `116` pts, cold start): `ArmD_Pop Brier = 0.2170`, `ArmF_BayesFrailty = 0.2049` (`AUROC 0.407 vs 0.406`).
- `>= 1` prior episodes (`491` ep, `127` pts): `ArmD_Pop = 0.6246 (Brier 0.2144)` → **`ArmF_BayesFrailty = 0.7500 (Brier 0.1855)`**.
- `>= 3` prior episodes (`403` ep, `83` pts): `ArmD_Pop = 0.5943 (Brier 0.1999)` → **`ArmF_BayesFrailty = 0.7320 (Brier 0.1706)`**.
- `>= 5` prior episodes (`339` ep, `59` pts): `ArmD_Pop = 0.5646 (Brier 0.1874)` → **`ArmF_BayesFrailty = 0.7129 (Brier 0.1547)`**.

---

## 4. Scientific Conclusion & Recommendation for Heart Rhythm 2027

1. **Direct Answer:** Explicitly modeling patient-specific termination propensity via **Bayesian Gamma-frailty adaptation** (`BayesianGammaFrailty`) yields a substantial, well-calibrated out-of-cohort improvement over population-trained survival models (`LOCO Macro AUROC 0.7140`, `IPCW Brier 0.1915`, `cal_slope 1.027`). **Once patient-specific termination propensity is modeled, neither absolute nor patient-relative AF density adds incremental predictive value.**
2. **Interpretation:** This reinforces and unifies V2.1's central finding: AF density's apparent population-level association with termination largely reflects **between-patient heterogeneity in baseline termination propensity**, which is more cleanly and accurately captured by causal Bayesian frailty updating than by Charitos density.
3. **HRS 2027 Abstract Recommendation:** **Retain the frozen V2.1 abstract as the primary HRS 2027 submission** (which is concise, focused, and fully validated within 2,231 characters), and use `PERSIST-AF` as the next-step methodological extension / companion paper or discussion point with Chris.
