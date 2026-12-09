# DENSITY-AF V2.1 — Final Corrective Audit & Heart Rhythm 2027 Submission Freeze

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_hrs2027_v2_1/` (frozen with `SHA256SUMS`; `experiments/density_af_hrs2027/` and `experiments/density_af_hrs2027_v2/` preserved untouched)

---

## 1. Within–Between AF Density Reconciliation (`within_between_reconciliation.csv`)

All models use `statsmodels.PHReg` (or `lifelines.CoxPHFitter` with `penalizer=1e-3` for past-only) with cohort-specific baseline hazards and patient-clustered robust standard errors (`n = 452` episodes, `106` patients in primary defined-density 6-min landmark).

- **Full Cohort (`452` ep, `106` pts):** `HR_within = 1.0759` (Wald `1.0151–1.1403`, `p = 0.0136`; 2,000-boot CI `1.0185–1.1494`) vs `HR_between = 0.8436` (Wald `0.7719–0.9219`, `p = 0.000174`; 2,000-boot CI `0.7536–0.9229`; difference `p = 0.000009`).
- **Excluding LTAFDB (`198` ep, `70` pts):** `HR_within = 0.9986 (0.9485–1.0513, p = 0.958)`, `HR_between = 0.8921 (0.7829–1.0165, p = 0.086)`.
- **Excluding LTAFDB, `SD(D) > 0.01` (`129` ep, `23` pts):** `HR_within = 1.0052 (0.9389–1.0761, p = 0.882)`, `HR_between = 0.8340 (0.7666–0.9072, p = 0.000024)`.
- **Strictly Past-Only Reference (`346` ep, `59` pts, episodes `>= 2`):** `HR_within = 1.0705 (0.9880–1.1599, p = 0.096)` vs `HR_between = 0.8541 (0.7746–0.9418, p = 0.00156)` — directionally consistent with the full retrospective decomposition.
- **Decomposing Conventional History (`452` ep, `106` pts):** `HR_within = 1.1466 (1.0530–1.2486, p = 0.0016)`, `HR_between = 0.9057 (0.8047–1.0193, p = 0.100)`, difference `p = 0.0012`.
- **Bridging Sensitivity:** `bridge_30s` (`281` ep, `94` pts): `HR_within = 1.0613 (p = 0.099)`, `HR_between = 0.8627 (p = 0.0054)`; `bridge_60s` (`261` ep, `89` pts): `HR_within = 1.0112 (p = 0.752)`, `HR_between = 0.8629 (p = 0.0062)`.
- **Illustrative Alternating Renewal Null Simulation (`renewal_simulation_config.json`, `1,454` ep, `105` pts, ZERO causal density effect):** Produces `HR_between = 0.6977 (0.6573–0.7407)` and `HR_within = 1.0270 (0.9977–1.0571)`. This is an illustrative null scenario (not a formal hypothesis test against LTAFDB), demonstrating that patient-level rate heterogeneity alone can induce differing within- and between-patient associations without a direct physiological density effect.

---

## 2. Corrected Hawkes Adaptation Diagnostics (`hawkes_r_corrected.csv`, `hawkes_p_fold_audit.csv`, `hawkes_p_corrected_validation.csv`)

- **327 vs 349 Reconciliation:** `349` canonical recordings = `327` with `>= 1` AF run in `runs_g0.parquet` + `22` zero-AF recordings.
- **Adapted Alternating Hawkes (`d1 = d2 = 0.0`):** Eliminated all `19` sentinel (`-2e12`) failures caused by episodes/gaps `<= 3 s`.
  - Eligible recordings: `65 / 65` (`100%`)
  - Optimizer `success=True` with finite non-sentinel likelihood: `65 / 65` (`100%`)
  - Unconstrained gradient check (`grad_ok=True`): `57 / 65` (`87.7%`; remaining `8` sit at box bounds where projected gradient is zero)
  - Decay parameter `beta1` at boundary: `26 / 65` (`40.0%`)
  - Passed both time-rescaling KS tests: `34 / 65` (`52.3%`: IRIDIA `7/7`, SHDB `12/21`, LTAFDB `15/37`)
- **`Hawkes-P` Per-Fold Independence & Overall Prediction Error:** All `5` CV folds and `3` LOCO folds converged with distinct `train_loglik`, distinct 8-parameter vectors, and distinct `prediction_file_hash` values. Direct `Hawkes-P` had LOCO Macro `AUROC = 0.648` and `IPCW Brier = 0.249` (reflecting overall probabilistic error across discrimination and calibration, higher than `WeibullAFT_Burden` `0.228`).
- **Incremental Value Beyond `Burden`, `ConvHistory`, and `Hawkes-P` (LOCO Macro AUROC):**
  - `DiscreteLogit`: Burden `0.565` → `+Density` `0.620`; ConvHistory `0.678` → `+Density` `0.661`; Burden+Hawkes `0.627` → `+Density` `0.635`.
  - `LightGBM`: Burden `0.576` → `+Density` `0.570`; ConvHistory `0.701` → `+Density` `0.680`; Burden+Hawkes `0.636` → `+Density` `0.635`.
  - `SurvivalPFN`: Burden `0.621` → `+Density` `0.583`; ConvHistory `0.699` → `+Density` `0.694`; Burden+Hawkes `0.626` → `+Density` `0.636`.

---

## 3. Final Heart Rhythm 2027 Submission Abstract (`2,231 / 2,500` Characters Including Spaces, Excluding Title)

**Title:** Does Atrial Fibrillation Density Reflect Episode Persistence? A Within- and Between-Patient Analysis of Continuous Ambulatory ECG

**Background:** Atrial fibrillation (AF) density quantifies the temporal concentration of AF beyond cumulative burden. Whether density reflects a patient-level propensity for sustained AF or dynamic changes in episode termination remains unclear.  
**Objective:** To characterize within- and between-patient associations of AF density with subsequent termination and assess its incremental predictive value.  
**Methods:** We analyzed 349 ambulatory ECG recordings from three annotated Holter cohorts. Known-onset AF episodes with six-hour preceding rhythm observation were landmarked at six minutes (618 episodes; 201 patients). Cohort-stratified contextual Cox models separated within- and between-patient density and burden associations. Sensitivity analyses examined episode definitions and cohort heterogeneity. Alternating renewal simulations assessed whether associations could arise without a direct density effect. Discrete-time survival models, LightGBM and SurvivalPFN evaluated one-hour termination prediction using leave-one-cohort-out validation.  
**Results:** Among 452 episodes with defined density (106 patients), higher density was associated with slower termination after adjusting for burden (HR 0.946 per 0.10 increase; 95% CI 0.899-0.996). Contextual decomposition revealed opposing associations: between-patient HR 0.844 (95% CI 0.772-0.922) and within-patient HR 1.076 (95% CI 1.015-1.140; difference p<0.001). The within-patient association attenuated after excluding LTAFDB (HR 0.999, 95% CI 0.949-1.051). Renewal simulation without a direct density effect reproduced differing associations (between-patient HR 0.698; within-patient HR 1.027). Adding density to conventional episode history did not improve macro-averaged discrimination across discrete-time survival models (AUROC 0.678 vs 0.661), LightGBM (0.701 vs 0.680) or SurvivalPFN (0.699 vs 0.694).  
**Conclusion:** AF density has distinct within- and between-patient associations with episode termination, partly reproducible through heterogeneous rhythm dynamics without a direct density effect. Its incremental predictive value beyond conventional episode history was limited. These findings caution against interpreting AF density as a uniform marker of AF persistence.

---

## 4. Frozen Submission Artifacts
- **Submission Figure:** `fig_hrs2027_submission.png` / `.pdf`
- **Renewal Config:** `renewal_simulation_config.json`
- **Checksums:** `SHA256SUMS` (`22` files)
