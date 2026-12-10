# DENSITY-AF: Transition Dynamics and Clinical Rhythm Phenotyping — Final Report (SAP V2.0)

**Directory:** `experiments/density_af_transition_dynamics/`  
**Git Commit:** `8888994094b53e796d79f8867921260b88935972`  
**Study Classification:** Post hoc, hypothesis-generating analysis. All prior frozen experiments, HRS 2027 abstracts, and central figures remain untouched.

---

## 1. Executive Synthesis & Decision Rules

| Decision Rule | Empirical Evidence | Classification |
| --- | --- | --- |
| **Decision B (Mathematical opportunity / H2)** | `beta_D_B` reduces post-offset calendar opportunity `R` by `-14.85 min (p = 0.0039)`, `corr(R, Y_R) = 0.531`. Under fixed post-offset horizons (`P6M`), the `-17.52 min` negative recurrence association **disappears** (`A_post_60`: `+1.86 min, p = 0.0085`; `A_post_360`: `-8.59 min, p = 0.203`). | **Supported** (original 6-h cancellation was driven by outcome construction & competing opportunity, not biological compensation) |
| **Decision A (Persistence vs reinitiation / H1)** | In matched gap-time Cox survival (`449` T / `425` R), between-patient density associates with slower termination (`beta_D_B_T = -0.168, HR 0.845, p = 0.00021`) but not slower reinitiation (`beta_D_B_R = +0.044, HR 1.045`; `2,000`-rep bootstrap `diff = -0.212 [-0.342, -0.080]`). | **Partially supported for termination only** (not a dual-transition persistence phenotype) |
| **Decision C (Redundant short-term measure / H3)** | In independent 12-h fixed-grid blocks (`P7`, `n=130` def / `326` all), density adds `R² = +0.0001` (`p = 0.884`) / `+0.0015` (`p = 0.458`) beyond `G2_Plus_ConvHist`. In direct 6-h prediction (`P2`, `P4`), `P3` adds `+1.09 min` (`P2`) and `+0.00 min` (`P4`) LOCO MAE. | **Supported** |
| **Decision E (HRS 2027 Abstract)** | New findings reinforce measurement caution rather than overturning the frozen V1.1 story. | **Retain frozen HRS 2027 abstract**; report transition dynamics in manuscript |

---

## 2. Verified Empirical Results vs. Mathematical Identities

1. **Mathematical Identity (Exp 1, `exposure_identity_audit.parquet` & `joint_exposure_coefficients.csv`):**  
   Across all `305` `P3` windows (`84` patients), $Y_T \equiv Y_I + Y_R$ (`max |Y_T - (Y_I + Y_R)| = 5.68 \times 10^{-14}`). Using identical design matrices, $\hat\beta_T = \hat\beta_I + \hat\beta_R$ holds as an **algebraic identity** (`-2.666 = +14.850 - 17.516` between-patient; `+0.267 = -3.764 + 4.032` within-patient), not independent biological confirmation.
2. **Joint Bootstrap & Opportunity Confounding (Exp 1–2):**  
   In `2,000` paired patient-bootstrap replicates, `beta_I_minus_R_between = +32.37 min` (`95% CI [+15.13, +51.11]`), while `beta_D_B` on remaining calendar window $R$ is `-14.85 min (p = 0.0039)`. Giving every observed termination an identical fixed post-offset horizon (`A_post_60`, `n=391, 95 pts`; `A_post_360`, `n=268, 68 pts`) eliminates the negative recurrence association.
3. **Matched Alternating Gap-Time Survival (Exp 3–4, `transition_specific_cox_models.csv`, `joint_transition_contrasts.csv`, `multiplicity_adjusted_results.csv`):**  
   - Termination (`T`, `449` ep, `106` pts, `425` events): `HR_B = 0.845 (p = 0.00021, Holm p = 0.00021)`, `HR_W = 1.075 (p = 0.0146)`.
   - Reinitiation (`R`, `425` ep, `99` pts, `373` events): `HR_B = 1.045`, `HR_W = 1.059` (`PHReg` robust SE `NaN` on `R`; `2,000`-rep patient bootstrap `boot_n_finite = 2000/2000` gives `diff_B_T_minus_R = -0.2121 [-0.3419, -0.0798]`, `diff_W_T_minus_R = +0.0157 [-0.0662, +0.0966]`, `act_B = -0.0623 [-0.1704, +0.0282]`).
4. **Independent Fixed-Grid 12-h Population (`P7`, Exp 5, `fixed_grid_architecture_results.csv`):**  
   One earliest complete 12-h block per patient (`326` patients, `130` defined density): `G1_Plus_Burden` explains `R² = 0.340` (`def`) / `0.529` (`all`), `G2_Plus_ConvHist` `R² = 0.370` / `0.541`, and `G3_Plus_CharitosDens` `R² = 0.370 (p = 0.884)` / `0.542 (p = 0.458)`.
5. **Early-Termination Discordance (`P2`, Exp 6, `early_termination_patient_weighted_results.csv`):**  
   Among `228` early-terminating (`<=1 h`) episodes (`67` patients), `P(future AF >= 180 min)` is **`61.0%`** (`95% CI 40.1%–74.1%`) under episode weighting, but **`32.3%`** (`95% CI 21.6%–42.6%`) under equal-patient weighting, **`34.3%`** (`22.4%–46.3%`) with 1 earliest episode per patient, and **`30.3%`** (`19.0%–42.9%`) on non-overlapping `P4` windows (`66` ep, `57` pts).
6. **Total Exposure Precision & Equivalence (Exp 7, `total_exposure_precision_and_equivalence.csv`):**  
   On `P3` (`burden_adj`), the `90% CI` for within-patient `Y_T` (`[-3.11, +3.64] min`) falls inside `±6, ±15, ±30 min`; the `90% CI` for between-patient `Y_T` (`[-12.72, +7.39] min`) falls inside `±15` and `±30 min` (inconclusive at `±6 min`).
7. **SHDB Clinical Context (Exp 8, `shdb_clinical_context_results.csv`):**  
   Across `93` unique annotated SHDB patients (`92` with Echo LAD/LVEF), `Echo_LAD` correlates modestly with `init_rate_per_h` (`r = 0.213, p = 0.044, n = 90`) and `af_burden_pct` (`+1.35 pp/mm, p = 0.029, n = 63` adjusted for age + sex), but `Echo_LAD vs term_rate` (`r = -0.197, p = 0.122`) and `LVEF vs burden` (`r = 0.076, p = 0.470`) are inconclusive.
8. **Unavailable Outcomes & Unsupported Mechanisms:**  
   Short-term 6-h Holter occupancy and transition rates do **not** validate clinical AF progression, durable sinus restoration, ablation efficacy, stroke, or healthcare utilization.
