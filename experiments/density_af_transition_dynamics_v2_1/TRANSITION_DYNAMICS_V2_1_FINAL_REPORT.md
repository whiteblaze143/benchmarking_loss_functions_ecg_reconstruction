# DENSITY-AF — Transition Dynamics SAP V2.1: Final Inferential Reconciliation Report

**Directory:** `experiments/density_af_transition_dynamics_v2_1/`  
**Git Commit:** `8888994094b53e796d79f8867921260b88935972`  
**Preservation:** All prior experiment directories, frozen HRS 2027 abstracts, and central figures remain untouched.

---

## 1. P0 — Common-Reference Transition Analysis & Complete 4-Test Holm Family

Using `lifelines.CoxPHFitter` with cohort/transition strata and patient-clustered robust SEs, plus `2,000` cohort-stratified patient-bootstrap replicates (`transition_bootstrap_diagnostics.csv`: `2,000/2,000` finite replicates in Model A/B/C, `0` failures), all four primary hypotheses in the prespecified family now have complete, multiplicity-controlled inference (`complete_primary_inference_family.csv`):

| Primary Hypothesis (Model A Common Ref, `449` T / `425` R) | Beta (HR / Ratio) | Raw Robust Wald p | 4-Test Holm p | 2,000-Boot 95% CI | Status |
| --- | --- | --- | --- | --- | --- |
| `1_Between_Density_Termination_T` | `-0.1684` (`0.8450`) | `0.000210` | **`0.000631`** | `[-0.2793, -0.0796]` | **Supported** |
| `2_Between_Density_Reinitiation_R` | `+0.0506` (`1.0519`) | `0.350732` | `0.701463` | `[-0.0875, +0.1683]` | Non-significant |
| `3_Joint_Contrast_H1B_T_minus_R` | `-0.2190` (`0.8033`) | `0.000002` | **`0.000006`** | `[-0.3423, -0.0925]` | **Supported (burden-adj)** |
| `4_Joint_Contrast_H1W_T_minus_R` | `+0.0308` (`1.0313`) | `0.498391` | `0.701463` | `[-0.0595, +0.1183]` | Non-significant |

- **Across Models A, B, and C (`transition_common_reference_results.csv`):**
  - `Model B` (matched `425` observed terminations): `H1B` remains significant under burden adjustment (`diff = -0.1730, p = 0.00018`) and conventional-history adjustment (`diff = -0.1221, p = 0.0370`), though `HR_B_T` attenuates (`0.9351, p = 0.212`).
  - `Model C` (strictly past-only reference, `>=1` prior defined-density episode: `388` T / `370` R, `77` pts): `H1B` holds under burden adjustment (`diff = -0.1089, p = 0.0336`; `HR_B_T = 0.9020, p = 0.0171`), but **attenuates to null under conventional-history adjustment** (`diff = -0.0384, p = 0.548`; `HR_B_T = 0.9877, p = 0.815`).
  - **Overall Classification for Transition-Specific Extension:** **Suggestive** (robust under burden adjustment across common-reference Models A, B, and C, but attenuated when conditioned on strictly past-only reference and conventional episode history).

---

## 2. P1 — Identical-Support Recurrence Opportunity (`N = 268`, `68` Patients)

Holding target episodes, patient reference means, and covariates strictly identical across all outcomes (`identical_support_opportunity_results.csv`):
- Within the 6-h landmark window: `Y_R_pct` shows `-3.97%` per `+0.10` density (`p = 0.0096`), accompanied by `-10.84 min` in remaining post-offset calendar opportunity `R_min` (`p = 0.0223`).
- Over identical fixed post-offset horizons: **`A_post_60_pct` reverses to `+2.53%` (`p = 0.055`, or `+3.30%, p = 0.0087` adjusted for `log_just_term_dur`)**, and **`A_post_360_pct` attenuates to `-2.39%` (`p = 0.203`)**.
- **Classification:** Opportunity mechanism **supported** on identical targets (negative 6-h recurrence association was an artifact of shrinking post-offset calendar opportunity, not biological protection).

---

## 3. P1 — Row-Preserving Fixed-Grid (`P7`), Harmonized Rates, & Patient-Weighted Discordance

- **Fixed-Grid (`fixed_grid_v2_1_provenance.csv`, `fixed_grid_v2_1_results.csv`, `fixed_grid_v2_1_loco_prediction.csv`):** Row-preserving selection (`326` patients, `128` defined density) corrected **`2` mixed-row patients** from V2.0. In LOCO Ridge prediction (`326` independent patients), `1_Burden_CarryForward` achieves `53.09 min` MAE; adding Charitos (`+0.86 min [+0.39, +1.33]`) or Butkuvienė (`+0.62 min [+0.19, +1.03]`) does not improve over `3_Conv_History` (`85.33 min`).
- **Harmonized Transition Rates (`harmonized_transition_rates_v2_1.csv`):** Using identical numerator/denominator semantics (`max_state_conservation_err_s = 0.0` across `raw`, `canonical_runs_g0`, `bridge_30s`, `bridge_60s`), between-patient initiation `IRR_B` is consistently `< 1` (`0.710` canonical, `0.699` `30s`, `0.711` `60s`), reflecting longer non-AF episodes/fewer total initiations per non-AF hour in high-density patients (distinct from first-event gap-time Cox `HR_B_R = 1.052`).
- **Patient-Weighted Endpoint Discordance (`endpoint_discordance_v2_1.csv`):** Among `<=1 h` early-terminating episodes (`228` ep, `67` pts), `P(>=50% AF in next 6h)` is `61.0%` episode-weighted, **`32.3%` equal-patient-weighted**, `34.3%` (1 earliest/pt), and `30.3%` (non-overlapping `P4`, `66` ep), with `40.8%` achieving `>=60 min` durable non-AF and `20.7%` achieving `>=60 min` confirmed sinus (`SHDB + LTAFDB`).

---

## 4. P2 — SHDB Clinical Context & Final Decision

- **SHDB (`shdb_clinical_context_v2_1.csv`):** Row-preserving `Age + Sex + Echo_LAD` on `af_burden_pct` yields `+1.318 pp/mm (p = 0.0072, n = 92)` (`+0.873 pp/mm, p = 0.0236` excluding top-3 Cook's D), attenuating in `3_Defined_Density_Subset` (`n = 31, +0.484, p = 0.634`).
- **Final Decision:** **Retain the frozen HRS 2027 abstract and central figure unchanged.** Archive `V2.1` as the definitive manuscript transition-dynamics and opportunity reconciliation.
