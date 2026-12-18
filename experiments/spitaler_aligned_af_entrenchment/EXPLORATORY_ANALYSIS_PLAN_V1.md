# Spitaler-Aligned Estimand, Covariate, Duration-Dependence, and Exposure–Recovery Analysis Plan (V1)

> **Important Provenance Notice — Post-Hoc Exploratory Analysis Plan (Not Historically Preregistered)**
> This plan was authored *after* completing and locking the 3-cohort benchmark (`experiments/af_termination_survival_benchmark/`), the 4-cohort extension (`experiments/af_termination_four_cohort_extension/`), and Audit V2 (`experiments/af_termination_four_cohort_audit_v2/`, base commit `990fbe4c` on branch `audit/four-cohort-audit-v2`). All models and hypotheses below are **exploratory extensions** on branch `feat/spitaler-aligned-entrenchment` inside `experiments/spitaler_aligned_af_entrenchment/` and do not alter or replace prior locked results.

## 1. Scientific Motivation & Distinction from Spitaler et al. (2026)
- **Reference:** Spitaler et al., *Atrial fibrillation begets atrial fibrillation revisited: Early entrenchment of AF episodes*, *Heart Rhythm*, 2026 (`DOI: 10.1016/j.hrthm.2026.10.019`).
- Spitaler et al. examined **within-episode negative duration dependence** (`Weibull shape k = 0.767, p < 0.001`) over reconstructed pacemaker daily AF burdens across a 24-hour prediction horizon.
- Our ambulatory ECG cohorts (`IRIDIA-AF`, `LTAFDB`, `SHDB-AF`, and empirically mapped `Zenodo v6`) possess continuous rhythm annotations with onset/offset boundaries over shorter continuous Holter/wearable recordings. This allows direct separation of five distinct mechanisms that previous multi-variable adjustments conflated:
  1. **Cumulative AF exposure (`w6h_burden`)**
  2. **Temporal consolidation (`w6h_density`)**
  3. **Immediately preceding sustained exposure (`prior_dur_complete`) & non-AF recovery interval (`recency_confirmed_full`)**
  4. **Stable between-patient heterogeneity (`patient stratification`, `shared frailty`, `Mundlak decomposition`, `prior resolved outcomes`)**
  5. **Within-episode elapsed-duration dependence (`Spitaler-style left-truncated survival` + `predictable risk-set dynamic prediction`)**

## 2. Prespecified Exploratory Analyses & Endpoints
- **Endpoint definition:** Annotated **AF-to-non-AF transition** (`terminated`, within horizon `60 min` or elapsed-duration timescale). Unknown gaps are never bridged or treated as sinus rhythm; we do **not** claim spontaneous conversion to confirmed sinus rhythm without medication/rhythm verification.
- **Zenodo provenance:** `AF_annotation` polarity is confirmed (`0 = nonAF, 1 = AF`) by the all-record RR/ECG-strip audit. Separate expert review of the expanded strip sample remains pending; all Zenodo analyses remain retrospective/exploratory. All primary models are run both **with Zenodo (4-cohort, `n = 734`)** and **without Zenodo (3-cohort, `n = 618`)**.
- **Modules:**
  1. **Covariate, Boundary & Collinearity Audit (`01`):** Audit known vs boundary-censored prior AF durations, untruncated confirmed recovery intervals (without 6h substitution), density saturation (`n_runs == 1`, `density == 1.0`), VIFs, and strictly SHDB-only clinical metadata (`f8_age`, `f8_sex`, `f8_lad_mm`, `f8_lvef_pct`).
  2. **Duration-Dependence Replication (`02`):** Left-truncated (`entry = 360s`, plus `entry = 0s` sensitivity) Exponential, Weibull, Weibull Shared-Patient-Frailty, Flexible Spline (3-df), and Log-Normal models with patient-cluster bootstrap CIs and conditional termination curves (`6m–240m`; flagging unsupported `>= 24h` landmarks).
  3. **Physiological Adjustment Hierarchy A–I & Exposure–Recovery Interaction (`03`):** Matched-population cohort-stratified and patient-stratified Cox hierarchy (`A..I`), `log1p(PrevDur) × log1p(Recency)` interaction + probability surface (masked where `< 5` patients) + short-interruption (`R >= 30s`, `R >= 60s`) & complete-boundary sensitivities, extended 4-variable Mundlak decomposition (with/without LTAFDB & Zenodo), and SHDB clinical-adjustment sensitivity.
  4. **Recency-Weighted AF Exposure $M_\tau(t_0)$ & Dynamic Risk-Set Models (`04`):** Exact exponential integral across $\tau \in \{15\text{m}, 30\text{m}, 1\text{h}, 2\text{h}, 4\text{h}, 6\text{h}, 12\text{h}\}$ with synthetic early-vs-recent benchmark, nested LOCO $\tau$ selection under corrected untruncated IPCW, landmark dynamic prediction (`6m–120m`), and corrected predictable risk-set time-varying Cox.

## 3. Interpretive Guardrails
- Attenuation of AF density HR after adjusting for overlapping summary metrics (`w6h_runs`, `w6h_longest_share`) measures **statistical redundancy**, not disproof of AF-induced physiological persistence.
- `M_tau(t0)` is an exploratory statistical exposure summary, **not** a direct measurement of atrial electrical remodelling.
- Audit V2's corrected HRS predictive benchmark (`M17` / `M23`) and cohort-stratified/patient-stratified Cox summaries remain preserved and intact.
