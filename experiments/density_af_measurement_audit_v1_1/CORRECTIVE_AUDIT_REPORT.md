# DENSITY-AF Measurement Audit V1.1 — Mandatory Corrective Verification Report

**Audit Directory:** `experiments/density_af_measurement_audit_v1_1/`  
**Audited Baseline:** Commit `273a1e131b2956b7c67c878b3443bcfae283d306` (`experiments/density_af_measurement_audit/`)  
**Preservation:** All frozen upstream directories (`entrench_af`, `density_af_hrs2027*`, `density_af_personalized*`, and `density_af_measurement_audit/`) remain untouched.

---

## Executive Summary

This corrective V1.1 audit resolves every P0, P1, and P2 defect identified in the independent code review of commit `273a1e1`:

1. **P0 — Sustained-Termination Leakage Corrected (Previous `0.776 / 0.809 / 0.818` Withdrawn):**  
   In V1.0, `332/700` (`30 s`), `358/700` (`60 s`), and `398/700` (`300 s`) targets suffered from future-event/exposure leakage and duplicate shared-termination events (`sustained_outcome_leakage_ledger.csv`). Rebuilding **strictly non-overlapping sustained spells** (verified on a synthetic regression test) reduces the LOCO Bayesian adaptation gain to `+0.0150` (`0.6600 -> 0.6750`, 95% CI `[-0.0568, +0.0680]`) at `30 s`, `+0.0110` (`0.7408 -> 0.7519`, `[-0.0526, +0.0490]`) at `60 s`, and `+0.0094` (`0.6434 -> 0.6528`, `[-0.0447, +0.0591]`) at `300 s` (`sustained_outcome_corrected_predictions.csv`). **The primary PERSIST-AF V1.1 result (`0.714 vs 0.669`) has no sustained-outcome leakage and is retained.**

2. **P0 — Exact Published Butkuvienė et al. (2024) AF Aggregation Implemented (Previous `1.290 / 0.627 / 0.562` Withdrawn):**  
   The V1.0 function was renamed explicitly to `normalized_nonaf_gap_gini`. The published beat-based (Eqs. 1–4) and continuous-time ($\mathcal{A}_{\text{time}} = \frac{2}{TA}\int_0^T |M(\ell) - \frac{A}{T}\ell|\,d\ell$) formulations pass `11/11` analytical tests (`A_time = 1 - b` for single contiguous episodes, error `<= 1.4e-17`; `aggregation_equation_verification.csv`). On the `452` defined-density histories, `butkuviene_time_aggregation` has Spearman $r = 0.6690$ with Charitos density, `HR_within_1sd = 2.694 (p = 0.0087)`, `HR_between_1sd = 0.550 (p = 0.127)`, and censoring-aware LOCO AUROC `0.4400` (`delta = -0.0024` vs `burden_only = 0.4424`), whereas `median_af_dur_sec` reaches `0.6408` (`+0.1984`; `corrected_alternative_temporal_metrics.csv`).

3. **P1 — Genuine Identical-Target Timescale Dependence Confirmed:**  
   Restricting to the **exact same `261` target episodes across `61` identical patients** where density is defined in all 5 lookback windows (`30 m, 1 h, 3 h, 6 h, 12 h`), `HR_within` increases monotonically from `0.964 (p = 0.299)` at `1 h` to `1.114 (p = 0.0004)` at `6 h` and `1.165 (p = 0.0016)` at `12 h`, with paired patient-bootstrap contrasts excluding zero (`logHR_W(6h) - logHR_W(1h) = +0.1514`, 95% CI `[+0.0419, +0.2429]`; `12h - 1h = +0.1950`, `[+0.0574, +0.3289]`; `identical_target_lookback_sensitivity.csv`).

4. **P1 — Genuine Missingness Eligibility & Canonical Episode Reconciliation:**  
   Rebuilding from all `800` canonical `runs_g0` `>6 min` episodes (`canonical_episode_reconciliation.csv` explains `8,540 -> 8,452 -> 4,425 -> 4,337 -> 800 -> 618` vs `700`), relaxing coverage from `100%` to `95%` and `90%` adds `+5` (`n=457`) and `+12` (`n=464`) episodes with `HR_within = 1.064–1.072 (p <= 0.016)` and `HR_between = 0.851–0.858 (p <= 0.0002)` (`missingness_eligibility_reconciliation.csv`).

5. **P1/P2 — Corrected Specification Curve, Identical-Target Common Support, & Optimizer/IPCW Fixes:**  
   - Across `19` specifications (`measurement_specification_corrected.csv`), all optimizers converged (`19/19`), `ov_hr_b < 1.0` in `19/19` (`0.796–0.887`, `17/17` finite-SE specs `p < 0.05`), `delta_adapt_auroc > 0` in `19/19` (`+0.009` to `+0.085`), and `delta_rel_dens_brier` ranges from `-0.0043` to `+0.0064`.
   - Separating `AF + AFL` (`rhythm_native == 'AFL'`, `n=697`: `ov_hr_w=1.054, p=0.045`; `ov_hr_b=0.814, p<0.001`) from `AF + all_organized_atrial` (`n=694`: `ov_hr_w=1.042, p=0.118`; `ov_hr_b=0.820, p<0.001`) and restricting `confirmed_sinus` to `LTAFDB + SHDB` (`n=474`: `ov_hr_w=1.054`, `ov_hr_b=0.796`, `Bayes=0.774`) resolves cohort-label confounding.
   - On **identical target episodes** (`N=146`, `68` patients across `primary`, `bridge_30s`, `bridge_60s`; `identical_target_common_support_v1_1.csv`), `ov_hr_b` remains `< 1` and significant (`0.875–0.894`, `p <= 0.032`), `ov_hr_w` is null (`0.964–0.973`, `p >= 0.43`), `delta_adapt_auroc` is positive (`+0.025` to `+0.070`), and `delta_rel_dens_auroc` is negative (`-0.020` to `-0.062`).

---

## Required Deliverables Checklist

- `CORRECTIVE_AUDIT_REPORT.md` (this report)
- `sustained_outcome_leakage_ledger.csv`
- `sustained_outcome_corrected_predictions.csv`
- `aggregation_equation_verification.csv`
- `corrected_alternative_temporal_metrics.csv`
- `charitos_wrapper_unit_tests.csv`
- `canonical_episode_reconciliation.csv`
- `missingness_eligibility_reconciliation.csv`
- `identical_target_lookback_sensitivity.csv`
- `measurement_specification_corrected.csv`
- `identical_target_common_support_v1_1.csv`
- `measurement_claims_reconciliation.csv`
- `SHA256SUMS`
