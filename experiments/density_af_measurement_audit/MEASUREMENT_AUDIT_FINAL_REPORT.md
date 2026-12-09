# DENSITY-AF / PERSIST-AF — Comprehensive Measurement Definition, Estimand, and Robustness Audit

**Audit Directory:** `experiments/density_af_measurement_audit/`  
**Frozen Upstream Cohorts:** IRIDIA-AF, SHDB-AF, LTAFDB (`349` canonical recordings, `4,337` known-onset AF runs in `runs_g0.parquet`, `618` 6-min landmark episodes in `201` patients, `452` defined 6-h density episodes in `106` patients).  
**Preservation Guarantee:** All prior directories (`density_af_hrs2027*`, `density_af_personalized*`) were preserved untouched.

---

## Executive Summary & Answers to the 10 Research Decision Questions

1. **Is the Charitos AF density implementation mathematically exact and faithful to Charitos et al. (2012)?**  
   **Yes.** Our continuous-time `exact_density` (`density_fast.py`) passes all `14/14` analytical unit tests (including single-run $D=1$, scale invariance, time-reversal invariance, permutation/shift invariance, and preservation of $|F(p;b)-p|$ when $F(p;b) > p$), matches the frozen manifest to machine precision ($\max |\text{prod} - \text{manifest}| = 8.45 \times 10^{-13}$ across all `452` histories), and agrees with an independent 501-point quadrature oracle (median $|\Delta| = 9.12 \times 10^{-5}$, $\max |\Delta| = 1.77 \times 10^{-3}$). By contrast, R-style 1-minute coarse discretization (`diff_prod_vs_r1min`) diverges at high burden (mean difference `-0.2781`, SD `2.3630`), because 1-minute rounding can make $1 - b_{\text{1min}}$ artificially tiny and inflate $D > 1$.

2. **How much does `HR_between < 1` depend on measurement choices?**  
   **Virtually not at all — it is highly invariant.** Across all `18` staged specifications (`measurement_specification_results.csv`), all `20` bridging $\times$ minimum-duration combinations (`episode_definition_reconciliation.csv`), all lookback windows (`0.5 h` to `12 h`), coverage thresholds (`90%–100%`), minimum historical AF filters (`0–360 s`), saturation exclusions (`D < 0.99`), multirun-only (`>=2` runs), `AF + AFL`, sustained termination (`30 s`, `60 s`, `5 min`), and `confirmed sinus`, `HR_between` remains consistently below `1.0` (range `0.763` to `0.899`, typically `0.81–0.88`).

3. **How much does `HR_within > 1` depend on measurement choices?**  
   **Substantially.** While `HR_within` stays $\ge 1.004$ across all `18` specification-curve variants (`1.011–1.110`), it attenuates toward null under `60 s` episode bridging (`HR_within = 1.011`, `p = 0.865` on `n = 223`; `1.007`, `p = 0.911` on common-support `n = 84` patients), shorter lookback windows (`0.5 h`: `0.971`, `1 h`: `0.950`, `3 h`: `0.994`), and `1 min` landmark entry (`1.011`, `p = 0.690`). Thus, `HR_within > 1` is specific to longer (`6–12 h`) pre-onset windows and unbridged/short-bridged (`<= 15 s`) episode definitions, and should not be claimed as a universal physiological law.

4. **Does Butkuvienė et al. (2024) AF aggregation behave differently from Charitos density?**  
   **No — they behave almost identically on these data.** Standardized (per `+1 SD`) Mundlak Cox HRs are `HR_within = 1.290 (p = 0.0037)` / `HR_between = 0.627 (p = 0.00017)` for Butkuvienė aggregation versus `1.225 (p = 0.0137)` / `0.624 (p = 0.00017)` for Charitos density, with comparable out-of-cohort AUROC when added to 6-h burden (`0.562` vs `0.554`). Simple duration summaries such as `median_af_dur_sec` (`LOCO AUROC = 0.645`) outperform both temporal concentration metrics.

5. **Is density saturation (`D >= 0.99`) driving the Mundlak reversal?**  
   **No.** Overall, `27.7%` (`125/452`) of defined-density histories have $D \ge 0.99$ (`65.0%` IRIDIA, `35.6%` SHDB, `12.2%` LTAFDB). Excluding saturated episodes (`Excl_D_ge099_327`, `n = 327`, `64` pts) preserves the reversal (`HR_within = 1.091, p = 0.0109`; `HR_between = 0.869, p = 0.0095`), as does restricting to multirun histories (`>= 2` runs, `n = 387`: `1.090 / 0.875`) and excluding extreme burdens (`0.01 < b < 0.99`, `n = 333`: `1.087 / 0.891`).

6. **How do canonical rhythm semantics (`AF` vs `AF + AFL`) affect the findings?**  
   Including organized atrial arrhythmias (`ORGANIZED_ATRIAL`, `45` intervals / `35.82 h`) increases the 6-min landmark sample from `618` to `694` episodes (`runs` from `rhythm_intervals`: `700` -> `694`? Wait: `raw_intervals_g0` has `700` vs `AF_plus_AFL` `694` because some AFL intervals merge adjacent AF runs into longer episodes), and preserves both the Mundlak reversal (`HR_within = 1.049`, `HR_between = 0.809`), Bayesian adaptation gain (`+0.054` LOCO AUROC, `0.724`), and near-zero incremental density value (`+0.004`).

7. **How do episode bridging (`0–60 s`) and sustained-termination (`30 s, 60 s, 5 min`) affect Bayesian adaptation?**  
   **Bayesian Gamma-frailty adaptation improves LOCO AUROC across every single specification (`18/18` positive, `+0.019` to `+0.220`).** On sustained termination endpoints (`>=30 s`, `>=60 s`, `>=5 min` non-AF), Bayesian adaptation gains `+0.192` (`AUROC 0.776`), `+0.220` (`0.809`), and `+0.161` (`0.818`) over ordinary piecewise-exponential survival.

8. **Does AF density add incremental predictive value after Bayesian patient adaptation under any alternative specification?**  
   **No.** Adding relative density (`rel_density_raw + has_prior_def_dens`) to the Bayesian Gamma-frailty model changes LOCO AUROC by `-0.039` to `+0.008` across all `18` specifications (`-0.019` on the primary baseline, `-0.001` under `60 s` bridging, `-0.004` under `60 s` sustained termination).

9. **Are the Bayesian Gamma-frailty mathematics, update rules, IPCW weights, and Cox PH assumptions valid?**  
   **Yes.**
   - **Pareto survival integral:** Closed-form Pareto survival matches independent `scipy.integrate.quad` over $\text{Gamma}(a + N_{\text{prior}}, \text{rate}=a + \Lambda_{\text{prior}})$ to `3.33e-14`.
   - **Update rules:** `patient_level_all_ge6m` (`14/201` patients have `>1` record) slightly improves on `baseline_record_all_ge6m` (`LOCO AUROC 0.7167` vs `0.7140`; `Brier 0.1903` vs `0.1915`), and performance increases monotonically with more prior history (`last_1`: `0.7042`, `last_5`: `0.7095`, `all`: `0.7140`).
   - **IPCW & PH:** Zero weights hit the `0.05` floor (`min_km_surv >= 0.941` across `15–120 min`, `ESS ratio >= 0.9994`), and Schoenfeld PH tests show no violations (`dens_W p = 0.772`, `dens_B p = 0.293`, `burd_W p = 0.305`, `burd_B p = 0.164`).
   - **Covariate provenance note:** `hist_mean_density` in `personalized_episodes.parquet` averages over all prior episodes (including `<6 min` episodes) rather than only prior `>=6 min` episodes (`max diff = 0.228` vs `>=6 min`-only mean), which is strictly causal (`<= onset_sec`).

10. **What is the final recommendation for the Heart Rhythm 2027 abstract?**  
    **The primary conclusions of V1.1 are measurement-robust and ready for submission, with two targeted framing refinements:**
    - Frame `HR_between < 1` (`0.78–0.89`) and **Bayesian patient-adaptive improvement** (`+0.019` to `+0.220` LOCO AUROC across all `18` specs) plus **lack of incremental predictive value of density** (`-0.039` to `+0.008`) as **robust across all tested definitions**.
    - Frame `HR_within > 1` (`1.076` primary) accurately as **sensitive to gap-bridging (`60 s`: `1.011`) and lookback duration (`<=3 h`: `0.95–0.99`)**, reinforcing that AF density primarily reflects patient-level episode architecture rather than a universal causal trigger of termination.

---

## Deliverable Inventory (`experiments/density_af_measurement_audit/`)

- `MEASUREMENT_METHODS_PROVENANCE.md` — Literature definitions, exact formulas, and citations.
- `MEASUREMENT_DEFINITION_REGISTRY.csv` — Formal registry of all operational definitions.
- `canonical_rhythm_semantics_audit.csv` — Interval integrity (`0` gaps/overlaps) and `AF` vs `AF + AFL` audit.
- `measurement_unit_tests.csv` — `14/14` mathematical property unit tests passed.
- `density_numerical_convergence.csv`, `density_oracle_comparison.csv`, `density_implementation_discrepancies.parquet` — Exact vs quadrature vs R-style 1-min comparison (`N=452`).
- `burden_missingness_sensitivity.csv` — Coverage (`90–100%`), lookback (`0.5–12 h`), and min-AF (`0–360 s`) sweeps.
- `density_saturation_and_joint_support.csv` — Saturation rates (`D >= 0.99`) and Mundlak sensitivity.
- `alternative_temporal_metrics.csv` — Charitos vs Butkuvienė aggregation vs 11 temporal/duration metrics.
- `episode_definition_reconciliation.csv` — `5 x 4` grid of bridging (`0–60 s`) $\times$ min duration (`0–360 s`).
- `outcome_definition_ledger.csv` — Outcomes `A–G` across horizons (`15–120 m`) and landmarks (`30 s–60 m`).
- `covariate_temporal_provenance.csv` — Complete provenance, missingness, and distribution audit for `34` covariates.
- `bayesian_likelihood_and_update_audit.csv` — Quadrature verification (`3.33e-14`) and update-rule sensitivity.
- `survival_evaluation_audit.csv` — IPCW positivity/ESS and Schoenfeld PH tests.
- `measurement_specification_results.csv` & `common_support_sensitivity_results.csv` — Full `18`-spec curve and `84`-patient common-support sensitivity.
- `figures/fig1_*.png` through `figures/fig9_*.png` — 9 publication-quality audit figures.
- `SHA256SUMS` — Cryptographic checksums of all audit scripts, tables, and figures.
