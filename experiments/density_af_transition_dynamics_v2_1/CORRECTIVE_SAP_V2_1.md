# DENSITY-AF — Transition Dynamics SAP V2.1: Final Inferential Reconciliation

**Directory:** `experiments/density_af_transition_dynamics_v2_1/`  
**Scope:** Bounded corrective audit of SAP V2.0 (`experiments/density_af_transition_dynamics/`). Preserves all prior directories, HRS 2027 abstracts, figures, and frozen results untouched.

## Prespecified Corrections
1. **Common-Reference Transition Analysis (P0):**
   - `Model A`: Full `449` termination (`T`) + `425` reinitiation (`R`) risk sets, using identical patient reference means computed exclusively from the full `449` `T` population.
   - `Model B`: Matched `425` observed-termination episodes for both `T` and `R` with common patient reference means.
   - `Model C`: Strictly past-only contextual reference (`>= 1` prior defined-density episode, no median fill).
2. **Complete 4-Hypothesis Inferential Family (P0):**
   - `2,000`-replicate cohort-stratified patient-clustered bootstrap (preserving both `T` and `R` records per sampled patient, unique bootstrap patient IDs, tracking `score_norm`, `cond_num`, `n_finite`, and `n_converged`) + `lifelines.CoxPHFitter` robust SE verification, with **Holm adjustment across all 4 primary hypotheses** (`beta_D_B_T`, `beta_D_B_R`, `H1B`, `H1W`).
3. **Identical-Support Opportunity Analysis (P1):** Intersection of active-AF, defined 6-h density, observed termination, complete 6-h landmark follow-up, and complete 6-h post-offset follow-up, holding target rows, patient means, and covariates constant across `Y_R`, `R`, `A_post_60`, `A_post_360`, and `%` occupancy.
4. **Fixed-Grid Row-Preserving Selection (P1):** Replace `groupby().first()` with `sort_values(["patient", "record", "t0_sec"]).drop_duplicates("patient", keep="first")`, audit changes vs V2.0, and run LOCO ridge prediction with paired patient-bootstrap CIs.
5. **Harmonization-Consistent Transition Rates & Patient-Weighted Discordance (P1).**
6. **SHDB Row-Preserving Clinical Context (P2).**
