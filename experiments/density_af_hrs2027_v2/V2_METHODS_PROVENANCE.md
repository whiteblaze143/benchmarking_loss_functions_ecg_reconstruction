# DENSITY-AF V2 — Methods Provenance & Literature Grounding

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_hrs2027_v2/` (preserves `experiments/density_af_hrs2027/` untouched)

## Primary Methodological References & Provenance

1. **Alternating Bivariate Hawkes Process (Experiment 9 & 10):**
   - **Published Source:** Henriksson, M., Martín-Yebra, A., Butkuviene, M., Rasmussen, J. G., Marozas, V., Petrėnas, A., Savelev, A., Platonov, P. G., & Sörnmo, L. (2021). *Modeling and Estimation of Temporal Episode Patterns in Paroxysmal Atrial Fibrillation.* IEEE Transactions on Biomedical Engineering, 68(1), 319–329. (`doi:10.1109/TBME.2020.2995563`)
   - **Published Clinical Application:** Saiz-Vivó, J., Corino, V. D. A., Martín-Yebra, A., Mainardi, L. T., Hatala, R., & Sörnmo, L. (2023). *Atrial fibrillation episode patterns as predictor of clinical outcome of catheter ablation.* Medical & Biological Engineering & Computing, 61, 317–327. (`doi:10.1007/s11517-022-02713-x`)
   - **Exact Equations Reproduced in `Hawkes-R`:**
     - Conditional intensities $\lambda_m(t) = \mu_m + \sum_{n=1}^2 \sum_{t_{n,k} < t} \alpha_{m,n} e^{-\beta_{m,n}(t - t_{n,k})}$ (`Eq. 6`), gated by binary occurrence functions $o_1(t) = \mathbf{1}[N_1(t) = N_2(t - d_2)]$ and $o_2(t) = \mathbf{1}[N_2(t) \neq N_1(t - d_1)]$ (`Eq. 8–9`) so $\tilde\lambda_m(t) = \lambda_m(t) o_m(t)$ (`Eq. 10`).
     - Reduced 8-parameter specification ($\beta_{1,1}=\beta_{1,2}=\beta_1$, $\beta_{2,1}=\beta_{2,2}=\beta_2$) with exact closed-form interval log-likelihood (`Eq. 11–13`, Appendix A).
     - Base intensity ratio $\mu = \mu_1 / \mu_2$ (`log(mu)`) and SR-to-AF decay $\beta_1 \in (0, 0.3]\ \text{min}^{-1}$ (matching Saiz-Vivó et al. 2023), plus minimum-episode eligibility ($\ge 10$ episodes / $20$ transitions).
   - **Proposed Modification (`Hawkes-P`):** Pooled/regularized population-level MLE fitted strictly on development patients' known observation intervals (`unknown` masked out) and frozen for causal forward filtering on held-out test patients using only prior observed transitions $[0, t_{\text{on}})$.
   - **V1 Correction:** V1's `exp_trans_60m` (called `hawkes_mem_hr` in V1) was a fixed-decay ($\tau = 60\text{ min}$) exponential transition-memory count, NOT a fitted Henriksson alternating Hawkes model; V2 renames it `exp_transition_memory_60m` and compares it directly against `Hawkes-R` and `Hawkes-P`.

2. **Contextual Within–Between Survival Decomposition (Experiment 8):**
   - Mundlak (1978) / Bell & Jones (2015) contextual decomposition in Cox proportional hazards: $D_{ij} = \bar D_i + (D_{ij} - \bar D_i)$ and $B_{ij} = \bar B_i + (B_{ij} - \bar B_i)$, with cohort-specific baseline hazards $\lambda_{0,c}(t)$ and patient-clustered robust variance + 2,000 patient-cluster bootstraps (and Gamma/Gaussian frailty sensitivity). Patient means $\bar D_i, \bar B_i$ are restricted strictly to retrospective descriptive decomposition and never used in prospective prediction.

3. **Matched Alternating Recurrent Events (Experiment 12):**
   - **Reference:** Wang, He, & Schaubel (2020), *Penalized Survival Models for the Analysis of Alternating Recurrent Event Data*, Biometrics (`doi:10.1111/biom.13153`); Loe, Murray, & Wu (2026), *Dynamic Prediction of Alternating Recurrent Events via Neural Network*, Biostatistics.
   - **Implementation:** Identical-cohort risk sets for termination ($\ge 6\text{ min}$ ongoing AF with full $6\text{ h}$ pre-onset history) and subsequent reinitiation after observed termination, plus direct Wald/bootstrap test of $\beta_{\text{term}} - \beta_{\text{reinit}}$.

4. **Internal-External Validation & Heterogeneity (Experiment 11):**
   - **Reference:** Riley et al. (2021, 2024), *Evaluation of clinical prediction models: from development to external validation* (`doi:10.1136/bmj-2023-074819`) and *Developing more generalizable prediction models from pooled studies and large clustered data sets* (`doi:10.1002/sim.8981`).
   - **Implementation:** Report within-cohort AUROC, IPCW Brier, calibration intercept/slope, equal-cohort macro summaries, and cohort-specific paired patient-bootstraps, explicitly separating cross-cohort base-rate separation from within-cohort discrimination.

5. **Early AF Entrenchment (Experiment 13):**
   - **Reference:** Spitaler et al. (2026), *Atrial fibrillation begets atrial fibrillation revisited: Early entrenchment of AF episodes*, Heart Rhythm (`doi:10.1016/j.hrthm.2026.10.019`).
