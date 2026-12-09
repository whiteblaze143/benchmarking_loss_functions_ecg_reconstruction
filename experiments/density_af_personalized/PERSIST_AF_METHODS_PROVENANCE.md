# PERSIST-AF — Methods Provenance & Literature Grounding

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_personalized/` (preserves `experiments/density_af_hrs2027_v2_1/` untouched)

## Methodological Foundation & Adaptations

1. **Bayesian Gamma-Frailty Piecewise-Exponential Survival (`BayesianGammaFrailty`):**
   - **Inspired by:** Wang, He, & Schaubel (2020), *Penalized Survival Models for the Analysis of Alternating Recurrent Event Data*, Biometrics (`doi:10.1111/biom.13153`); Spitaler et al. (2026), *Atrial fibrillation begets atrial fibrillation revisited: Early entrenchment of AF episodes*, Heart Rhythm (`pubmed:43020134`).
   - **Published Formulation vs Adaptation:** Rather than fitting retrospective joint penalized frailties across the entire recording, we implement a **strictly causal conjugate Gamma-frailty piecewise-exponential survival model** ($B = 5$ post-landmark bins `[0–5m, 5–15m, 15–30m, 30–60m, 60m+]`). Population baseline log-hazards $\gamma_b$, covariate weights $\beta$, and Gamma concentration $a$ ($z_i \sim \mathrm{Gamma}(a, a)$) are fitted exclusively in development cohorts via exact Gamma-Poisson marginal likelihood. For held-out patients, posterior frailty $z_i \mid \mathcal H_{i,<j} \sim \mathrm{Gamma}(a + N_{i,<j}, a + \Lambda_{i,<j})$ is updated sequentially using ONLY prior $\ge 6\text{-min}$ episodes with $\text{offset} \le \text{onset}$, yielding an exact closed-form Pareto survival integral $S(h \mid \mathcal H_{i,<j}, X_{ij}) = \left(\frac{a+\Lambda_{i,<j}}{a+\Lambda_{i,<j}+\Lambda_{\text{new}}(h;X_{ij})}\right)^{a+N_{i,<j}}$.

2. **Strictly Past-Only Contextual ML (`DiscreteLogit`, `LightGBM`, `SurvivalPFN`):**
   - **Inspired by:** Loe et al. (2025), *Random forest for dynamic risk prediction of recurrent events: a pseudo-observation approach*, Biostatistics (`doi:10.1093/biostatistics/kxaf007`).
   - **Adaptation:** Patient-level summaries (`prior_mean_af_dur`, `prior_mean_nonaf_dur`, `hist_term_rate`, `hist_init_rate`, `hist_mean_density`, `hist_mean_burden`, `rel_density`, `rel_burden`) are computed strictly from prior episodes in the same recording (`offset <= onset`), with empirical-Bayes shrinkage ($k=2$) toward development-fold medians. No future episodes or full-recording means ever enter any prediction feature.

3. **Optional Compact Ordered-History GRU (`CompactGRU`):**
   - **Inspired by:** Loe, Murray, & Wu (2026), *Dynamic Prediction of Alternating Recurrent Events via Neural Network*, arXiv:2606.30889.
   - **Adaptation:** Compact `16`-unit GRU over up to `20` strictly prior `(log_af_dur, log_nonaf_gap, obs_mask)` episodes trained with censoring-aware discrete-time BCE loss strictly inside development folds.
