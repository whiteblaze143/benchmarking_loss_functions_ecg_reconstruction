# Timestamped Analysis Plan — Four-Cohort AF Termination Survival Benchmark (Zenodo Extension)

- **Timestamp:** 2026-12-15T18:48:00-05:00 (created prior to executing any new model evaluations)
- **Git Branch:** `feat/four-cohort-zenodo-extension` (branched from `main` at `78ed86f6`)
- **Reference Commits:** `d8476f082e7c456520e46d18d059840182272529` (corrected 3-cohort benchmark), `78ed86f6` (Zenodo v6 viability audit)
- **Cohorts:** `IRIDIA` (IRIDIA-AF), `LTAFDB` (Long Term AF Database), `SHDB` (Saitama Holter Database), `ZENODO` (Zenodo v6 `10.5281/zenodo.23921320`)

## 1. Epistemological & Analytical Hierarchy

1. **Locked Replication (Tier 1A):**
   - Reproduce exact counts (`349` recordings, `329` patients, `618` 6m-landmark episodes / `201` patients, `452` density-defined / `106` patients, `166` zero-burden), locked Cox HRs (`0.954`, `0.946`, `1.082`, `1.039`), and locked `M17_LogisticHazard` 3-cohort LOCO metrics (`A3=0.654936/0.208408`, `A4=0.618498/0.203322`, `A5=0.713661/0.192830`, `A6=0.713849/0.193133`; `A5-A3=+0.058724`, `A6-A5=+0.000188`), separating exact artifact verification from 5-seed retraining variability.
2. **Prespecified Primary Extension (Tier 1B):**
   - Freeze all 3-cohort (`IRIDIA + LTAFDB + SHDB`) models, imputation, scaling, and Empirical Bayes priors with zero hyperparameter tuning on `ZENODO`.
   - Evaluate strictly on `ZENODO` (`gap = 10 s`, strict `0%` unknown 6h pre-onset: `n = 116` episodes, `16` patients, `84` 60m events, `101` density-defined).
   - Note disclosure: `ZENODO` underwent prior aggregate eligibility & outcome-count auditing (`78ed86f6`); it is therefore described accurately as **held out from model development**, not outcome-blinded.
   - Primary predictive contrasts: `A5 - A3` (value of prior termination outcomes), `A6 - A5` (incremental value of AF density beyond `A5`), and secondary `A4 - A3` (density beyond conventional history).
   - Four-cohort pooled Cox/AFT associations (`n = 553` density-defined episodes, `117` patients) and four-cohort LOCO validation (`n = 734` episodes, `217` patients).
3. **Exploratory Extensions (Tiers 2–4 — Explicitly Non-Confirmatory):**
   - Relaxed `<= 5%` unknown `ZENODO` sensitivity (`n = 175`, `20` patients) with denominator bounds.
   - All `15` cohort-subset association models (`S0`–`S17`), `50` disjoint cross-cohort partitions (`14` training subsets), and `15` pooled patient-grouped internal CV evaluations.
   - Exhaustive `2^7 = 128` feature-family ablations (`B, C, R, D, L, T, F`), termination-history decomposition, and density-availability ablation.
   - Lookback (`1h–72h` natural + matched), landmark (`2m–60m`), horizon (`5m–24h`), gap (`5s, 10s, 30s`), patient-influence, nonlinear spline, and negative-control analyses.
   - Exploratory decision-curve analysis (DCA) and target-cohort recalibration sensitivity (distinct from frozen external validation).

## 2. Competing Hypotheses
- **H1:** AF density has independent prognostic value across cohorts after history adjustment.
- **H2:** AF density primarily summarizes conventional AF episode history.
- **H3:** AF density is informative only in specific temporal windows (e.g., 24h–48h lookbacks).
- **H4:** Prior termination outcomes (`A5 - A3`) generalize across independent monitoring populations.
- **H5:** Original findings are cohort-dependent (driven by LTAFDB or failing to transfer to Zenodo).
