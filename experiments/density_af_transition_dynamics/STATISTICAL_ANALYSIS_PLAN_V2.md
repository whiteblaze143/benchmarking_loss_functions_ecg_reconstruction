# DENSITY-AF: Transition Dynamics and Clinical Rhythm Phenotyping — Statistical Analysis Plan V2.0

**Directory:** `experiments/density_af_transition_dynamics/`  
**Source Git Commit:** `8888994094b53e796d7921260b88935972`  
**Study Type:** Post hoc, hypothesis-generating analysis motivated by `experiments/density_af_clinical_endpoints/`. Registered prior to executing Experiments 1–8. All prior frozen experiments, HRS 2027 abstracts, and figures remain untouched.

---

## 1. Primary Scientific Question & Competing Hypotheses

> **Question:** Does preceding 6-hour Charitos AF density distinguish persistence-dominated from recurrence-dominated rhythm dynamics after accounting for the actual opportunity for each rhythm transition?

- **H1 (Persistence phenotype):** Higher density identifies patients with longer, less frequently recurring episodes (lower termination and reinitiation hazards after accounting for state-specific exposure).
- **H2 (Mathematical coupling / opportunity):** Longer index episodes simply leave less calendar opportunity $R = \max(0, 360 - F)$ for subsequent episodes in a fixed 6-h window; the negative recurrent-exposure association attenuates under fixed post-offset follow-up or state-specific exposure analysis.
- **H3 (Redundant biomarker):** Associations attenuate after conventional episode-history adjustment.

## 2. Fixed Analytical Populations (`P0`–`P7`)

- **P0:** Complete canonical rhythm population (`349` annotated recordings).
- **P1:** Frozen active-AF 6-min landmarks (`615` episodes, `201` patients; excludes the 3 LTAFDB `nonAF`-at-landmark exceptions).
- **P2:** Complete 6-h future-window population (`435` P1 landmarks, `162` patients).
- **P3:** Defined-density primary association population (`305` P2 windows, `84` patients).
- **P4 / P4D:** Greedy non-overlapping 6-h outcome windows within each recording (`P2` / `P3`).
- **P5:** Equal-patient-weighted population (inverse within-patient eligible target count).
- **P6:** Offset-landmarked recurrence population (verified observed AF terminations with immediately adjacent known `nonAF`, censored at first `unknown` or recording boundary, excluding single-sample IRIDIA terminal `nonAF`).
- **P7:** Independent fixed-grid 12-h population (earliest complete 12-h block per patient: 6-h exposure $\to$ 6-h outcome, not conditioned on AF onset/termination at midpoint).

## 3. Primary Inferential Family & Multiplicity Control

The primary inferential family (Holm-adjusted $\alpha = 0.05$) consists of 4 tests in Experiment 3 (`transition_specific_cox_models.csv` / `joint_transition_contrasts.csv`):
1. Between-patient density association with termination (`beta_D_B_T`).
2. Between-patient density association with reinitiation (`beta_D_B_R`).
3. Direct between-patient transition contrast (`H1B: beta_D_B_T - beta_D_B_R = 0`).
4. Direct within-patient transition contrast (`H1W: beta_D_W_T - beta_D_W_R = 0`).

All other analyses (Experiments 1, 2, 4, 5, 6, 7, 8, and sensitivity rows) are secondary or exploratory.

## 4. Equivalence Margins (Experiment 7)

Candidate margins on `Y_T` (6-h total AF minutes per `+0.10` density): `±6 min` (`1.67 pp`), `±15 min` (`4.17 pp`), `±30 min` (`8.33 pp`), evaluated with 90% CIs / TOST (`alpha = 0.05`).
