# DYNAMIC-PERSIST-AF — Recency-Weighted Bayesian Frailty Report (Errata-Corrected)

**Directory:** `experiments/dynamic_persist_af/`  
**Status:** Archived as a secondary manuscript sensitivity analysis. The frozen static Gamma-frailty model (`Arm C`), HRS 2027 abstract, and central figure remain unchanged.  
**Cohort:** Frozen `618`-episode, `201`-patient cohort (`personalized_episodes.parquet`), evaluated with identical target episodes, split-isolated IPCW weights, and causal prediction timestamps (`offset_sec <= onset_sec`).

---

## 1. Decision Against Prespecified Acceptance Criteria

| Criterion | Result (`Arm D` / `Arm D6h` vs `Arm C`) | Verdict |
| --- | --- | --- |
| Paired LOCO IPCW Brier improvement | `Arm D`: `+0.0009` (`[-0.0019, +0.0035]`); `Arm D6h`: `+0.0011` (`[-0.0011, +0.0033]`) | **Not met** (Static `Arm C` has lowest Brier `0.1915`) |
| Patient-weighted LOCO improvement | `Arm D` `AUROC_pw = 0.6734` vs `Arm C` `0.6691` (driven by `LTAFDB`: `0.7560` vs `0.7424`; `IRIDIA`: `0.6962` vs `0.6962`; `SHDB`: `0.5682` vs `0.5686`) | **Not met** (LTAFDB-dependent; no PW bootstrap CI) |
| Cohort-specific calibration | `Arm D` vs `Arm C` slopes: `IRIDIA 1.439 vs 1.439`, `LTAFDB 0.959 vs 0.886`, `SHDB 0.762 vs 0.758` | No generalizable calibration gain |
| Exploratory half-life sweep | `LOCO Brier` improves monotonically as $t_{1/2} \to \infty$ (`0.1954` at `1h` $\to$ `0.1915` at $\infty$) | **Favors static frailty** |
| Incremental density after dynamic adaptation | LOCO: `Arm E -0.0267`, `Arm F -0.0192`, `Arm G -0.0256`; 5-fold CV `Arm F`: `+0.0069 [-0.0015, +0.0153]` (`ΔBrier = -0.0028`) | **No consistent incremental value** |

**Recommendation:** **Retain the existing static Gamma-frailty model (`Arm C`)** for the primary study and HRS 2027 abstract.

---

## 2. Main Results (LOCO Equal-Cohort Macro & 5-Fold Patient CV)

*Methodological note:* `ArmD_Dynamic_DevelopmentSelectedHL` selects $t_{1/2} \in \{1, 3, 6, 12, 24, 48, \infty\}\,\text{h}$ via **in-sample development-set IPCW Brier tuning** (without held-out cohort access), not inner nested cross-validation. The fixed half-life sweep (`dynamic_persist_af_halflife_sweep.csv`) is retained as an exploratory sensitivity analysis; it shows that exponential discounting does not improve predictions over `24–48 h` Holter recordings, rather than proving that physiological frailty is strictly constant.

| Split | Arm | AUROC (EW) | IPCW Brier (EW) | AUROC (PW) | IPCW Brier (PW) |
| --- | --- | --- | --- | --- | --- |
| `LOCO` | `Arm A (Ordinary PE)` | `0.6688` | `0.2069` | `0.6395` | `0.2605` |
| `LOCO` | `Arm B (Prior-only)` | `0.6293` | `0.2278` | `0.5957` | `0.2457` |
| `LOCO` | `Arm C (Static Posterior)` | `0.7141` | **`0.1915`** | `0.6691` | `0.2326` |
| `LOCO` | `ArmD_Dynamic_DevelopmentSelectedHL` | `0.7147` | `0.1924` | `0.6734` | `0.2318` |
| `LOCO` | `ArmD6h_Dynamic_Fixed6h` | `0.7086` | `0.1927` | `0.6665` | `0.2325` |
| `LOCO` | `ArmE_Dynamic_AbsDensity` | `0.6879` | `0.1946` | `0.6442` | `0.2378` |
| `LOCO` | `ArmF_Dynamic_RelDensity` | `0.6954` | `0.1924` | `0.6551` | `0.2322` |
| `LOCO` | `ArmG_Dynamic_DensPropInteract` | `0.6891` | `0.1964` | `0.6440` | `0.2347` |
| `5-Fold CV` | `Arm C (Static Posterior)` | `0.8184` | `0.1710` | `0.7244` | `0.1919` |
| `5-Fold CV` | `ArmD_Dynamic_DevelopmentSelectedHL` | `0.8126` | `0.1732` | `0.7205` | `0.1919` |
| `5-Fold CV` | `ArmF_Dynamic_RelDensity` | `0.8195` | `0.1704` | `0.7249` | `0.1895` |

---

## 3. Cohort-Specific LOCO Metrics (`dynamic_persist_af_cohort_metrics.csv`)

- **IRIDIA (`n=226`):** `Arm C` (`AUROC_ew=0.6871, Brier_ew=0.2228, AUROC_pw=0.6962`) vs `Arm D` (`AUROC_ew=0.6871, Brier_ew=0.2228, AUROC_pw=0.6962`).
- **LTAFDB (`n=255`):** `Arm C` (`AUROC_ew=0.7247, Brier_ew=0.1581, AUROC_pw=0.7424`) vs `Arm D` (`AUROC_ew=0.7268, Brier_ew=0.1607, AUROC_pw=0.7560`).
- **SHDB (`n=137`):** `Arm C` (`AUROC_ew=0.7306, Brier_ew=0.1937, AUROC_pw=0.5686`) vs `Arm D` (`AUROC_ew=0.7301, Brier_ew=0.1937, AUROC_pw=0.5682`).

---

## 4. Density & Exploratory Interaction Ablation

- **Balanced reporting of density ablations:** In LOCO, adding relative density (`Arm F`) yields `ΔAUROC = -0.0192` (`[-0.0447, +0.0073]`, `ΔBrier = +0.000003`); in 5-fold patient CV, `Arm F` shows a small, statistically inconclusive favorable shift (`ΔAUROC = +0.0069 [-0.0015, +0.0153]`, `ΔBrier = -0.0028 [-0.0063, +0.0005]`). Overall, AF density does not consistently improve termination prediction beyond patient-adaptive episode history.
- **Arm G scope:** `ArmG_Dynamic_DensPropInteract` (`CONV_COLS + rel_density_raw + has_prior_def_dens + rel_dens_x_log_z_dyn`, `l2_reg=0.1`, omitting an explicit `log_z_dyn` linear main-effect covariate) is an **exploratory predictive interaction ablation**, not a formal statistical test excluding physiological effect modification.

---

## 5. Deliverables

- `01_run_dynamic_persist_af.py`
- `dynamic_persist_af_metrics.csv`
- `dynamic_persist_af_contrasts.csv`
- `dynamic_persist_af_cohort_metrics.csv`
- `dynamic_persist_af_halflife_sweep.csv`
- `DYNAMIC_PERSIST_AF_REPORT.md`
- `SHA256SUMS`
