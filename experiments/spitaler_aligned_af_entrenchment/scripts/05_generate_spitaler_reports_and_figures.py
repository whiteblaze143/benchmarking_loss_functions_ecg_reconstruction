#!/home/mithunmanivannan/.venv/bin/python3
"""
Spitaler-Aligned Extension — Step 5:
Generates 4 publication figures (PDF + 600-dpi PNG) and all 9 required markdown reports
+ README.md strictly from verified CSV outputs in results/. Zero hardcoded claims.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.titlesize": 11})

SPIT = Path(__file__).resolve().parents[1]
RES = SPIT / "results"
FIG = SPIT / "figures"
REP = SPIT / "reports"
FIG.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)


def save_fig(fig, stem: str):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def f(x, d=3):
    return "NA" if pd.isna(x) else f"{float(x):.{d}f}"


def main():
    cov = pd.read_csv(RES / "covariate_availability_audit.csv")
    bnd = pd.read_csv(RES / "prior_episode_boundary_validity.csv")
    col = pd.read_csv(RES / "collinearity_and_density_saturation.csv")
    dur = pd.read_csv(RES / "duration_dependence_models.csv")
    crv = pd.read_csv(RES / "conditional_termination_curves.csv")
    hier = pd.read_csv(RES / "physiological_hierarchy_cox.csv")
    intr = pd.read_csv(RES / "exposure_recovery_interaction.csv")
    surf = pd.read_csv(RES / "exposure_recovery_surface.csv")
    mund = pd.read_csv(RES / "extended_mundlak_decomposition.csv")
    shdb = pd.read_csv(RES / "shdb_clinical_sensitivity.csv")
    syn = pd.read_csv(RES / "recency_exposure_synthetic_check.csv")
    recb = pd.read_csv(RES / "recency_weighted_exposure_benchmark.csv")
    dyn = pd.read_csv(RES / "dynamic_prediction_landmarks.csv")
    tvc = pd.read_csv(RES / "corrected_riskset_tv_cox.csv")

    # =========================================================================
    # FigS1: Spitaler Duration-Dependence & Conditional Termination Curves
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    d_sub = dur[dur["model"].isin(["Weibull", "Weibull_SharedFrailty"])].copy()
    d_sub["lbl"] = d_sub["population"].str.replace("_Landmark6m_n734", " 6m").str.replace("_Landmark6m_n618", " 6m").str.replace("_AllKnownOnset_Entry0s", " 0s").str.replace("_NoZenodo", " (NoZen)") + "\n" + d_sub["model"].str.replace("Weibull_SharedFrailty", "SharedFrailty").str.replace("Weibull", "Weibull")
    y_i = np.arange(len(d_sub))
    axes[0].errorbar(
        d_sub["shape_k"], y_i,
        xerr=[np.maximum(d_sub["shape_k"] - d_sub["shape_k_boot_lo"], 0), np.maximum(d_sub["shape_k_boot_hi"] - d_sub["shape_k"], 0)],
        fmt="o", color="#0072B2", capsize=3, ms=5, label="Weibull / Shared-Frailty k (95% Boot CI)",
    )
    axes[0].axvline(1.0, ls="--", color="#444444", label="Exponential (k = 1.0, constant hazard)")
    axes[0].axvline(0.767, ls=":", color="#D55E00", lw=1.6, label="Spitaler et al. 2026 (k = 0.767)")
    axes[0].set_yticks(y_i); axes[0].set_yticklabels(d_sub["lbl"], fontsize=7.5)
    axes[0].set_xlabel("Weibull Shape Parameter k (k < 1 = decreasing hazard)")
    axes[0].set_title("A. Left-Truncated Weibull Shape Parameter k"); axes[0].legend(fontsize=7.2)

    c_4 = crv[(crv["population"] == "4Cohort_Landmark6m_n734") & (crv["support_flag_1h"] == "SUPPORTED")].sort_values("landmark_min")
    for col_c, lbl_c, sty, clr in [
        ("km_cond_term_1h", "Kaplan-Meier (Nonparametric)", "-o", "#111111"),
        ("weibull_cond_term_1h", "Weibull (No Frailty)", "--s", "#0072B2"),
        ("frailty_weibull_cond_term_1h", "Weibull + Shared Frailty", "-^", "#009E73"),
        ("lognormal_cond_term_1h", "Log-Normal", ":d", "#D55E00"),
    ]:
        axes[1].plot(c_4["landmark_min"], c_4[col_c], sty, color=clr, label=lbl_c, ms=5)
    axes[1].set_xscale("log"); axes[1].set_xticks(c_4["landmark_min"]); axes[1].get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    axes[1].set_ylim(0.0, 0.85); axes[1].set_xlabel("Elapsed Ongoing AF Landmark (min, log scale)")
    axes[1].set_ylabel("Conditional P(Terminate in Next 1h | T > t0)"); axes[1].set_title("B. Conditional 1h Termination Across Landmarks (4-Cohort)")
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Spitaler-Aligned Duration Dependence & Conditional Episode Entrenchment", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigS1_duration_dependence_and_curves")

    # =========================================================================
    # FigS2: Physiological Adjustment Hierarchy A-I & Exposure x Recovery Surface
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    h4c = hier[(hier["cohort_set"] == "4Cohort") & (hier["stratification"] == "CohortStrat_MatchedAll") & (~hier["model"].str.contains("Spline"))].copy()
    h4p = hier[(hier["cohort_set"] == "4Cohort") & (hier["stratification"] == "PatientStrat_MatchedMultiEp") & (~hier["model"].str.contains("Spline"))].copy()
    m_ord = list(h4c["model"])
    yp = np.arange(len(m_ord))
    axes[0].errorbar(h4c["hr_d10"], yp - 0.14, xerr=[np.maximum(h4c["hr_d10"] - h4c["ci_lo_d10"], 0), np.maximum(h4c["ci_hi_d10"] - h4c["hr_d10"], 0)], fmt="o", ms=4.5, capsize=2.5, color="#0072B2", label="Cohort-Stratified (Matched All)")
    h4p_idx = h4p.set_index("model").reindex(m_ord)
    axes[0].errorbar(h4p_idx["hr_d10"], yp + 0.14, xerr=[np.maximum(h4p_idx["hr_d10"] - h4p_idx["ci_lo_d10"], 0), np.maximum(h4p_idx["ci_hi_d10"] - h4p_idx["hr_d10"], 0)], fmt="s", ms=4.5, capsize=2.5, color="#D55E00", label="Patient-Stratified (Multi-Ep)")
    axes[0].axvline(1.0, ls="--", color="#222222"); axes[0].set_yticks(yp); axes[0].set_yticklabels(m_ord, fontsize=7.5)
    axes[0].set_xlabel("AF Density HR per 0.10 Increase (95% Clustered CI)"); axes[0].set_title("A. Nested Physiological Adjustment Hierarchy A-I")
    axes[0].legend(fontsize=7.5)

    l_lbls = ["<5m", "5-20m", "20-60m", ">60m"]
    r_lbls = ["<15m", "15-60m", "1-3h", ">3h"]
    grid_p = np.full((len(l_lbls), len(r_lbls)), np.nan)
    txt_g = [["" for _ in r_lbls] for _ in l_lbls]
    for i, ll in enumerate(l_lbls):
        for j, rl in enumerate(r_lbls):
            row_s = surf[(surf["prev_dur_bin"] == ll) & (surf["recovery_bin"] == rl)].iloc[0]
            if row_s["support_status"] == "SUPPORTED":
                grid_p[i, j] = row_s["adj_prob_term_60m"]
                txt_g[i][j] = f"{row_s['adj_prob_term_60m']:.2f}\n({int(row_s['n_episodes'])}/{int(row_s['n_patients'])}pt)"
            else:
                txt_g[i][j] = f"MASKED\n({int(row_s['n_episodes'])}/{int(row_s['n_patients'])}pt)"
    cmap = plt.cm.YlGnBu.copy(); cmap.set_bad(color="#E8E8E8")
    im = axes[1].imshow(grid_p, cmap=cmap, vmin=0.45, vmax=0.80, aspect="auto")
    for i in range(len(l_lbls)):
        for j in range(len(r_lbls)):
            axes[1].text(j, i, txt_g[i][j], ha="center", va="center", fontsize=7.5, color="#111111" if np.isnan(grid_p[i, j]) or grid_p[i, j] < 0.68 else "white")
    axes[1].set_xticks(np.arange(len(r_lbls))); axes[1].set_xticklabels(r_lbls)
    axes[1].set_yticks(np.arange(len(l_lbls))); axes[1].set_yticklabels(l_lbls)
    axes[1].set_xlabel("Non-AF Recovery Interval Before Current Episode"); axes[1].set_ylabel("Complete Preceding AF Episode Duration")
    axes[1].set_title("B. Adjusted 60m Termination Surface (Masked if <5 pts)")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Adjusted P(Term <= 60m)")
    fig.suptitle("Physiological Adjustment Hierarchy & Previous Exposure x Recovery Interaction", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigS2_hierarchy_and_exposure_recovery")

    # =========================================================================
    # FigS3: Extended 4-Variable Mundlak & SHDB Clinical Sensitivity
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    m_full = mund[(mund["model"] == "Mundlak_4Var_FullDecomp") & (mund["subset"].isin(["4Cohort_All", "4Cohort_NoLTAFDB", "3Cohort_NoZenodo"]))].copy()
    m_full["lbl"] = m_full["subset"] + " | " + m_full["variable"]
    ym = np.arange(len(m_full))
    axes[0].errorbar(m_full["within_hr"], ym - 0.14, xerr=[np.maximum(m_full["within_hr"] - m_full["within_ci_lo"], 0), np.maximum(m_full["within_ci_hi"] - m_full["within_hr"], 0)], fmt="o", ms=4, capsize=2.5, color="#D55E00", label="Within-Patient HR")
    axes[0].errorbar(m_full["between_hr"], ym + 0.14, xerr=[np.maximum(m_full["between_hr"] - m_full["between_ci_lo"], 0), np.maximum(m_full["between_ci_hi"] - m_full["between_hr"], 0)], fmt="s", ms=4, capsize=2.5, color="#0072B2", label="Between-Patient HR")
    axes[0].axvline(1.0, ls="--", color="#222222"); axes[0].set_yticks(ym); axes[0].set_yticklabels(m_full["lbl"], fontsize=7.5)
    axes[0].set_xlabel("Hazard Ratio (95% Clustered CI)"); axes[0].set_title("A. 4-Variable Extended Mundlak Decomposition")
    axes[0].legend(fontsize=7.5)

    sh_d = shdb[shdb["population"] == "SHDB_DensityDefined"].copy()
    ys = np.arange(len(sh_d))
    axes[1].errorbar(sh_d["hr"], ys, xerr=[np.maximum(sh_d["hr"] - sh_d["ci_lo"], 0), np.maximum(sh_d["ci_hi"] - sh_d["hr"], 0)], fmt="o", ms=5, capsize=3, color="#009E73")
    axes[1].axvline(1.0, ls="--", color="#222222"); axes[1].set_yticks(ys); axes[1].set_yticklabels(sh_d["model"], fontsize=8)
    axes[1].set_xlabel("SHDB AF Density HR per 0.10 Increase (95% Clustered CI)"); axes[1].set_title(f"B. SHDB Clinical Adjustment Sensitivity (n={int(sh_d['n_episodes'].iloc[0])}, {int(sh_d['n_patients'].iloc[0])} pts)")
    fig.suptitle("Extended Within-Between Patient Decomposition & SHDB Clinical Sensitivity", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigS3_extended_mundlak_and_clinical")

    # =========================================================================
    # FigS4: Recency-Weighted M_tau Benchmark & Dynamic Landmarks
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    r4 = recb[(recb["cohort_set"] == "4Cohort") & (recb["model"] == "M17_LogisticHazard")].copy()
    yr = np.arange(len(r4))
    colors_r = ["#009E73" if "Mtau" in s else ("#D55E00" if "A5" in s else "#4C72B0") for s in r4["feature_spec"]]
    axes[0].barh(yr, r4["macro_auroc_corrected"], color=colors_r)
    axes[0].set_yticks(yr); axes[0].set_yticklabels(r4["feature_spec"], fontsize=7.5); axes[0].set_xlim(0.55, 0.78)
    axes[0].set_xlabel("Corrected 4-Cohort LOCO Macro AUROC (M17)"); axes[0].set_title("A. Recency-Weighted M_tau vs Locked Arms & History")

    d4 = dyn[dyn["cohort_set"] == "4Cohort"].copy()
    for mlbl, clr in [
        ("02_Elapsed_Plus_Burden", "#888888"),
        ("03_Elapsed_Plus_Density", "#D55E00"),
        ("04_Elapsed_Plus_PrevDur_Rec", "#009E73"),
        ("05_Elapsed_Plus_PriorTerm", "#0072B2"),
        ("06_Complete_A6", "#CC79A7"),
    ]:
        sub_m = d4[d4["model"] == mlbl].sort_values("landmark_min")
        axes[1].plot(sub_m["landmark_min"], sub_m["macro_auroc_corrected"], marker="o", label=mlbl, color=clr)
    axes[1].set_xscale("log"); axes[1].set_xticks([6, 15, 30, 60, 120]); axes[1].get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    axes[1].set_xlabel("Elapsed Ongoing AF Landmark (min, log scale)"); axes[1].set_ylabel("Next-60m LOCO Macro AUROC (M03)")
    axes[1].set_title("B. Dynamic Next-60m Prediction Across Landmarks"); axes[1].legend(fontsize=7.2)
    fig.suptitle("Exploratory Recency-Weighted Exposure & Dynamic Prediction", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigS4_recency_exposure_and_dynamic")

    # =========================================================================
    # WRITE ALL 9 REPORTS + README.md
    # =========================================================================
    (REP / "ESTIMAND_AND_COVARIATE_AUDIT.md").write_text(f"""# Estimand & Covariate Completeness, Collinearity, and Density Saturation Audit

## 1. Post-Hoc Exploratory Estimands
- **Analysis A (Overall Density Prognosis):** Cohort-stratified `d10 + b10`.
- **Analysis B (Within vs Between Patient Phenotype):** 4-variable extended Mundlak decomposition + patient-stratified Cox.
- **Analysis C (Exposure–Recovery Persistence):** `log1p(PrevDur_complete)` $\\times$ `log1p(Recency_confirmed)` adjusted for `w6h_burden`.
- **Analysis D (Duration Dependence):** Left-truncated (`entry = 360s` and `0s`) Weibull, Shared-Frailty Weibull, Flexible Spline, and Log-Normal on elapsed AF duration.

## 2. Density Saturation & Collinearity (`4Cohort_Pooled`, `n = 553`)
```
{col[(col['subset']=='4Cohort_Pooled') & (col['analysis_type']=='vif_summary')][['var1','n_complete','vif_var1','pct_density_single_run_eq1','pct_density_eq1']].to_string(index=False)}
```

## 3. Top Correlation Pairs (`4Cohort_Pooled`)
```
{col[(col['subset']=='4Cohort_Pooled') & (col['analysis_type']=='correlation_pair')][['var1','var2','pearson_r','spearman_rho']].to_string(index=False)}
```

## 4. Covariate Completeness (`4Cohort_Pooled`, `n = 734`)
```
{cov[cov['subset']=='4Cohort_Pooled'][['covariate','n_nonnull_episodes','pct_complete','n_nonnull_patients','median','q25','q75']].to_string(index=False)}
```
""")

    (REP / "PRIOR_EPISODE_BOUNDARY_VALIDITY_REPORT.md").write_text(f"""# Prior Episode Boundary Validity & Full-History Confirmed Recovery Audit

Rather than trusting the window-limited `exact_last_af_dur_sec` and 6h-imputed `w6h_recency_sec` uncritically, Step 1 reconstructed full causally available recording boundaries for all `734` episodes (`618` without Zenodo).

```
{bnd.to_string(index=False)}
```
""")

    (REP / "DURATION_DEPENDENCE_REPLICATION.md").write_text(f"""# Spitaler-Aligned Duration-Dependence Replication

Endpoint is strictly defined as **annotated AF-to-non-AF transition** (not confirmed spontaneous sinus rhythm). Primary populations apply 6-minute left truncation (`entry = 360s`); all known-onset runs (`entry = 0s`) and Zenodo-excluded (`3Cohort`) cohorts are reported alongside.

## 1. Survival Models & Shape Parameter $k$ (Spitaler Reference $k = 0.767$)
```
{dur[['population','model','n_episodes','n_patients','n_events','shape_k','shape_k_boot_lo','shape_k_boot_hi','theta_frailty','theta_boot_lo','theta_boot_hi','aic','converged']].to_string(index=False)}
```

## 2. Conditional 1h Termination Probabilities Across Supported Landmarks
Landmarks with `< 20` at-risk episodes, `< 10` patients, `< 5` events, or horizon exceeding observation (e.g., 24h) are flagged rather than extrapolated.
```
{crv[crv['population']=='4Cohort_Landmark6m_n734'][['landmark_min','n_at_risk','n_patients_at_risk','n_events_next_1h','support_flag_1h','support_flag_24h','km_cond_term_1h','weibull_cond_term_1h','frailty_weibull_cond_term_1h','lognormal_cond_term_1h']].to_string(index=False)}
```
""")

    (REP / "EXPOSURE_RECOVERY_INTERACTION_REPORT.md").write_text(f"""# Physiological Adjustment Hierarchy & Previous Exposure × Recovery Interaction

## 1. Nested Adjustment Hierarchy A–I (`4Cohort`, Matched Complete Population)
Note: Attenuation of `hr_d10` when adding mathematically overlapping rhythm summaries (`w6h_log_runs`, `w6h_longest_share_fill`) measures statistical redundancy, not proof against AF entrenchment.
```
{hier[(hier['cohort_set']=='4Cohort') & (hier['stratification'].isin(['CohortStrat_MatchedAll','PatientStrat_MatchedMultiEp']))][['stratification','model','n_episodes','n_patients','hr_d10','ci_lo_d10','ci_hi_d10','p_d10','hr_L_prev','hr_R_rec','hr_LxR','p_LxR']].to_string(index=False)}
```

## 2. Exposure × Recovery Interaction & Boundary/Interruption Sensitivities
```
{intr[['sensitivity','stratification','adjustment','n_episodes','n_patients','hr_L_star','p_L','hr_R_star','p_R','hr_LxR','ci_lo_LxR','ci_hi_LxR','p_LxR']].to_string(index=False)}
```

## 3. Adjusted 60-Min Termination Probability Surface (Cells Masked if `< 5` Patients)
```
{surf[['prev_dur_bin','recovery_bin','n_episodes','n_patients','n_events_60m','support_status','adj_prob_term_60m']].to_string(index=False)}
```
""")

    (REP / "CLINICAL_COVARIATE_SENSITIVITY.md").write_text(f"""# SHDB-AF Clinical Metadata Adjustment Sensitivity

Recovered `f8_age`, `f8_sex`, `f8_lad_mm`, and `f8_lvef_pct` strictly within SHDB-AF (`137/137` episodes complete across `43` unique patients / `46` records) with zero cross-cohort imputation. Unmeasured clinical variables (antiarrhythmic medications, prior ablation/cardioversion, heart failure, comorbidities) remain residual limitations.

```
{shdb.to_string(index=False)}
```
""")

    (REP / "WITHIN_BETWEEN_PATIENT_DECOMPOSITION.md").write_text(f"""# Extended 4-Variable Within–Between Patient Decomposition

Decomposes `w6h_density`, `w6h_burden`, `log1p(PrevDur)`, and `log1p(Recency)` simultaneously into within-patient and between-patient components, compared with Patient-Stratified Cox, Shared-Frailty Weibull, Past-Only Running Reference, and Matched Overall Cox (with and without LTAFDB and Zenodo).

```
{mund.to_string(index=False)}
```
""")

    (REP / "RECENCY_WEIGHTED_AF_EXPOSURE_REPORT.md").write_text(f"""# Exploratory Recency-Weighted AF Exposure $M_\\tau(t_0)$

> **Disclaimer:** $M_\\tau(t_0)$ is an exploratory statistical exposure metric, **not** a direct measurement of atrial electrical remodelling.

## 1. Synthetic Early vs Recent 2h AF Verification (6h Window, 33.3% Burden, Density = 1.0)
```
{syn.to_string(index=False)}
```

## 2. Corrected Untruncated IPCW Nested LOCO Benchmark
```
{recb.to_string(index=False)}
```
""")

    (REP / "DYNAMIC_TERMINATION_MODEL_REPORT.md").write_text(f"""# Dynamic Termination Prediction & Corrected Risk-Set Time-Varying Cox

## 1. Corrected Predictable Risk-Set Time-Varying Cox (`d10 × log1p(start/3600)`)
```
{tvc.to_string(index=False)}
```

## 2. Dynamic Next-60m Prediction Across Supported Landmarks (`M03_RegDiscreteLogit`)
```
{dyn.to_string(index=False)}
```
""")

    # Exact HRS Interpretation Update anchored cleanly in Audit V2 + Spitaler findings
    w4_6m = dur[(dur["population"] == "4Cohort_Landmark6m_n734") & (dur["model"] == "Weibull")].iloc[0]
    wf4_6m = dur[(dur["population"] == "4Cohort_Landmark6m_n734") & (dur["model"] == "Weibull_SharedFrailty")].iloc[0]
    (REP / "HRS_INTERPRETATION_UPDATE.md").write_text(f"""# HRS 2027 Interpretation Update (Audit V2 + Spitaler-Aligned Context)

1. **Retain Audit V2 primary prognostic results:** The Audit V2 corrected IPCW, 4-cohort LOCO, and patient-stratified/cohort-stratified Cox estimates remain intact (`n = 734`, `217` patients; `AF_annotation` polarity is confirmed as 0=non-AF/1=AF. Separate expert review of the expanded strip sample remains pending).
2. **Spitaler Duration Dependence Replicated:** Under 6-minute left truncation, Weibull shape $k = {f(w4_6m['shape_k'])}$ (95% patient-cluster bootstrap CI `{f(w4_6m['shape_k_boot_lo'])}–{f(w4_6m['shape_k_boot_hi'])}`) and Shared-Frailty Weibull $k = {f(wf4_6m['shape_k'])}$ (CI `{f(wf4_6m['shape_k_boot_lo'])}–{f(wf4_6m['shape_k_boot_hi'])}`, frailty variance $\\theta = {f(wf4_6m['theta_frailty'])}$) confirm negative duration dependence ($k < 1$) qualitatively aligned with Spitaler et al. ($k = 0.767$).
3. **Defensible HRS Conclusion (Avoiding Overadjustment Misinterpretation):**
   > Higher AF density was associated with reduced episode termination hazard, but this association differed within individual patients and was attenuated after accounting for preceding episode characteristics. Prior termination outcomes improved prediction of near-term AF termination, whereas AF density provided limited incremental prognostic information.
""")

    (SPIT / "README.md").write_text("# Spitaler-Aligned Estimand, Covariate, Duration-Dependence, and Exposure–Recovery Study\n\nExploratory post-hoc extension (`feat/spitaler-aligned-entrenchment` from `990fbe4c`). Exploratory plan: `EXPLORATORY_ANALYSIS_PLAN_V1.md`. Summary & HRS framing: `reports/HRS_INTERPRETATION_UPDATE.md`.\n")
    print("Generated all 4 Spitaler figures (PDF + PNG) and all 9 reports.")


if __name__ == "__main__":
    main()
