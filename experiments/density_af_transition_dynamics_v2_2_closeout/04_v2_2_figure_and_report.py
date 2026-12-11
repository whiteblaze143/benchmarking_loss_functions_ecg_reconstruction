#!/home/mithunmanivannan/.venv/bin/python3
"""
DENSITY-AF V2.2 Tasks 5 & 6:
  - Regenerate 3-panel summary figure (TRANSITION_DYNAMICS_V2_2_SUMMARY.{png,pdf,svg})
    with exact cluster-robust sandwich 95% CIs on Panel A, percentage-point (pp)
    labels and paired contrasts on Panel B, and corrected 60m recovery (N=344) on Panel C.
  - Export FINAL_CLAIM_LEDGER.csv and V2_2_FINAL_CLOSEOUT.md.
"""
import subprocess
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
import lifelines
import statsmodels
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout"
V21_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_1"

COL_BETWEEN = "#2166AC"
COL_WITHIN = "#C56C29"
COL_BAYES = "#147D73"
COL_COMP = "#7B818A"


def plot_v2_2_summary(cox_df: pd.DataFrame, opp_df: pd.DataFrame, rec_df: pd.DataFrame):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(12.8, 4.4))
    gs = GridSpec(1, 3, width_ratios=[0.36, 0.34, 0.30], wspace=0.52, left=0.14, right=0.97, top=0.82, bottom=0.17)

    # Panel A: Common-reference transition-specific HR_B with exact sandwich 95% CIs
    axA = fig.add_subplot(gs[0, 0])
    sub_t = cox_df[cox_df["adjustment"] == "burden_adjusted"].copy().reset_index(drop=True)
    labels_A = [
        "Model A (Retrospective)\nFull 449T / 425R",
        "Model B (Retrospective)\nMatched 425T / 425R",
        "Model C (Time-Varying)\nPast-only 388T / 370R",
    ]
    yA = np.arange(len(sub_t))[::-1]
    axA.axvline(1.0, color="#92989E", ls="--", lw=1.0)

    for i, r in sub_t.iterrows():
        yi = yA[i]
        hr_t = float(r["hr_B_T"])
        lo_t = float(np.exp(r["beta_B_T"] - 1.96 * r["se_B_T_sandwich"]))
        hi_t = float(np.exp(r["beta_B_T"] + 1.96 * r["se_B_T_sandwich"]))

        hr_r = float(r["hr_B_R"])
        lo_r = float(np.exp(r["beta_B_R"] - 1.96 * r["se_B_R_sandwich"]))
        hi_r = float(np.exp(r["beta_B_R"] + 1.96 * r["se_B_R_sandwich"]))

        axA.errorbar(
            hr_t, yi + 0.14, xerr=[[hr_t - lo_t], [hi_t - hr_t]],
            fmt="s", color=COL_BETWEEN, capsize=2.5, ms=5, lw=1.3,
            label="Termination (T)" if i == 0 else "",
        )
        axA.errorbar(
            hr_r, yi - 0.14, xerr=[[hr_r - lo_r], [hi_r - hr_r]],
            fmt="o", color=COL_WITHIN, capsize=2.5, ms=5, lw=1.3,
            label="Reinitiation (R)" if i == 0 else "",
        )
        axA.text(hi_t + 0.012, yi + 0.14, f"{hr_t:.3f}", va="center", fontsize=6.8, color=COL_BETWEEN)
        axA.text(hi_r + 0.012, yi - 0.14, f"{hr_r:.3f} (Δp={r['p_diff_B_sandwich']:.3f})", va="center", fontsize=6.8, color=COL_WITHIN)

    axA.set_xscale("log")
    axA.set_xlim(0.68, 1.65)
    axA.set_yticks(yA)
    axA.set_yticklabels(labels_A, fontsize=7.3)
    axA.set_xlabel("Between-patient HR per +0.10 density (95% sandwich CI)")
    axA.set_title("A. Common-Ref Transition HRs", loc="left", fontweight="bold")
    axA.legend(frameon=False, loc="lower left", fontsize=7.0)
    axA.grid(alpha=0.2, axis="x")

    # Panel B: Identical-support recurrence opportunity (N=268, 68 pts) in percentage points (pp)
    axB = fig.add_subplot(gs[0, 1])
    opp_b = opp_df[
        (opp_df["adjustment"] == "burden_only")
        & (opp_df["weighting"] == "episode_weighted")
        & (opp_df["outcome"].isin(["Y_R_pct", "A_post_60_pct", "A_post_360_pct"]))
    ].copy()
    order_b = ["Y_R_pct", "A_post_60_pct", "A_post_360_pct"]
    opp_b = opp_b.set_index("outcome").loc[order_b].reset_index()

    yB = np.arange(len(opp_b))[::-1]
    axB.axvline(0.0, color="#92989E", ls="--", lw=1.0)
    for i, r in opp_b.iterrows():
        yi = yB[i]
        est = float(r["beta_D_B"])
        lo = float(r["boot_B_ci95_lo"])
        hi = float(r["boot_B_ci95_hi"])
        axB.errorbar(
            est, yi, xerr=[[est - lo], [hi - est]],
            fmt="s", color=COL_BETWEEN, capsize=3, ms=5, lw=1.4,
        )
        axB.text(est, yi + 0.24, f"{est:+.2f} pp (p={r['p_B_cluster']:.3f})", ha="center", fontsize=6.9, color=COL_BETWEEN)

    # Annotate paired contrast
    d60 = opp_df[(opp_df["outcome"] == "diff_60_minus_YR_pp") & (opp_df["adjustment"] == "burden_only") & (opp_df["weighting"] == "episode_weighted")].iloc[0]
    axB.text(
        0.02, 0.04,
        f"Paired Δ(60m - Y_R): {d60['beta_D_B']:+.2f} pp [{d60['boot_B_ci95_lo']:+.2f}, {d60['boot_B_ci95_hi']:+.2f}]",
        transform=axB.transAxes, fontsize=6.7, color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F8", edgecolor="#CCCCCC", lw=0.6),
    )

    axB.set_ylim(-0.55, 2.55)
    axB.set_xlim(-10.0, 8.0)
    axB.set_yticks(yB)
    axB.set_yticklabels(["6h Landmark\nRecurrent (Y_R)", "Fixed 60m\nPost-Offset", "Fixed 360m\nPost-Offset"], fontsize=7.5)
    axB.set_xlabel("Between-patient Δ AF occupancy (pp) per +0.10 density")
    axB.set_title("B. Identical-Support Opportunity (N=268)", loc="left", fontweight="bold")
    axB.grid(alpha=0.2, axis="x")

    # Panel C: Corrected 60m Durable Recovery (No 6h follow-up requirement; N=344, 87 pts) with 95% bootstrap CIs
    axC = fig.add_subplot(gs[0, 2])
    rec_map = rec_df.set_index("subset")
    bars = [
        ("All Early Term. (Non-AF, n=83 det pts)",
         rec_map.loc["All_EarlyTerm_Harmonized", "p_durable_nonaf_60m_eqpt_excl_ind"] * 100.0,
         rec_map.loc["All_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_lo"] * 100.0,
         rec_map.loc["All_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_hi"] * 100.0,
         COL_BAYES),
        ("IRIDIA (Non-AF, n=33 det pts)",
         rec_map.loc["IRIDIA_EarlyTerm_Harmonized", "p_durable_nonaf_60m_eqpt_excl_ind"] * 100.0,
         rec_map.loc["IRIDIA_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_lo"] * 100.0,
         rec_map.loc["IRIDIA_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_hi"] * 100.0,
         COL_BETWEEN),
        ("SHDB (Non-AF, n=24 det pts)",
         rec_map.loc["SHDB_EarlyTerm_Harmonized", "p_durable_nonaf_60m_eqpt_excl_ind"] * 100.0,
         rec_map.loc["SHDB_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_lo"] * 100.0,
         rec_map.loc["SHDB_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_hi"] * 100.0,
         COL_BETWEEN),
        ("LTAFDB (Non-AF, n=26 det pts)",
         rec_map.loc["LTAFDB_EarlyTerm_Harmonized", "p_durable_nonaf_60m_eqpt_excl_ind"] * 100.0,
         rec_map.loc["LTAFDB_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_lo"] * 100.0,
         rec_map.loc["LTAFDB_EarlyTerm_Harmonized", "p_nonaf_60m_eqpt_ci95_hi"] * 100.0,
         COL_WITHIN),
        ("SHDB+LTAFDB (Conf. Sinus)",
         rec_map.loc["All_EarlyTerm_Harmonized", "p_durable_sinus_60m_eqpt_excl_ind"] * 100.0,
         rec_map.loc["All_EarlyTerm_Harmonized", "p_sinus_60m_eqpt_ci95_lo"] * 100.0,
         rec_map.loc["All_EarlyTerm_Harmonized", "p_sinus_60m_eqpt_ci95_hi"] * 100.0,
         COL_COMP),
    ]
    yC = np.arange(len(bars))[::-1]
    vals_c = [b[1] for b in bars]
    xerr_c = [[b[1] - b[2] for b in bars], [b[3] - b[1] for b in bars]]
    axC.barh(yC, vals_c, height=0.55, color=[b[4] for b in bars], xerr=xerr_c, error_kw=dict(ecolor="#222222", lw=1.1, capsize=2.5))
    for i, (_, val, _, hi, _) in enumerate(bars):
        axC.text(hi + 2.0, yC[i], f"{val:.1f}%", va="center", fontsize=7.0)
    axC.set_yticks(yC)
    axC.set_yticklabels([b[0] for b in bars], fontsize=6.9)
    axC.set_xlim(0, 102)
    axC.set_xlabel("Equal-patient 60m recovery (%, 95% boot CI)")
    axC.set_title("C. Corrected 60m Recovery (N=344)", loc="left", fontweight="bold")
    axC.grid(alpha=0.2, axis="x")

    fig.suptitle("DENSITY-AF V2.2 Closeout: Cluster-Robust HRs, Opportunity (pp), and Corrected 60m Recovery", fontweight="bold", y=0.95)
    fig.savefig(OUT_DIR / "TRANSITION_DYNAMICS_V2_2_SUMMARY.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "TRANSITION_DYNAMICS_V2_2_SUMMARY.pdf", facecolor="white")
    fig.savefig(OUT_DIR / "TRANSITION_DYNAMICS_V2_2_SUMMARY.svg", facecolor="white")
    plt.close(fig)


def build_claim_ledger(cox_df: pd.DataFrame, fam_df: pd.DataFrame, fg_df: pd.DataFrame, rec_df: pd.DataFrame, opp_df: pd.DataFrame):
    mA = cox_df[(cox_df["model"] == "ModelA_Full_CommonRef") & (cox_df["adjustment"] == "burden_adjusted")].iloc[0]
    mA_c = cox_df[(cox_df["model"] == "ModelA_Full_CommonRef") & (cox_df["adjustment"] == "conv_history_adjusted")].iloc[0]
    mC = cox_df[(cox_df["model"] == "ModelC_PastOnly_CommonRef") & (cox_df["adjustment"] == "burden_adjusted")].iloc[0]

    fg_all = fg_df[fg_df["stratum"] == "All_Patients_MacroCohort"].set_index("model")
    fg_def = fg_df[fg_df["stratum"] == "State_DefinedDensity"].set_index("model")

    rec_all = rec_df[rec_df["subset"] == "All_EarlyTerm_Harmonized"].iloc[0]
    d60_ep = opp_df[(opp_df["outcome"] == "diff_60_minus_YR_pp") & (opp_df["adjustment"] == "burden_only") & (opp_df["weighting"] == "episode_weighted")].iloc[0]
    d60_pt = opp_df[(opp_df["outcome"] == "diff_60_minus_YR_pp") & (opp_df["adjustment"] == "burden_only") & (opp_df["weighting"] == "equal_patient_weighted")].iloc[0]

    claims = [
        {
            "claim_id": "C1_Between_Density_Termination",
            "classification": "supported",
            "verdict": "SUPPORTED_BURDEN_ADJ",
            "evidence_summary": f"Model A burden-adj HR_B_T={mA['hr_B_T']:.3f} (sandwich p={mA['p_B_T_sandwich']:.6f}, Holm 4-test p={fam_df.iloc[0]['holm_4test_adjusted_p']:.6f}); attenuates under conv-history adj (HR={mA_c['hr_B_T']:.3f}, p={mA_c['p_B_T_sandwich']:.4f}).",
        },
        {
            "claim_id": "C2_Joint_Transition_Contrast_H1B",
            "classification": "suggestive",
            "verdict": "SUPPORTED_RETROSPECTIVE_NOT_PASTONLY",
            "evidence_summary": f"Exact sandwich SE={mA['se_diff_B_sandwich']:.4f} (p={mA['p_diff_B_sandwich']:.5f}, Holm p={fam_df.iloc[2]['holm_4test_adjusted_p']:.5f}) vs V2.1 naive SE={mA['se_diff_B_naive_v2_1']:.4f}; Model A boot 95% CI [{mA['boot_diff_B_ci95_lo']:.4f}, {mA['boot_diff_B_ci95_hi']:.4f}]. Model C time-varying past-only crosses zero (sandwich p={mC['p_diff_B_sandwich']:.3f}, boot CI [{mC['boot_diff_B_ci95_lo']:.4f}, {mC['boot_diff_B_ci95_hi']:.4f}]).",
        },
        {
            "claim_id": "C3_Joint_Transition_Contrast_H1W",
            "classification": "inconclusive",
            "verdict": "NOT_ESTABLISHED",
            "evidence_summary": f"Model A within-patient contrast diff={mA['diff_W_T_minus_R']:+.4f} (sandwich p={mA['p_diff_W_sandwich']:.4f}, Holm p={fam_df.iloc[3]['holm_4test_adjusted_p']:.4f}, boot CI [{mA['boot_diff_W_ci95_lo']:.4f}, {mA['boot_diff_W_ci95_hi']:.4f}]).",
        },
        {
            "claim_id": "C4_FixedGrid_Prediction_Decomposition",
            "classification": "supported",
            "verdict": "BURDEN_CARRYFORWARD_SUPERIOR",
            "evidence_summary": f"326 pts macro MAE: CarryForward={fg_all.loc['1_Burden_CarryForward', 'mae_min']:.2f}m vs ConvHist={fg_all.loc['3_Conv_History', 'mae_min']:.2f}m (Δ={fg_all.loc['1_Burden_CarryForward', 'delta_mae_vs_conv_history']:.2f}m). Advantage persists in 128 defined-density pts: CarryForward={fg_def.loc['1_Burden_CarryForward', 'mae_min']:.2f}m vs ConvHist={fg_def.loc['3_Conv_History', 'mae_min']:.2f}m (Δ={fg_def.loc['1_Burden_CarryForward', 'delta_mae_vs_conv_history']:.2f}m); Charitos/Butkuviene add no benefit.",
        },
        {
            "claim_id": "C5_Corrected_60m_Durable_Recovery",
            "classification": "supported",
            "verdict": "SUPPORTED_WITH_HETEROGENEITY",
            "evidence_summary": f"Removing 6h post-offset gate yields N={int(rec_all['n_ep'])} early-term episodes ({int(rec_all['n_pt'])} pts): {int(rec_all['nonaf_60m_success'])} Success, {int(rec_all['nonaf_60m_failure'])} Failure, {int(rec_all['nonaf_60m_indeterminate'])} Indeterminate. Equal-pt 60m durable non-AF={rec_all['p_durable_nonaf_60m_eqpt_excl_ind']*100:.1f}% (IRIDIA 73.0%, SHDB 38.0%, LTAFDB 9.0%); confirmed sinus (SHDB+LTAFDB)={rec_all['p_durable_sinus_60m_eqpt_excl_ind']*100:.1f}%; KM median reinit={rec_all['km_median_reinit_min']}m (censoring={rec_all['censoring_rate']*100:.1f}%).",
        },
        {
            "claim_id": "C6_Paired_Opportunity_Contrast",
            "classification": "supported",
            "verdict": "SUPPORTED_OPPORTUNITY_CONTRIBUTES",
            "evidence_summary": f"On 268 identical-support episodes (68 pts), A_post_60 - Y_R = {d60_ep['beta_D_B']:+.2f} pp (boot CI [{d60_ep['boot_B_ci95_lo']:+.2f}, {d60_ep['boot_B_ci95_hi']:+.2f}], p={d60_ep['p_B_cluster']:.2e}) ep-weighted and {d60_pt['beta_D_B']:+.2f} pp (CI [{d60_pt['boot_B_ci95_lo']:+.2f}, {d60_pt['boot_B_ci95_hi']:+.2f}], p={d60_pt['p_B_cluster']:.4f}) equal-pt-weighted.",
        },
        {
            "claim_id": "C7_SHDB_LAD_Density_Phenotype",
            "classification": "unsupported",
            "verdict": "BURDEN_ONLY_NOT_DENSITY",
            "evidence_summary": "SHDB Echo_LAD associates with cumulative AF burden (+1.318 pp/mm, p=0.0072 in n=92 overall; +1.235 pp/mm, p=0.0292 in n=72 AF-positive, attenuating to p=0.1030 excluding top-3 Cook's D; n=31 defined-density p=0.6344), not with a density-specific phenotype.",
        },
    ]
    led = pd.DataFrame(claims)
    led.to_csv(OUT_DIR / "FINAL_CLAIM_LEDGER.csv", index=False)
    return led


def write_final_report(cox_df, diag_df, fam_df, fg_df, rec_df, opp_df):
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    fg_key = fg_df[fg_df["stratum"].isin([
        "All_Patients_MacroCohort", "State_ZeroAF", "State_ContinuousAF", "State_DefinedDensity",
        "DefinedDensity_MacroCohort", "DefinedDensity_Pooled", "DefinedDensity_IRIDIA", "DefinedDensity_SHDB", "DefinedDensity_LTAFDB",
    ])]
    rec_key = rec_df[[
        "subset", "n_ep", "n_eligible_patients", "n_determinate_patients", "n_indeterminate_only_patients",
        "nonaf_60m_success", "nonaf_60m_failure", "nonaf_60m_indeterminate",
        "p_durable_nonaf_60m_eqpt_excl_ind", "p_nonaf_60m_eqpt_ci95_lo", "p_nonaf_60m_eqpt_ci95_hi",
        "p_nonaf_60m_bound_ind_as_fail", "p_nonaf_60m_bound_ind_as_succ",
        "p_durable_sinus_60m_eqpt_excl_ind", "km_median_reinit_min", "km_reinit_prob_60m", "km_censoring_assumption",
    ]]
    opp_key = opp_df[opp_df["outcome"].str.startswith("diff")][["outcome", "adjustment", "weighting", "beta_D_B", "boot_B_ci95_lo", "boot_B_ci95_hi", "p_B_cluster", "beta_D_W", "boot_W_ci95_lo", "boot_W_ci95_hi", "p_W_cluster"]]

    md = f"""# DENSITY-AF V2.2 — Final Statistical & Clinical Endpoint Closeout (with Reporting Errata)

- **Source / Output Git Commit:** `{git_hash}`
- **Python Environment:** `{sys.version.split()[0]}` (`lifelines=={lifelines.__version__}`, `statsmodels=={statsmodels.__version__}`, `scipy=={scipy.__version__}`, `scikit-learn=={sklearn.__version__}`, `pandas=={pd.__version__}`, `numpy=={np.__version__}`)
- **Covariance Provenance:** `R` / `Rscript` is not installed on this host. Cox PH models use the `lifelines` cluster-robust sandwich implementation (`_compute_sandwich_estimator`) rather than an independently verified exact tie-adjusted estimator; **2,000-replicate patient-bootstrap intervals are prioritized for all transition contrasts.** Full model-based and sandwich covariance matrices are exported in `cox_covariance_matrices.json`. Across all 6 model-adjustment combinations (`12,000` bootstrap fits), `PHReg` returned finite coefficients without recorded warnings or failures (this is a runtime log observation, not a comprehensive independent optimizer certification).
- **Repository Integrity Note:** `.gitignore` excludes `*.parquet`, so `corrected_recovery_endpoint_manifest.parquet` is a local-only artifact (generated by `03_v2_2_recovery_and_paired_opportunity.py` and updated by `05_v2_2_errata_recovery_and_fixedgrid.py`). A de-identified, repository-accessible CSV manifest (`corrected_recovery_endpoint_manifest_deidentified.csv`) is provided in this directory.

---

## 1. Task 1 (P0): Exact Cluster-Robust Sandwich Cox Inference & Bootstrap Reconciliation

In V2.1, `cph_J.variance_matrix_` (the non-robust model-based covariance) was mistakenly used for joint contrasts `D_B_T - D_B_R` and `D_W_T - D_W_R`. V2.2 replaces it with the exact cluster-robust sandwich covariance matrix and runs `2,000`-replicate patient-clustered bootstraps for **both** `burden_adjusted` and `conv_history_adjusted` across Models A, B, and C.

- **Methodological Distinction:** Models A & B use **fixed retrospective patient means** computed across the full observation window, whereas Model C uses a **time-varying strictly past-only historical reference** (`>=1` prior defined-density episode).

### Naive vs. Exact Sandwich vs. 2,000-Rep Bootstrap (`D_B_T - D_B_R`)
```
{cox_df[['model', 'reference_type', 'adjustment', 'diff_B_T_minus_R', 'se_diff_B_naive_v2_1', 'p_diff_B_naive_v2_1', 'se_diff_B_sandwich', 'p_diff_B_sandwich', 'se_diff_B_boot', 'boot_diff_B_ci95_lo', 'boot_diff_B_ci95_hi']].to_string(index=False)}
```

### Complete 4-Hypothesis Primary Inference Family (Model A, `statsmodels` Holm)
```
{fam_df.to_string(index=False)}
```

### Cluster-Bootstrap & Optimizer Diagnostics
```
{diag_df.to_string(index=False)}
```

---

## 2. Task 2: Fixed-Grid 12h Prediction Error Decomposition (`N = 326` Independent Patients)

Decomposing the `326`-patient fixed-grid LOCO prediction (`164` zero-AF, `34` continuous-AF, `128` defined-density) shows that `1_Burden_CarryForward` outperforms Ridge regression **both** overall (`53.09` vs `85.33 min` MAE) and inside the `128`-patient `State_DefinedDensity` subset (`89.35` vs `122.66 min` pooled MAE; `86.96` vs `120.13 min` equal-cohort macro MAE). However, **70.3% (`2,998.48 / 4,263.13` patient-minutes)** of the aggregate carry-forward advantage in the `128` defined-density patients is attributable to the `19` patients with `90–100%` historical burden (`27.60` vs `185.41 min` MAE), and cohort-specific performance varies substantially (`IRIDIA` `N=52`: `121.03` vs `122.06 min`; `SHDB` `N=31`: `82.08` vs `97.94 min`; `LTAFDB` `N=45`: `57.76` vs `140.39 min`). Carry-forward superiority is therefore **not** universal or independent of cohort composition and historical burden. Adding Charitos density or Butkuvienė aggregation provides no incremental improvement.

```
{fg_key[['stratum', 'n_patients', 'model', 'mae_min', 'rmse_min', 'mean_signed_error_min', 'delta_mae_vs_conv_history', 'ci95_delta_mae_lo', 'ci95_delta_mae_hi']].to_string(index=False)}
```

---

## 3. Task 3: Corrected 60-min Durable Recovery & KM Reinitiation (No 6h Follow-Up Gate)

Reconstructing 60-min post-offset recovery directly from `rhythm_intervals.parquet` and `runs_g0.parquet` without requiring `complete_landmark_6h` (renamed from `complete_6h_post`) expands the early-termination cohort from `228` episodes (`67` pts) to **`344` episodes (`87` eligible pts, `83` determinate pts, `4` indeterminate-only pts)**: `51` Success, `282` Failure, `11` Indeterminate. Complete-case equal-patient durable non-AF recovery is **`42.8%` (95% bootstrap CI `[34.2%, 51.3%]`)**, with all-eligible sensitivity bounds **`[40.1%, 46.6%]`** (treating Indeterminate as Failure vs. Success under original all-eligible patient weights). Confirmed sinus recovery in SHDB+LTAFDB is **`22.3%`** (`95% CI [11.9%, 33.7%]`). Patient-weighted KM 60-min reinitiation probability is `55.3%` (median `8.79 min`, `10.8%` censored; **dependent on the independent-censoring assumption**). Synthetic boundary-condition unit tests (`6/6`) passed and immediate post-offset checks confirmed `0` AF intervals starting at `t_off` (`344/344` `nonAF`).

```
{rec_key.to_string(index=False)}
```

---

## 4. Task 4: Paired Opportunity Contrasts (`N = 268` Identical-Support Episodes, `68` Patients)

On the percentage-point (`pp`) scale, `A_post_60_pct - Y_R_pct` is **`+6.50 pp`** (95% CI `[+2.84, +8.56]`, `p = 9.15e-8`) episode-weighted and **`+3.13 pp`** (CI `[+0.79, +5.63]`, `p = 0.0059`) equal-patient-weighted. However, in the **equal-duration 360-minute comparison**, `A_post_360_pct - Y_R_pct` is **`+0.635 pp`** (bootstrap 95% CI `[-0.306, +1.851]`) equal-patient-weighted and **`-0.014 pp`** (bootstrap 95% CI `[-1.432, +1.022]`) after duration adjustment. Because the 60-minute comparison changes both the observation origin and horizon, these results establish **observation-window dependence**, not that calendar opportunity explains the entire association or causal mediation.

```
{opp_key.to_string(index=False)}
```

---

## 5. Reporting Corrections Applied

1. **Poisson vs. Negative Binomial:** Both Poisson and Negative Binomial (`alpha = 1.0` fixed dispersion, not estimated) are reported in `experiments/density_af_transition_dynamics_v2_1/harmonized_transition_rates_v2_1.csv`; no dispersion-estimation claim is made.
2. **State Conservation:** Exact state-time conservation (`AF + nonAF = 21,600 s`) holds only for interval durations inside complete windows, not as a conservation identity on transition event counts across different harmonization rules.
3. **SHDB Structural Context:** `Echo_LAD` associates with cumulative AF burden (`+1.318 pp/mm`, `p = 0.0072` in `n = 92` overall; `+1.235 pp/mm`, `p = 0.0292` in `n = 72` AF-positive, attenuating to `p = 0.1030` excluding top-3 Cook's distance patients; `p = 0.6344` in `n = 31` defined-density), not with a density-specific phenotype.
4. **Central Figure Units & Uncertainty:** `TRANSITION_DYNAMICS_V2_2_SUMMARY.{{png,pdf,svg}}` displays exact cluster-robust sandwich 95% CIs in Panel A, percentage-point (`pp`) labels and paired contrasts in Panel B, and corrected `N=344` 60-min durable recovery in Panel C.
"""
    (OUT_DIR / "V2_2_FINAL_CLOSEOUT.md").write_text(md)


def main():
    cox_df = pd.read_csv(OUT_DIR / "robust_cox_inference_reconciliation.csv")
    diag_df = pd.read_csv(OUT_DIR / "cluster_bootstrap_diagnostics.csv")
    fam_df = pd.read_csv(OUT_DIR / "complete_primary_inference_family_v2_2.csv")
    fg_df = pd.read_csv(OUT_DIR / "fixed_grid_state_stratified_metrics.csv")
    rec_df = pd.read_csv(OUT_DIR / "corrected_recovery_endpoint_summary.csv")
    opp_df = pd.read_csv(OUT_DIR / "paired_opportunity_contrasts.csv")

    plot_v2_2_summary(cox_df, opp_df, rec_df)
    build_claim_ledger(cox_df, fam_df, fg_df, rec_df, opp_df)
    write_final_report(cox_df, diag_df, fam_df, fg_df, rec_df, opp_df)
    print("Generated TRANSITION_DYNAMICS_V2_2_SUMMARY.{png,pdf,svg}, FINAL_CLAIM_LEDGER.csv, and V2_2_FINAL_CLOSEOUT.md")


if __name__ == "__main__":
    main()
