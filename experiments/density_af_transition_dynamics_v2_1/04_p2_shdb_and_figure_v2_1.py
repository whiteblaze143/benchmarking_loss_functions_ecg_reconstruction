#!/home/mithunmanivannan/.venv/bin/python3
"""
V2.1 P2: Row-Preserving SHDB Clinical-Context Corrections (with Influential-Patient
Sensitivity) & Publication-Quality 3-Panel Summary Figure.
Outputs in experiments/density_af_transition_dynamics_v2_1/:
  - shdb_clinical_context_v2_1.csv
  - TRANSITION_DYNAMICS_V2_1_SUMMARY.{png,pdf,svg}
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_1"
SHDB_META = Path("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv")

COL_BETWEEN = "#2166AC"
COL_WITHIN = "#C56C29"
COL_BAYES = "#147D73"
COL_COMP = "#7B818A"


def run_shdb_v2_1():
    print("--- Running P2 SHDB Row-Preserving Clinical Context ---")
    sh = pd.read_csv(SHDB_META)
    sh = sh[sh["Annotated"].astype(bool)].copy()
    sh["record"] = sh["Data_ID"].astype(int).astype(str).str.zfill(3)
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    sh_ri = ri[ri["cohort"] == "SHDB"]
    sh_runs = runs_g0[runs_g0["cohort"] == "SHDB"]
    def_pts = set(exp_df.loc[(exp_df["cohort"] == "SHDB") & exp_df["w6h_density"].notna(), "record"].unique())

    rec_rows = []
    for rec, g in sh_ri.groupby("record"):
        af_h = float(g.loc[g["rhythm"] == "AF", "dur_sec"].sum()) / 3600.0
        na_h = float(g.loc[g["rhythm"] == "nonAF", "dur_sec"].sum()) / 3600.0
        gr = sh_runs[sh_runs["record"] == rec]
        n_init = int((~gr["boundary_censored_start"]).sum())
        n_term = int((~gr["boundary_censored_end"]).sum())
        rec_rows.append({
            "record": rec, "af_h": af_h, "nonaf_h": na_h,
            "af_burden_pct": 100.0 * af_h / max(1e-6, af_h + na_h),
            "init_rate_per_h": (n_init / na_h) if na_h > 0.1 else np.nan,
            "term_rate_per_h": (n_term / af_h) if af_h > 0.1 else np.nan,
            "has_def_density": rec in def_pts,
        })
    merged = sh.merge(pd.DataFrame(rec_rows), on="record", how="inner")
    # Row-preserving deterministic patient selection
    pt_df = merged.sort_values(["Subject_ID", "Data_ID"]).drop_duplicates(subset=["Subject_ID"], keep="first").reset_index(drop=True)
    pt_df["male"] = (pt_df["Sex"] == "M").astype(float)

    pops = [
        ("1_Overall_Structural", pt_df),
        ("2_AF_Positive", pt_df[pt_df["af_h"] > 0]),
        ("3_Defined_Density_Subset", pt_df[pt_df["has_def_density"]]),
        ("4_Transition_Rate_Eligible", pt_df[pt_df["term_rate_per_h"].notna() & pt_df["init_rate_per_h"].notna()]),
    ]
    rows = []
    for p_nm, sub in pops:
        s = sub[["Age_at_Holter", "male", "Echo_LAD", "af_burden_pct"]].dropna().copy().reset_index(drop=True)
        if len(s) < 10:
            continue
        X = sm.add_constant(s[["Age_at_Holter", "male", "Echo_LAD"]].values)
        fit = sm.OLS(s["af_burden_pct"].values, X).fit(cov_type="HC3")
        cooks_d = fit.get_influence().cooks_distance[0]
        top3 = np.argsort(cooks_d)[-3:]
        s_notop3 = s.drop(index=top3).reset_index(drop=True)
        fit_nt = sm.OLS(s_notop3["af_burden_pct"].values, sm.add_constant(s_notop3[["Age_at_Holter", "male", "Echo_LAD"]].values)).fit(cov_type="HC3")
        ci_lo, ci_hi = fit.params[3] - 1.96 * fit.bse[3], fit.params[3] + 1.96 * fit.bse[3]
        rows.append({
            "population": p_nm, "n_patients": len(s),
            "lad_beta_pp_per_mm": float(fit.params[3]), "ci95_lo": float(ci_lo), "ci95_hi": float(ci_hi),
            "p_value": float(fit.pvalues[3]),
            "lad_beta_excl_top3_cooks": float(fit_nt.params[3]), "p_excl_top3_cooks": float(fit_nt.pvalues[3]),
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "shdb_clinical_context_v2_1.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def plot_summary_figure():
    print("\n--- Generating V2.1 3-Panel Summary Figure ---")
    t_res = pd.read_csv(OUT_DIR / "transition_common_reference_results.csv")
    opp = pd.read_csv(OUT_DIR / "identical_support_opportunity_results.csv")
    disc = pd.read_csv(OUT_DIR / "endpoint_discordance_v2_1.csv")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(11.5, 4.1))
    gs = GridSpec(1, 3, width_ratios=[0.35, 0.33, 0.32], wspace=0.40, left=0.10, right=0.98, top=0.83, bottom=0.18)

    # Panel A: Common-reference transition-specific HR_B (Termination vs Reinitiation)
    axA = fig.add_subplot(gs[0, 0])
    sub_t = t_res[t_res["adjustment"] == "burden_adjusted"].copy()
    labels_A = ["Model A\n(Full 449T/425R)", "Model B\n(Matched 425)", "Model C\n(Past-only 388/370)"]
    yA = np.arange(len(sub_t))[::-1]
    axA.axvline(1.0, color="#92989E", ls="--", lw=1.0)
    for i, (_, r) in enumerate(sub_t.iterrows()):
        yi = yA[i]
        axA.scatter(r["hr_B_T"], yi + 0.14, color=COL_BETWEEN, marker="s", s=45, label="Termination (T)" if i == 0 else "")
        axA.scatter(r["hr_B_R"], yi - 0.14, color=COL_WITHIN, marker="o", s=45, label="Reinitiation (R)" if i == 0 else "")
        axA.text(r["hr_B_T"], yi + 0.24, f"{r['hr_B_T']:.3f}", ha="center", fontsize=7.0, color=COL_BETWEEN)
        axA.text(r["hr_B_R"], yi - 0.30, f"{r['hr_B_R']:.3f}", ha="center", fontsize=7.0, color=COL_WITHIN)
    axA.set_xscale("log")
    axA.set_xlim(0.70, 1.25)
    axA.set_yticks(yA)
    axA.set_yticklabels(labels_A, fontsize=7.5)
    axA.set_xlabel("Between-patient HR per +0.10 density")
    axA.set_title("A. Common-Ref Transition HRs", loc="left", fontweight="bold")
    axA.legend(frameon=False, loc="lower left", fontsize=7.2)
    axA.grid(alpha=0.2, axis="x")

    # Panel B: Identical-support recurrence opportunity (N=268, 68 pts)
    axB = fig.add_subplot(gs[0, 1])
    opp_b = opp[(opp["adjustment"] == "burden_only") & (opp["outcome"].isin(["Y_R_pct", "A_post_60_pct", "A_post_360_pct"]))].copy()
    yB = np.arange(len(opp_b))[::-1]
    axB.axvline(0.0, color="#92989E", ls="--", lw=1.0)
    for i, (_, r) in enumerate(opp_b.iterrows()):
        yi = yB[i]
        axB.errorbar(r["beta_D_B"], yi, xerr=1.96 * r["se_B"], fmt="s", color=COL_BETWEEN, capsize=3, ms=5)
        axB.text(r["beta_D_B"], yi + 0.22, f"{r['beta_D_B']:+.2f}% (p={r['p_B']:.3f})", ha="center", fontsize=7.0, color=COL_BETWEEN)
    axB.set_ylim(-0.45, 2.55)
    axB.set_yticks(yB)
    axB.set_yticklabels(["6h Landmark\nRecurrent % (Y_R)", "Fixed 60m\nPost-Offset %", "Fixed 360m\nPost-Offset %"], fontsize=7.5)
    axB.set_xlabel("Between-patient Δ AF occupancy (%) per +0.10 density")
    axB.set_title("B. Identical-Support Opportunity (N=268)", loc="left", fontweight="bold")
    axB.grid(alpha=0.2, axis="x")

    # Panel C: Early-termination discordance (P(>=50% 6h AF | term <= 1h))
    axC = fig.add_subplot(gs[0, 2])
    lbl_map = {
        "EarlyTerm_EpisodeWeighted": "Episode-weighted (228)",
        "EarlyTerm_EqualPatient_Principal": "Equal-patient (67 pts)",
        "EarlyTerm_OnePerPatient": "1 earliest/pt (67)",
        "EarlyTerm_NonOverlapping_P4": "Non-overlap P4 (66)",
        "EarlyTerm_ExclLTAFDB_EqPt": "Excl. LTAFDB (44 pts)",
    }
    order_c = ["EarlyTerm_EpisodeWeighted", "EarlyTerm_EqualPatient_Principal", "EarlyTerm_OnePerPatient", "EarlyTerm_NonOverlapping_P4", "EarlyTerm_ExclLTAFDB_EqPt"]
    sel = disc.set_index("estimand").loc[order_c].reset_index()
    yC = np.arange(len(sel))[::-1]
    axC.barh(yC, sel["p_50pct"] * 100.0, height=0.55, color=[COL_COMP, COL_BAYES, COL_BAYES, COL_BAYES, COL_WITHIN])
    for i, (_, r) in enumerate(sel.iterrows()):
        axC.text(r["p_50pct"] * 100.0 + 1.5, yC[i], f"{r['p_50pct']*100:.1f}%", va="center", fontsize=7.3)
    axC.set_yticks(yC)
    axC.set_yticklabels([lbl_map[e] for e in sel["estimand"]], fontsize=7.2)
    axC.set_xlim(0, 80)
    axC.set_xlabel("% with >=50% AF in next 6h after <=1h term.")
    axC.set_title("C. Early-Termination Discordance", loc="left", fontweight="bold")
    axC.grid(alpha=0.2, axis="x")

    fig.suptitle("DENSITY-AF Transition Dynamics V2.1: Common-Reference HRs, Opportunity, and Discordance", fontweight="bold", y=0.95)
    fig.savefig(OUT_DIR / "TRANSITION_DYNAMICS_V2_1_SUMMARY.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "TRANSITION_DYNAMICS_V2_1_SUMMARY.pdf", facecolor="white")
    fig.savefig(OUT_DIR / "TRANSITION_DYNAMICS_V2_1_SUMMARY.svg", facecolor="white")
    plt.close(fig)
    print("Saved TRANSITION_DYNAMICS_V2_1_SUMMARY.{png,pdf,svg}")


def main():
    run_shdb_v2_1()
    plot_summary_figure()


if __name__ == "__main__":
    main()
