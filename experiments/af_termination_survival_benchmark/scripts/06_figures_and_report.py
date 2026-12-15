#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 5:
Publication Figures (Figures 1-7 in SVG, PDF, 600-dpi PNG) and
18-Section Master Scientific Report (reports/AF_TERMINATION_SURVIVAL_MASTER_REPORT.md).
"""
import subprocess
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "experiments/af_termination_survival_benchmark"
RES = BENCH / "results"
FIG = BENCH / "figures"
REP = BENCH / "reports"
FIG.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)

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

C_BLUE = "#2166AC"
C_ORG = "#C56C29"
C_TEAL = "#147D73"
C_GRAY = "#7B818A"
C_PURP = "#6A3D9A"


def save_fig(fig, name: str):
    fig.savefig(FIG / f"{name}.png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG / f"{name}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_figures(flow, cox, mund, prosp, macro, spfn, boot_ci, pers, coh_p, cal):
    # Figure 1: Study Design & Inclusion Flow
    fig = plt.figure(figsize=(12.2, 3.8))
    gs = GridSpec(1, 3, wspace=0.45, left=0.14, right=0.98, top=0.84, bottom=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.broken_barh([(0, 120), (140, 60)], (1.6, 0.35), facecolors=C_BLUE)
    ax1.broken_barh([(0, 45), (75, 45), (150, 45), (225, 45)], (0.8, 0.35), facecolors=C_ORG)
    ax1.set_yticks([0.97, 1.77])
    ax1.set_yticklabels(["Dispersed (Low D)", "Consolidated (High D)"])
    ax1.set_xlim(0, 360)
    ax1.set_xlabel("Time in 6h History Window (min)")
    ax1.set_title("A. Equal Burden, Different Density", loc="left", fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh([2, 1, 0], [360, 6, 60], color=[C_GRAY, C_ORG, C_TEAL], height=0.5)
    ax2.set_yticks([2, 1, 0])
    ax2.set_yticklabels(["6h Pre-Onset\nHistory", "6m Landmark\nEntry", "60m Prediction\nHorizon"])
    ax2.set_xlabel("Duration (minutes)")
    ax2.set_title("B. Landmark Survival Design", loc="left", fontweight="bold")

    ax3 = fig.add_subplot(gs[0, 2])
    y_f = np.arange(len(flow))[::-1]
    ax3.barh(y_f, flow["n_episodes"], color=C_BLUE, height=0.55)
    for i, r in flow.iterrows():
        ax3.text(r["n_episodes"] + 120, y_f[i], f"{int(r['n_episodes'])} ({int(r['n_patients'])} pts)", va="center", fontsize=7.5)
    ax3.set_yticks(y_f)
    ax3.set_yticklabels(flow["stage"].str.replace("_", " "), fontsize=7.0)
    ax3.set_xlim(0, 11500)
    ax3.set_xlabel("Episode Count (Patients)")
    ax3.set_title("C. Episode Inclusion Flow", loc="left", fontweight="bold")
    save_fig(fig, "Fig1_Study_Design_and_Flow")

    # Figure 2: AF Density Association Forest Plot (Full Post-Landmark Follow-Up Estimand)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    f_rows = [
        ("S01 Pooled (Burden adj, n=452)", float(cox.loc[cox["specification"] == "S01_Burden_Plus_Density", "hr_or_tr"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Plus_Density", "ci95_lo"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Plus_Density", "ci95_hi"].iloc[0]), C_BLUE),
        ("S01 Pooled (ConvHist adj, n=452)", float(cox.loc[cox["specification"] == "S01_Burden_Density_ConvHistory", "hr_or_tr"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Density_ConvHistory", "ci95_lo"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Density_ConvHistory", "ci95_hi"].iloc[0]), C_GRAY),
        ("S02 Between-patient (Burden adj)", float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "hr_between"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_between_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_between_hi"].iloc[0]), C_BLUE),
        ("S02 Between-patient (ConvHist adj)", float(mund.loc[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "hr_between"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "ci95_between_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "ci95_between_hi"].iloc[0]), C_GRAY),
        ("S02 Within-patient (Full, n=452)", float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "hr_within"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_within_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_within_hi"].iloc[0]), C_ORG),
        ("S02 Within-patient (Excl LTAFDB, n=198)", float(mund.loc[mund["specification"] == "Excl_LTAFDB_BurdenAdj", "hr_within"].iloc[0]), float(mund.loc[mund["specification"] == "Excl_LTAFDB_BurdenAdj", "ci95_within_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Excl_LTAFDB_BurdenAdj", "ci95_within_hi"].iloc[0]), C_GRAY),
        ("S03 Prospective Past-Only Within (n=343)", float(prosp.loc[prosp["specification"] == "Prospective_PastOnly_Within", "hr_or_tr"].iloc[0]), float(prosp.loc[prosp["specification"] == "Prospective_PastOnly_Within", "ci95_lo"].iloc[0]), float(prosp.loc[prosp["specification"] == "Prospective_PastOnly_Within", "ci95_hi"].iloc[0]), C_ORG),
    ]
    y2 = np.arange(len(f_rows))[::-1]
    ax.axvline(1.0, ls="--", color="#999999", lw=1.0)
    for i, (lbl, hr, lo, hi, col) in enumerate(f_rows):
        ax.errorbar(hr, y2[i], xerr=[[hr - lo], [hi - hr]], fmt="s", color=col, capsize=3, ms=5.5)
        ax.text(hi + 0.015, y2[i], f"{hr:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=7.3)
    ax.set_yticks(y2)
    ax.set_yticklabels([r[0] for r in f_rows], fontsize=8.0)
    ax.set_xlim(0.70, 1.46)
    ax.set_xlabel("Termination Hazard Ratio per +0.10 AF Density (Observed Post-Landmark Follow-Up, 95% CI)")
    ax.set_title("AF Density Associations Across Estimands (Full Post-Landmark Follow-Up; n=452, 106 pts)", fontweight="bold", fontsize=9.0)
    fig.tight_layout()
    save_fig(fig, "Fig2_Density_Termination_Associations")

    # Figure 3: Incremental Prognostic Value across Arms A1-A6 (incl. M17_LogisticHazard & M23_SurvivalPFN)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    loco_m = pd.concat([
        macro[macro["validation"] == "LOCO"][["model", "arm", "macro_auroc_60m"]],
        spfn[spfn["validation"] == "LOCO"][["model", "arm", "macro_auroc_60m"]],
    ])
    sel_models = ["M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard", "M23_SurvivalPFN"]
    sel_colors = [C_GRAY, C_BLUE, C_ORG, C_PURP, C_TEAL]
    arms_show = ["A1_Burden", "A2_Burden_Density", "A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]
    x3 = np.arange(len(arms_show))
    for m_nm, col in zip(sel_models, sel_colors):
        sub = loco_m[(loco_m["model"] == m_nm) & (loco_m["arm"].isin(arms_show))].set_index("arm").reindex(arms_show)
        ax.plot(x3, sub["macro_auroc_60m"].values, marker="o", label=m_nm, color=col, lw=1.7)
    ax.set_xticks(x3)
    ax.set_xticklabels(["A1\nBurden", "A2\n+Dens", "A3\nConvHist", "A4\n+Dens", "A5\n+Pers", "A6\n+Dens"], fontsize=8.0)
    ax.set_ylabel("LOCO Macro IPCW AUROC (60m Horizon)")
    ax.set_title("Incremental Prognostic Value Across Feature Arms (60m Horizon, LOCO Macro)", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "Fig3_Incremental_Prognostic_Value")

    # Figure 4: Survival Model Benchmark on Arm A5 with Patient-Clustered 95% CIs
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    m_a5 = loco_m[loco_m["arm"] == "A5_ConvHistory_Pers"].sort_values("macro_auroc_60m").reset_index(drop=True)
    ci_a5 = boot_ci[(boot_ci["validation"] == "LOCO") & (boot_ci["arm"] == "A5_ConvHistory_Pers")].set_index("model")
    y4 = np.arange(len(m_a5))
    ax.barh(y4, m_a5["macro_auroc_60m"].values, color=C_TEAL, height=0.55, alpha=0.88)
    for i, r in m_a5.iterrows():
        v = float(r["macro_auroc_60m"])
        m_nm = r["model"]
        if m_nm in ci_a5.index:
            lo = float(ci_a5.loc[m_nm, "ci95_macro_auroc_lo"])
            hi = float(ci_a5.loc[m_nm, "ci95_macro_auroc_hi"])
            ax.errorbar(v, y4[i], xerr=[[v - lo], [hi - v]], fmt="none", ecolor="#111111", capsize=2.5, lw=1.1)
            ax.text(hi + 0.005, y4[i], f"{v:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=7.2)
        else:
            ax.text(v + 0.005, y4[i], f"{v:.3f}", va="center", fontsize=7.2)
    ax.set_yticks(y4)
    ax.set_yticklabels(m_a5["model"].values, fontsize=7.8)
    ax.set_xlim(0.45, 0.87)
    ax.set_xlabel("LOCO Equal-Cohort Macro IPCW AUROC (Arm A5, 60m Horizon, 95% Patient Bootstrap CI)")
    ax.set_title("Survival Model Family Benchmark (Personalized History Arm A5)", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "Fig4_Survival_Model_Benchmark")

    # Figure 5: Sequential Personalization by Prior Resolved Episodes (incl. M17 & M23)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    strata_order = ["0_prior", "1_prior", "2_prior", "3_to_5_prior", "gt5_prior"]
    x5 = np.arange(len(strata_order))
    plot_specs_5 = [
        ("M03_DiscreteLogit__A3_ConvHistory", C_GRAY, "--"),
        ("M03_DiscreteLogit__A5_ConvHistory_Pers", C_BLUE, "-"),
        ("M17_LogisticHazard__A3_ConvHistory", "#B39DDB", "--"),
        ("M17_LogisticHazard__A5_ConvHistory_Pers", C_PURP, "-"),
        ("M23_SurvivalPFN__A5_ConvHistory_Pers", C_TEAL, "-"),
    ]
    for m_lbl, col, ls in plot_specs_5:
        sub = pers[pers["model"] == m_lbl].set_index("prior_resolved_stratum").reindex(strata_order)
        if not sub["brier_60m"].isna().all():
            ax.plot(x5, sub["brier_60m"].values, marker="s", ls=ls, label=m_lbl, color=col, lw=1.6)
    ax.set_xticks(x5)
    ax.set_xticklabels(["0 prior\n(216/201)", "1 prior\n(87/85)", "2 prior\n(52/51)", "3–5 prior\n(96/41)", ">5 prior\n(167/18)"])
    ax.set_ylabel("IPCW Brier Score (60m, lower is better)")
    ax.set_title("Sequential Personalization Performance by Prior Resolved Episodes", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.3, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "Fig5_Sequential_Personalization")

    # Figure 6: External Transportability (Per-cohort LOCO AUROC incl. M17 & M23)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sel6 = ["M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard", "M23_SurvivalPFN"]
    cols6 = [C_GRAY, C_BLUE, C_ORG, C_PURP, C_TEAL]
    c_sub = coh_p[(coh_p["validation"] == "LOCO") & (coh_p["arm"] == "A5_ConvHistory_Pers") & (coh_p["model"].isin(sel6))]
    cohs = ["IRIDIA", "SHDB", "LTAFDB"]
    x6 = np.arange(len(cohs))
    w = 0.15
    for j, (m_nm, col) in enumerate(zip(sel6, cols6)):
        vals = [float(c_sub[(c_sub["model"] == m_nm) & (c_sub["cohort"] == c)]["auroc_60m"].iloc[0]) for c in cohs]
        ax.bar(x6 + (j - 2.0) * w, vals, width=w, label=m_nm, color=col)
    ax.set_xticks(x6)
    ax.set_xticklabels(cohs)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("LOCO IPCW AUROC (60m Horizon)")
    ax.set_title("External Transportability Across Held-Out Cohorts (Arm A5)", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    save_fig(fig, "Fig6_External_Transportability")

    # Figure 7: Two-Panel Calibration Summary (Prob Diff & Logit Intercept vs Slope)
    fig, (ax7a, ax7b) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    cal_loco = cal[(cal["validation"] == "LOCO") & (cal["arm"].isin(["A1_Burden", "A3_ConvHistory", "A5_ConvHistory_Pers"]))]
    for ax_c, y_col, y_lbl, ttl in [
        (ax7a, "cal_in_the_large_prob_diff", "Calibration-in-the-Large Prob Diff (Obs - Pred)", "A. Probability Calibration-in-the-Large (Ideal = 0.0)"),
        (ax7b, "cal_logit_intercept", "Logistic Calibration Intercept (Log-Odds)", "B. Logistic Calibration Intercept (Ideal = 0.0)"),
    ]:
        ax_c.axhline(0.0, ls="--", color="#999999", lw=1.0)
        ax_c.axvline(1.0, ls=":", color="#999999", lw=1.0)
        for arm_nm, col in zip(["A1_Burden", "A3_ConvHistory", "A5_ConvHistory_Pers"], [C_GRAY, C_BLUE, C_TEAL]):
            sc = cal_loco[cal_loco["arm"] == arm_nm]
            ax_c.scatter(sc["cal_slope"], sc[y_col], label=arm_nm, color=col, s=50, alpha=0.85)
        # Highlight M17_LogisticHazard and M23_SurvivalPFN on A5
        for hl_m, mk, hc in [("M17_LogisticHazard", "^", C_PURP), ("M23_SurvivalPFN", "D", C_ORG)]:
            hs = cal_loco[(cal_loco["model"] == hl_m) & (cal_loco["arm"] == "A5_ConvHistory_Pers")]
            if len(hs) == 1:
                xv, yv = float(hs["cal_slope"].iloc[0]), float(hs[y_col].iloc[0])
                ax_c.scatter([xv], [yv], marker=mk, color=hc, s=80, edgecolor="black", lw=0.8, zorder=5, label=f"{hl_m} (A5)")
        ax_c.set_xlabel("Calibration Slope (Ideal = 1.0)")
        ax_c.set_ylabel(y_lbl)
        ax_c.set_title(ttl, fontweight="bold", fontsize=8.8)
        ax_c.grid(alpha=0.25)
    ax7a.legend(frameon=False, fontsize=7.2, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "Fig7_Clinical_Calibration")


def write_master_report(inv, flow, elig, cox, mund, prosp, atten, macro, coh_p, bench, spfn, spfn_ctx, boot_ci, contrasts, h2h, status_df, pers, hist_sup, ab_df, cal, eff, sens, favail):
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    spfn_loco = spfn[spfn["validation"] == "LOCO"].set_index("arm")
    spfn_5f = spfn[spfn["validation"] == "Patient_5Fold"].set_index("arm")
    spfn_a1 = spfn_loco.loc["A1_Burden"]
    spfn_a2 = spfn_loco.loc["A2_Burden_Density"]
    spfn_a3 = spfn_loco.loc["A3_ConvHistory"]
    spfn_a4 = spfn_loco.loc["A4_ConvHistory_Density"]
    spfn_a5 = spfn_loco.loc["A5_ConvHistory_Pers"]
    spfn_a6 = spfn_loco.loc["A6_Pers_Density"]
    spfn_a8 = spfn_loco.loc["A8_Pers_VentECG"]

    mac_loco = macro[macro["validation"] == "LOCO"].set_index(["model", "arm"])
    mac_5f = macro[macro["validation"] == "Patient_5Fold"].set_index(["model", "arm"])

    m17_a3 = mac_loco.loc[("M17_LogisticHazard", "A3_ConvHistory")]
    m17_a4 = mac_loco.loc[("M17_LogisticHazard", "A4_ConvHistory_Density")]
    m17_a5 = mac_loco.loc[("M17_LogisticHazard", "A5_ConvHistory_Pers")]
    m17_a6 = mac_loco.loc[("M17_LogisticHazard", "A6_Pers_Density")]
    m17_a8 = mac_loco.loc[("M17_LogisticHazard", "A8_Pers_VentECG")]
    m17_5f_a5 = mac_5f.loc[("M17_LogisticHazard", "A5_ConvHistory_Pers")]

    m03_a3 = mac_loco.loc[("M03_DiscreteLogit", "A3_ConvHistory")]
    m03_a4 = mac_loco.loc[("M03_DiscreteLogit", "A4_ConvHistory_Density")]
    m03_a5 = mac_loco.loc[("M03_DiscreteLogit", "A5_ConvHistory_Pers")]
    m03_a6 = mac_loco.loc[("M03_DiscreteLogit", "A6_Pers_Density")]

    m04_a3 = mac_loco.loc[("M04_Cloglog", "A3_ConvHistory")]
    m04_a5 = mac_loco.loc[("M04_Cloglog", "A5_ConvHistory_Pers")]

    m14_a1 = mac_loco.loc[("M14_LightGBM_Discrete", "A1_Burden")]
    m14_a2 = mac_loco.loc[("M14_LightGBM_Discrete", "A2_Burden_Density")]
    m14_a3 = mac_loco.loc[("M14_LightGBM_Discrete", "A3_ConvHistory")]
    m14_a4 = mac_loco.loc[("M14_LightGBM_Discrete", "A4_ConvHistory_Density")]
    m14_a5 = mac_loco.loc[("M14_LightGBM_Discrete", "A5_ConvHistory_Pers")]
    m14_a6 = mac_loco.loc[("M14_LightGBM_Discrete", "A6_Pers_Density")]
    m14_a8 = mac_loco.loc[("M14_LightGBM_Discrete", "A8_Pers_VentECG")]

    m01_a3 = mac_loco.loc[("M01_CoxPH", "A3_ConvHistory")]
    m01_a4 = mac_loco.loc[("M01_CoxPH", "A4_ConvHistory_Density")]
    m01_a5 = mac_loco.loc[("M01_CoxPH", "A5_ConvHistory_Pers")]
    m01_a6 = mac_loco.loc[("M01_CoxPH", "A6_Pers_Density")]

    m02_a5 = mac_loco.loc[("M02_ElasticNet_Cox", "A5_ConvHistory_Pers")]
    m02_a8 = mac_loco.loc[("M02_ElasticNet_Cox", "A8_Pers_VentECG")]
    m16_a3 = mac_loco.loc[("M16_DeepSurv", "A3_ConvHistory")]
    m16_a4 = mac_loco.loc[("M16_DeepSurv", "A4_ConvHistory_Density")]
    m16_a5 = mac_loco.loc[("M16_DeepSurv", "A5_ConvHistory_Pers")]
    m16_a8 = mac_loco.loc[("M16_DeepSurv", "A8_Pers_VentECG")]

    # Paired bootstrap contrasts (LOCO macro)
    con_loco = contrasts[contrasts["validation"] == "LOCO"].set_index(["model", "contrast"])
    m17_c_pers = con_loco.loc[("M17_LogisticHazard", "C_minus_A_Personalization_Beyond_ConvHistory")]
    m23_c_pers = con_loco.loc[("M23_SurvivalPFN", "C_minus_A_Personalization_Beyond_ConvHistory")]
    m17_b_dens = con_loco.loc[("M17_LogisticHazard", "B_minus_A_Density_Beyond_ConvHistory")]
    m23_b_dens = con_loco.loc[("M23_SurvivalPFN", "B_minus_A_Density_Beyond_ConvHistory")]
    m17_d_dens = con_loco.loc[("M17_LogisticHazard", "D_minus_C_Density_Beyond_Personalization")]
    m23_d_dens = con_loco.loc[("M23_SurvivalPFN", "D_minus_C_Density_Beyond_Personalization")]

    h2h_loco = h2h[(h2h["validation"] == "LOCO") & (h2h["arm"] == "A5_ConvHistory_Pers")].set_index("contrast")
    h2h_23_17 = h2h_loco.loc["M23_SurvivalPFN_minus_M17_LogisticHazard"]

    cal_loco_a5 = cal[(cal["validation"] == "LOCO") & (cal["arm"] == "A5_ConvHistory_Pers")].set_index("model")
    m17_cal = cal_loco_a5.loc["M17_LogisticHazard"]
    m23_cal = cal_loco_a5.loc["M23_SurvivalPFN"]

    s01_da = cox[cox["specification"] == "S01_Density_Alone"].iloc[0]
    s01_bd = cox[cox["specification"] == "S01_Burden_Plus_Density"].iloc[0]
    s01_ch = cox[cox["specification"] == "S01_Burden_Density_ConvHistory"].iloc[0]
    m_full = mund[mund["specification"] == "Full_DefinedDensity_BurdenAdj"].iloc[0]
    m_ch = mund[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj"].iloc[0]
    m_nolt = mund[mund["specification"] == "Excl_LTAFDB_BurdenAdj"].iloc[0]
    prosp_w = prosp[prosp["specification"] == "Prospective_PastOnly_Within"].iloc[0]

    loco_a5 = pd.concat([
        macro[(macro["validation"] == "LOCO") & (macro["arm"] == "A5_ConvHistory_Pers")][["model", "macro_auroc_60m", "macro_brier_60m"]],
        spfn[(spfn["validation"] == "LOCO") & (spfn["arm"] == "A5_ConvHistory_Pers")][["model", "macro_auroc_60m", "macro_brier_60m"]],
    ]).sort_values("macro_auroc_60m", ascending=False)

    # Check dynamic HRS abstract body lengths
    abs_clinician = (
        f"Background: Atrial fibrillation (AF) density quantifies episode clustering beyond cumulative burden, "
        f"but whether it predicts episode termination beyond longitudinal episode history is unclear.\n"
        f"Objective: To test whether AF density adds prognostic value beyond episode history and whether patient-specific termination history improves prediction.\n"
        f"Methods: Across IRIDIA-AF, SHDB-AF, and LTAFDB (349 recordings, 329 patients), we analyzed 618 AF episodes surviving a 6-minute landmark "
        f"(452 with defined 6-hour pre-onset density, 106 patients). Post-landmark follow-up associations used cluster-robust Cox models; "
        f"60-minute termination prediction used leave-one-cohort-out (LOCO) survival validation with 2,000-replicate patient-clustered bootstraps.\n"
        f"Results: Higher 6-hour density was associated with lower post-landmark termination hazard after burden adjustment "
        f"(HR {s01_bd['hr_or_tr']:.3f} per +0.10 density, 95% CI {s01_bd['ci95_lo']:.3f}-{s01_bd['ci95_hi']:.3f}), reflecting between-patient differences (HR {m_full['hr_between']:.3f}) "
        f"that attenuated after conventional-history adjustment (pooled HR {s01_ch['hr_or_tr']:.3f}, p={s01_ch['p_value']:.3f}). "
        f"In 60-minute LOCO prediction, adding density did not improve AUROC beyond conventional history across LogisticHazard ({m17_a3['macro_auroc_60m']:.3f} to {m17_a4['macro_auroc_60m']:.3f}; "
        f"delta {m17_b_dens['delta_macro_auroc']:+.3f}) or SurvivalPFN ({spfn_a3['macro_auroc_60m']:.3f} to {spfn_a4['macro_auroc_60m']:.3f}). "
        f"Conversely, adding prior patient termination outcomes improved LogisticHazard ({m17_a3['macro_auroc_60m']:.3f} to {m17_a5['macro_auroc_60m']:.3f}, "
        f"delta {m17_c_pers['delta_macro_auroc']:+.3f}, 95% CI {m17_c_pers['ci95_delta_macro_auroc_lo']:+.3f} to {m17_c_pers['ci95_delta_macro_auroc_hi']:+.3f}) and "
        f"SurvivalPFN ({spfn_a3['macro_auroc_60m']:.3f} to {spfn_a5['macro_auroc_60m']:.3f}, delta {m23_c_pers['delta_macro_auroc']:+.3f}).\n"
        f"Conclusion: Longitudinal episode history drives patient-specific termination prediction, whereas AF density acts primarily as a marker of between-patient persistence rather than an independent predictor."
    )

    abs_methods = (
        f"Background: Whether nonlinear or foundation survival models extract prognostic signal from Charitos AF density missed by Cox models remains untested.\n"
        f"Methods: Using a zero-lookahead 6-minute landmark design (618 episodes, 201 patients, 3 Holter cohorts) with corrected (b0, b1] discrete-time event-bin boundaries, "
        f"we benchmarked 15 survival implementations including LogisticHazard and pretrained SurvivalPFN across factorial arms (A1 burden through A9 ECG+density). "
        f"Equal-cohort macro 60-minute IPCW AUROC and Brier differences were evaluated via 2,000 cohort-stratified patient-clustered LOCO bootstraps.\n"
        f"Results: Adding Charitos density to conventional (A4 vs A3) or personalized (A6 vs A5) history yielded no macro-LOCO gain in LogisticHazard "
        f"(A4-A3 delta {m17_b_dens['delta_macro_auroc']:+.3f} [{m17_b_dens['ci95_delta_macro_auroc_lo']:+.3f}, {m17_b_dens['ci95_delta_macro_auroc_hi']:+.3f}]), "
        f"SurvivalPFN ({m23_b_dens['delta_macro_auroc']:+.3f} [{m23_b_dens['ci95_delta_macro_auroc_lo']:+.3f}, {m23_b_dens['ci95_delta_macro_auroc_hi']:+.3f}]), "
        f"or DiscreteLogit ({m03_a3['macro_auroc_60m']:.3f} to {m03_a4['macro_auroc_60m']:.3f}). "
        f"Incorporating prior resolved termination history (A5 vs A3) improved macro AUROC in LogisticHazard (delta {m17_c_pers['delta_macro_auroc']:+.3f}, "
        f"95% CI {m17_c_pers['ci95_delta_macro_auroc_lo']:+.3f} to {m17_c_pers['ci95_delta_macro_auroc_hi']:+.3f}; Brier {m17_a3['macro_brier_60m']:.3f} to {m17_a5['macro_brier_60m']:.3f}) "
        f"and SurvivalPFN (delta {m23_c_pers['delta_macro_auroc']:+.3f}, 95% CI {m23_c_pers['ci95_delta_macro_auroc_lo']:+.3f} to {m23_c_pers['ci95_delta_macro_auroc_hi']:+.3f}), "
        f"with no significant head-to-head difference between SurvivalPFN and LogisticHazard (delta {h2h_23_17['delta_macro_auroc']:+.3f}, "
        f"95% CI {h2h_23_17['ci95_delta_macro_auroc_lo']:+.3f} to {h2h_23_17['ci95_delta_macro_auroc_hi']:+.3f}).\n"
        f"Conclusion: Longitudinal patient termination history consistently outperforms AF density across discrete-time neural and foundation survival models."
    )

    abs_cons = (
        f"Background: Pre-onset AF density relates to AF termination in unadjusted analyses, but its robustness to episode-history adjustment and out-of-cohort calibration is uncertain.\n"
        f"Methods: Across IRIDIA-AF, SHDB-AF, and LTAFDB (618 6-minute landmark episodes; 452 with defined 6-hour density), we evaluated cluster-robust Cox associations over post-landmark follow-up, "
        f"Mundlak within-between models, 25 sensitivities, and 60-minute LOCO survival prediction across 15 models with 2,000 patient-clustered macro bootstraps.\n"
        f"Results: Burden-adjusted pooled Cox (HR {s01_bd['hr_or_tr']:.3f}, p={s01_bd['p_value']:.3f}) and between-patient (HR {m_full['hr_between']:.3f}, p={m_full['p_between']:.4f}) associations "
        f"attenuated after conventional-history adjustment (pooled HR {s01_ch['hr_or_tr']:.3f}, p={s01_ch['p_value']:.3f}; between HR {m_ch['hr_between']:.3f}, p={m_ch['p_between']:.3f}), "
        f"while within-patient effects vanished outside LTAFDB (HR {m_nolt['hr_within']:.3f}, p={m_nolt['p_within']:.3f}) and were uncertain with past-only references (HR {prosp_w['hr_or_tr']:.3f}, p={prosp_w['p_value']:.3f}). "
        f"In 60-minute prediction, density failed to improve macro-LOCO AUROC beyond conventional history, whereas prior episode outcomes improved LogisticHazard ({m17_a5['macro_auroc_60m']:.3f}) and SurvivalPFN ({spfn_a5['macro_auroc_60m']:.3f}), "
        f"despite cross-cohort probability overprediction (calibration prob diff {m17_cal['cal_in_the_large_prob_diff']:+.3f} and {m23_cal['cal_in_the_large_prob_diff']:+.3f}).\n"
        f"Conclusion: Personalized AF termination prediction benefits from longitudinal episode history rather than AF density, subject to local baseline recalibration."
    )

    md = f"""# AF Episode Termination Prediction — Comprehensive Survival Modeling and Personalized Prognostic Validation (`AF_TERMINATION_SURVIVAL_MASTER_REPORT.md`)

- **Git Commit (Base):** `{git_hash}`
- **Environment:** Python `{sys.version.split()[0]}` (`torch 2.6.0+cu124`, NVIDIA A100-PCIE-40GB; SurvivalPFN isolated env `survivalpfn_v0.1.pt` `sha256[:16]={spfn.iloc[0]['ckpt_sha256_prefix']}`).
- **Scientific Framing:** Personalized prediction of AF episode termination using longitudinal episode history, evaluating Charitos AF density as a candidate additional biomarker.
- **Estimand Separation:** Association models (`S01`–`S08`) estimate relative termination hazard / time ratios over **full observed post-landmark follow-up** (`n = 452` density-defined episodes, `106` patients). Predictive benchmarks estimate **60-minute post-landmark termination probability** (`n = 618` landmark episodes, `201` patients) using IPCW AUROC, IPCW Brier, and logistic calibration.
- **Preservation & Integrity:** Prior frozen directories remain untouched. Blocked packages (`sksurv`, `catboost`, `auton_survival`, `tabpfn`, `tabicl`) are logged explicitly as `BLOCKED` in `results/model_failure_registry.csv` without substitution.

---

## 1. Executive Scientific Verdict (Eight Explicit Verdicts)

| Scientific Question / Claim | Verdict | Supporting Evidence |
| --- | --- | --- |
| **1. AF density as a population-level prognostic marker** | **CONDITIONAL** | Full follow-up burden-adjusted Cox (`S01`): `HR = {s01_bd['hr_or_tr']:.3f}` (`95% CI [{s01_bd['ci95_lo']:.3f}, {s01_bd['ci95_hi']:.3f}]`, `p = {s01_bd['p_value']:.4f}`); Mundlak between-patient (`S02`): `HR = {m_full['hr_between']:.3f}` (`p = {m_full['p_between']:.5f}`). Attenuates after conventional episode-history adjustment (`S01`: `HR = {s01_ch['hr_or_tr']:.3f}`, `p = {s01_ch['p_value']:.3f}`; `S02` between: `HR = {m_ch['hr_between']:.3f}`, `p = {m_ch['p_between']:.4f}`). |
| **2. AF density as a within-patient dynamic marker** | **NOT SUPPORTED** | Full-cohort retrospective within-patient `HR = {m_full['hr_within']:.3f}` (`p = {m_full['p_within']:.4f}`; conv-hist adj `HR = {m_ch['hr_within']:.3f}`), but vanishes when LTAFDB is excluded (`HR = {m_nolt['hr_within']:.3f}`, `p = {m_nolt['p_within']:.3f}`) and crosses null under strictly prospective past-only references (`HR = {prosp_w['hr_or_tr']:.3f}`, `p = {prosp_w['p_value']:.4f}`). |
| **3. AF density beyond AF burden** | **PASS (association) / MODEL-DEPENDENT (prediction)** | Significant in burden-adjusted Cox (`p = {s01_bd['p_value']:.4f}`) and improves linear/discrete models (`M01`, `M03`) in `A2` vs `A1`, but degrades `M14_LightGBM_Discrete` (`{m14_a1['macro_auroc_60m']:.4f} -> {m14_a2['macro_auroc_60m']:.4f}`) and `M23_SurvivalPFN` (`{spfn_a1['macro_auroc_60m']:.4f} -> {spfn_a2['macro_auroc_60m']:.4f}`). |
| **4. AF density beyond conventional episode history** | **NOT SUPPORTED** | Attenuates completely in Cox (`HR = {s01_ch['hr_or_tr']:.3f}`, `p = {s01_ch['p_value']:.3f}`) and yields negative or null LOCO macro AUROC deltas in `A4` vs `A3` across `M01` (`{m01_a3['macro_auroc_60m']:.4f} -> {m01_a4['macro_auroc_60m']:.4f}`), `M03` (`{m03_a3['macro_auroc_60m']:.4f} -> {m03_a4['macro_auroc_60m']:.4f}`), `M14` (`{m14_a3['macro_auroc_60m']:.4f} -> {m14_a4['macro_auroc_60m']:.4f}`), `M17_LogisticHazard` (`delta = {m17_b_dens['delta_macro_auroc']:+.4f}`, `95% CI [{m17_b_dens['ci95_delta_macro_auroc_lo']:+.4f}, {m17_b_dens['ci95_delta_macro_auroc_hi']:+.4f}]`), and `M23_SurvivalPFN` (`delta = {m23_b_dens['delta_macro_auroc']:+.4f}`, `95% CI [{m23_b_dens['ci95_delta_macro_auroc_lo']:+.4f}, {m23_b_dens['ci95_delta_macro_auroc_hi']:+.4f}]`). |
| **5. AF density beyond personalized termination history** | **NOT SUPPORTED** | `A6` vs `A5` shows no consistent gain across `M01` (`{m01_a5['macro_auroc_60m']:.4f} -> {m01_a6['macro_auroc_60m']:.4f}`), `M03` (`{m03_a5['macro_auroc_60m']:.4f} -> {m03_a6['macro_auroc_60m']:.4f}`), `M14` (`{m14_a5['macro_auroc_60m']:.4f} -> {m14_a6['macro_auroc_60m']:.4f}`), `M17_LogisticHazard` (`delta = {m17_d_dens['delta_macro_auroc']:+.4f}`, `95% CI [{m17_d_dens['ci95_delta_macro_auroc_lo']:+.4f}, {m17_d_dens['ci95_delta_macro_auroc_hi']:+.4f}]`), or `M23_SurvivalPFN` (`delta = {m23_d_dens['delta_macro_auroc']:+.4f}`, `95% CI [{m23_d_dens['ci95_delta_macro_auroc_lo']:+.4f}, {m23_d_dens['ci95_delta_macro_auroc_hi']:+.4f}]`). |
| **6. Clinical value of patient-specific adaptation** | **PROMISING / MODEL-DEPENDENT** | Incorporating prior resolved termination outcomes (`A5` vs `A3`) improves LOCO macro AUROC and Brier in `M17_LogisticHazard` (`{m17_a3['macro_auroc_60m']:.4f} -> {m17_a5['macro_auroc_60m']:.4f}`, `delta = {m17_c_pers['delta_macro_auroc']:+.4f}`, `95% CI [{m17_c_pers['ci95_delta_macro_auroc_lo']:+.4f}, {m17_c_pers['ci95_delta_macro_auroc_hi']:+.4f}]`, Brier `{m17_a3['macro_brier_60m']:.4f} -> {m17_a5['macro_brier_60m']:.4f}`), `M23_SurvivalPFN` (`{spfn_a3['macro_auroc_60m']:.4f} -> {spfn_a5['macro_auroc_60m']:.4f}`, `delta = {m23_c_pers['delta_macro_auroc']:+.4f}`, `95% CI [{m23_c_pers['ci95_delta_macro_auroc_lo']:+.4f}, {m23_c_pers['ci95_delta_macro_auroc_hi']:+.4f}]`), `M04_Cloglog` (`{m04_a3['macro_auroc_60m']:.4f} -> {m04_a5['macro_auroc_60m']:.4f}`), and `M03_DiscreteLogit` (`{m03_a3['macro_auroc_60m']:.4f} -> {m03_a5['macro_auroc_60m']:.4f}`), subject to cross-cohort calibration drift. |
| **7. Incremental value of SurvivalPFN** | **NOT ESTABLISHED** | `M23_SurvivalPFN` on `A5` (`{spfn_a5['macro_auroc_60m']:.4f}` LOCO macro AUROC, Brier `{spfn_a5['macro_brier_60m']:.4f}`) does not significantly differ from `M17_LogisticHazard` (`{m17_a5['macro_auroc_60m']:.4f}`, Brier `{m17_a5['macro_brier_60m']:.4f}`; head-to-head `delta AUROC = {h2h_23_17['delta_macro_auroc']:+.4f}`, `95% CI [{h2h_23_17['ci95_delta_macro_auroc_lo']:+.4f}, {h2h_23_17['ci95_delta_macro_auroc_hi']:+.4f}]`; `Patient_5Fold` AUROC `M17 = {m17_5f_a5['macro_auroc_60m']:.4f}` vs `M23 = {spfn_5f.loc['A5_ConvHistory_Pers', 'macro_auroc_60m']:.4f}`). Crucially, `SurvivalPFN` replicates the same null AF-density finding. |
| **8. Incremental value of ECG-derived physiological features** | **INCONCLUSIVE / NOT SUPPORTED** | Adding ventricular ECG features (`A8` vs `A5`) aids `M02_ElasticNet_Cox` (`{m02_a5['macro_auroc_60m']:.4f} -> {m02_a8['macro_auroc_60m']:.4f}`) and `M16_DeepSurv` (`{m16_a5['macro_auroc_60m']:.4f} -> {m16_a8['macro_auroc_60m']:.4f}`), but reduces `M14_LightGBM` (`{m14_a5['macro_auroc_60m']:.4f} -> {m14_a8['macro_auroc_60m']:.4f}`), `M17_LogisticHazard` (`{m17_a5['macro_auroc_60m']:.4f} -> {m17_a8['macro_auroc_60m']:.4f}`), and `M23_SurvivalPFN` (`{spfn_a5['macro_auroc_60m']:.4f} -> {spfn_a8['macro_auroc_60m']:.4f}`). |

---

## 2. Background & Study Rationale
Whether the temporal concentration of atrial fibrillation (AF) episodes—quantified via continuous-time Charitos AF density—captures intrinsic atrial persistence beyond cumulative AF burden and conventional episode history remains unsettled. Prior analyses in IRIDIA-AF, SHDB-AF, and LTAFDB found opposing between-patient and within-patient hazard associations alongside mixed predictive value. We reposition the central question around whether **longitudinal patient episode history** enables personalized AF episode termination prediction, evaluating AF density rigorously as a candidate additional biomarker under a leakage-audited multi-cohort survival benchmark.

---

## 3. Data Provenance & Cohort Reconciliation (`results/cohort_inventory.csv`)
Across `349` ambulatory ECG recordings from `329` globally unique patients (`10,981.79` total monitoring hours; `10,952.47` known-rhythm hours), `8,540` raw AF intervals harmonize into `4,425` `runs_g0` runs (`618` 6-minute landmark episodes across `201` unique patients; `452` 6-hour density-defined episodes across `106` unique patients). Patient identifiers are verified globally unique across cohorts, and chronological history grouping uses `(cohort, patient, record)` so cross-cohort record ID collisions (e.g., `record == "113"`) cannot mix episodes.

```
{inv.to_string(index=False)}
```

### Inclusion Flow (`results/episode_inclusion_flow.csv`)
```
{flow.to_string(index=False)}
```

---

## 4. Landmark Design, Endpoints, Discrete-Time Boundary Audit & Zero-Lookahead Verification
- **Two Explicit Estimands:**
  1. **Cox/AFT Association Estimand (`n = 452`, `106` patients):** Relative instantaneous termination hazard (Cox) or survival time ratio (AFT) across the **full observed post-landmark follow-up** (`remaining_sec`, `terminated`).
  2. **60-Minute Predictive Estimand (`n = 618`, `201` patients):** Predicted cumulative probability `P(T <= 3,600 s | survived 360 s landmark)` evaluated at `H = 3,600 s` via IPCW AUROC and IPCW Brier score.
- **Discrete-Time Interval Boundary Fix:** `build_person_period` in `scripts/03_predictive_benchmark.py` uses exact `(b0, b1]` bin assignment (bin 0 covering `[0, b1]`) for all 12 five-minute bins (`300 s` through `3,600 s`), ensuring events occurring exactly on bin boundaries (`300, 600, ..., 3600 s`) are properly labeled without early loop termination. Empirical check confirmed 0 exact `1e-6` boundary hits on the real 618-episode manifest, and unit tests verify exact `(b0, b1]` handling at every boundary.
- **Automated Verification (`tests/test_leakage_and_endpoints.py`):** 6 unit/integration tests verify discrete-time boundaries, direct `F0`–`F3` recomputation invariance under post-onset mutations, `F4`–`F5` bit-identity including unresolved-60m-window boundary exclusion, censoring at monitoring ends and zero unknown-rhythm termination transitions, global `(cohort, patient, record)` separation, and calibration/bootstrap artifact integrity.

---

## 5. Feature Blocks & Density Eligibility (`results/density_eligibility.csv`, `feature_availability.csv`)
```
{elig.to_string(index=False)}
```

```
{favail.to_string(index=False)}
```

---

## 6. Statistical Association Suite (`results/cox_association_results.csv`)
Cox/PWP/Stratified models (`S01`, `S07`, `S08`) use patient-clustered sandwich covariance (`cluster_robust_sandwich`). Parametric AFT models (`S06`) use **1,000-replicate cohort-stratified patient-clustered bootstrap inference** (`se_robust` = bootstrap SD, percentile 95% CI, Wald `p_value` using clustered SE, plus unclustered model SE retained for transparency):

```
{cox.to_string(index=False)}
```

---

## 7. Within–Between Mundlak Decomposition & Prospective Reference (`results/mundlak_association_results.csv`, `prospective_density_reference_results.csv`)
```
{mund.to_string(index=False)}
```

```
{prosp.to_string(index=False)}
```

---

## 8. Adjustment Attenuation Cascade (`results/adjustment_attenuation_results.csv`)
```
{atten.to_string(index=False)}
```

---

## 9. Multi-Family Survival Predictive Benchmark (`results/macro_cohort_performance.csv`, `patient_bootstrap_confidence_intervals.csv`)
Fourteen active statistical/ML/deep models plus `M23_SurvivalPFN` across Arms `A1`–`A9`. LOCO Arm `A5_ConvHistory_Pers` ranking with 2,000-replicate cohort-stratified patient-clustered macro-LOCO 95% CIs (for the 8 bootstrapped models):

```
{loco_a5.to_string(index=False)}
```

### Patient-Clustered 95% CIs on LOCO Arms A3, A4, A5, A6 (`results/patient_bootstrap_confidence_intervals.csv`)
```
{boot_ci[(boot_ci['validation']=='LOCO') & (boot_ci['arm'].isin(['A3_ConvHistory','A4_ConvHistory_Density','A5_ConvHistory_Pers','A6_Pers_Density']))][['model','arm','macro_auroc_60m','ci95_macro_auroc_lo','ci95_macro_auroc_hi','macro_brier_60m','ci95_macro_brier_lo','ci95_macro_brier_hi']].to_string(index=False)}
```

---

## 10. Genuine Pretrained SurvivalPFN Benchmark & Context Sensitivity (`results/survivalpfn_benchmark.csv`, `survivalpfn_context_sensitivity.csv`)
Executed via isolated Python 3.12 CUDA environment (`survivalpfn_v0.1.pt`, `sha256[:16]={spfn.iloc[0]['ckpt_sha256_prefix']}`). Note on context-size sweep: LOCO training folds contain at most `481` episodes (`IRIDIA` held out: `392`; `LTAFDB`: `363`; `SHDB`: `481`), so `context_size = 512` already encompasses the **full available training context** rather than demonstrating asymptotic convergence beyond `512` examples.

```
{spfn.to_string(index=False)}
```

```
{spfn_ctx.to_string(index=False)}
```

---

## 11. Factorial Feature-Arm & Head-to-Head Model Contrasts (`results/paired_feature_arm_contrasts.csv`, `head_to_head_model_contrasts.csv`)
All contrasts use 2,000 cohort-stratified patient-clustered replicates computing **both** equal-cohort `delta_macro_auroc` / `delta_macro_brier` and pooled deltas inside every replicate, explicitly covering `M17_LogisticHazard` and `M23_SurvivalPFN`:

```
{contrasts[(contrasts['validation']=='LOCO') & (contrasts['contrast'].isin(['B_minus_A_Density_Beyond_ConvHistory','C_minus_A_Personalization_Beyond_ConvHistory','D_minus_C_Density_Beyond_Personalization']))][['model','contrast','delta_macro_auroc','ci95_delta_macro_auroc_lo','ci95_delta_macro_auroc_hi','delta_macro_brier','ci95_delta_macro_brier_lo','ci95_delta_macro_brier_hi']].to_string(index=False)}
```

### Head-to-Head Model Contrasts (`results/head_to_head_model_contrasts.csv`, LOCO)
```
{h2h[h2h['validation']=='LOCO'][['arm','contrast','delta_macro_auroc','ci95_delta_macro_auroc_lo','ci95_delta_macro_auroc_hi','delta_macro_brier','ci95_delta_macro_brier_lo','ci95_delta_macro_brier_hi']].to_string(index=False)}
```

---

## 12. Sequential Personalization & A5 Feature-Redundancy Ablation (`results/personalization_benchmark.csv`, `personalization_feature_ablation.csv`)
Because `f4_n_prior_resolved_60m == f4_n_prior_term_60m + f4_n_prior_nonterm_60m` identically, we ablated `A5` into non-redundant subsets (`A5_Pers_NonRedundant` dropping `resolved`, `A5_Pers_Compact_ResEB`, `A5_Pers_EB_Only`) across `M01`, `M03`, `M14`, `M17`, and `M23`:

```
{hist_sup.to_string(index=False)}
```

```
{pers[pers['prior_resolved_stratum'].isin(['0_prior','3_to_5_prior','gt5_prior'])].to_string(index=False)}
```

### A5 History-Block Redundancy Ablation (LOCO, `results/personalization_feature_ablation.csv`)
```
{ab_df[ab_df['validation']=='LOCO'].to_string(index=False)}
```

---

## 13. External Cohort Transportability (`results/cohort_specific_performance.csv`)
```
{coh_p[(coh_p['validation']=='LOCO') & (coh_p['arm'].isin(['A3_ConvHistory','A5_ConvHistory_Pers'])) & (coh_p['model'].isin(['M01_CoxPH','M03_DiscreteLogit','M14_LightGBM_Discrete','M17_LogisticHazard','M23_SurvivalPFN']))].to_string(index=False)}
```

---

## 14. Calibration & Computational Efficiency (`results/calibration_results.csv`, `computational_efficiency.csv`)
Calibration reports three distinct quantities: weighted **calibration-in-the-large probability difference** (`mean_obs_60m - mean_pred_60m`), true **logistic calibration intercept** (`offset=logit(p)` GLM in log-odds), and **logistic calibration slope**. LOCO models systematically overpredict 60-minute termination probability (`mean_obs_60m = {m17_cal['mean_obs_60m']:.4f}`; `M17_LogisticHazard` `A5` mean_pred `{m17_cal['mean_pred_60m']:.4f}`, prob diff `{m17_cal['cal_in_the_large_prob_diff']:+.4f}`, logit intercept `{m17_cal['cal_logit_intercept']:+.4f}`, slope `{m17_cal['cal_slope']:.3f}`; `M23_SurvivalPFN` `A5` prob diff `{m23_cal['cal_in_the_large_prob_diff']:+.4f}`, logit intercept `{m23_cal['cal_logit_intercept']:+.4f}`, slope `{m23_cal['cal_slope']:.3f}`).

```
{cal[(cal['validation']=='LOCO') & (cal['arm'].isin(['A3_ConvHistory','A5_ConvHistory_Pers'])) & (cal['model'].isin(['M01_CoxPH','M02_ElasticNet_Cox','M03_DiscreteLogit','M04_Cloglog','M14_LightGBM_Discrete','M16_DeepSurv','M17_LogisticHazard','M23_SurvivalPFN']))].to_string(index=False)}
```

```
{eff.to_string(index=False)}
```

---

## 15. Sensitivity Analyses (`results/sensitivity_analysis_results.csv`)
```
{sens.to_string(index=False)}
```

---

## 16. Model Execution & Failure Registry (`results/model_execution_status.csv`)
```
{status_df.to_string(index=False)}
```

---

## 17. Limitations & Reproducibility Scope
1. **Sample Size & Cohort Imbalance:** Only `452` of `618` landmark episodes (`106` patients) have defined 6-hour pre-onset density, and only `57` patients exhibit within-patient density variation (`31` outside `LTAFDB`).
2. **External Calibration Drift:** Negative LOCO probability differences (`-0.07` to `-0.23`) and negative logit intercepts indicate baseline hazard shift across Holter cohorts, requiring local baseline recalibration prior to clinical use.
3. **Blocked Survival Libraries:** `sksurv`, `catboost`, `auton-survival`, `tabpfn`, and `tabicl` were unavailable in the runtime environment and logged explicitly as `BLOCKED`.
4. **Upstream Data Dependencies:** While scripts resolve repository paths dynamically via `Path(__file__).resolve().parents[3]`, reproducing Stage 1 from scratch depends on upstream frozen artifacts (`experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0/`, `experiments/density_af_hrs2027/ml_benchmark_dataset.parquet`, `survivalpfn_v0.1.pt`, and optional `SHDB_META_PATH`). Downstream Stages 2–5 (`02`, `03`, `04`, `04b`, `05`, `06`) run self-contained from `results/canonical_episode_manifest.parquet`.

---

## 18. Revised HRS 2027 Abstracts (Clinician, Methods, and Conservative Versions)

### 18.1 Clinician-Focused Abstract ({len(abs_clinician)} chars)
{abs_clinician}

### 18.2 Methods-Focused Abstract ({len(abs_methods)} chars)
{abs_methods}

### 18.3 Conservative Abstract ({len(abs_cons)} chars)
{abs_cons}
"""
    (REP / "AF_TERMINATION_SURVIVAL_MASTER_REPORT.md").write_text(md)


def main():
    inv = pd.read_csv(RES / "cohort_inventory.csv")
    flow = pd.read_csv(RES / "episode_inclusion_flow.csv")
    elig = pd.read_csv(RES / "density_eligibility.csv")
    cox = pd.read_csv(RES / "cox_association_results.csv")
    mund = pd.read_csv(RES / "mundlak_association_results.csv")
    prosp = pd.read_csv(RES / "prospective_density_reference_results.csv")
    atten = pd.read_csv(RES / "adjustment_attenuation_results.csv")
    macro = pd.read_csv(RES / "macro_cohort_performance.csv")
    coh_p = pd.read_csv(RES / "cohort_specific_performance.csv")
    bench = pd.read_csv(RES / "survival_model_benchmark.csv")
    spfn = pd.read_csv(RES / "survivalpfn_benchmark.csv")
    spfn_ctx = pd.read_csv(RES / "survivalpfn_context_sensitivity.csv")
    boot_ci = pd.read_csv(RES / "patient_bootstrap_confidence_intervals.csv")
    pers = pd.read_csv(RES / "personalization_benchmark.csv")
    hist_sup = pd.read_csv(RES / "patient_history_support.csv")
    ab_df = pd.read_csv(RES / "personalization_feature_ablation.csv")
    cal = pd.read_csv(RES / "calibration_results.csv")
    eff = pd.read_csv(RES / "computational_efficiency.csv")
    sens = pd.read_csv(RES / "sensitivity_analysis_results.csv")
    contrasts = pd.read_csv(RES / "paired_feature_arm_contrasts.csv")
    h2h = pd.read_csv(RES / "head_to_head_model_contrasts.csv")
    status_df = pd.read_csv(RES / "model_execution_status.csv")
    favail = pd.read_csv(RES / "feature_availability.csv")

    make_figures(flow, cox, mund, prosp, macro, spfn, boot_ci, pers, coh_p, cal)
    write_master_report(inv, flow, elig, cox, mund, prosp, atten, macro, coh_p, bench, spfn, spfn_ctx, boot_ci, contrasts, h2h, status_df, pers, hist_sup, ab_df, cal, eff, sens, favail)
    print("Generated updated Figures 1-7 (PNG/PDF/SVG) and 18-section AF_TERMINATION_SURVIVAL_MASTER_REPORT.md")


if __name__ == "__main__":
    main()
