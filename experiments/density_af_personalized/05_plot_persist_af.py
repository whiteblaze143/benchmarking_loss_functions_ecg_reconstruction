#!/home/mithunmanivannan/.venv/bin/python3
"""Generate PERSIST-AF 3-panel figure from verified CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.2, "axes.titlesize": 10.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    })

    ab = pd.read_csv(OUT_DIR / "personalized_survival_ablation.csv")
    lc = pd.read_csv(OUT_DIR / "adaptation_learning_curves.csv")
    inc = pd.read_csv(OUT_DIR / "density_contextual_incremental_value.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: LOCO Macro IPCW Brier Score across Models & Personalization
    ax = axes[0]
    sub_ab = ab[(ab["split_type"] == "leave_one_cohort_out") & (ab["weighting"] == "episode_weighted") & (ab["scope"] == "MACRO_3COHORT_MEAN")]
    items_a = [
        ("DiscreteLogit (ConvHist D)", "DiscreteLogit", "ArmD_ConvHistory", "#718096"),
        ("LightGBM (ConvHist D)", "LightGBM", "ArmD_ConvHistory", "#2f855a"),
        ("SurvivalPFN (ConvHist D)", "SurvivalPFN", "ArmD_ConvHistory", "#805ad5"),
        ("GammaFrailty Pop (D)", "BayesianGammaFrailty", "ArmD_ConvHistory_Pop", "#dd6b20"),
        ("CompactGRU (Pers F)", "CompactGRU", "ArmF_Personalized", "#00b5d8"),
        ("BayesGammaFrailty (Pers F)", "BayesianGammaFrailty", "ArmF_ConvHistory_BayesFrailty", "#2b6cb0"),
        ("BayesGammaFrailty (+Abs&Rel I)", "BayesianGammaFrailty", "ArmI_BayesFrailty_AbsAndRelDensity", "#c53030"),
    ]
    yp = np.arange(len(items_a))[::-1]
    vals_b = [float(sub_ab[(sub_ab["model"] == m) & (sub_ab["arm"] == a)]["ipcw_brier_1h"].iloc[0]) for _, m, a, _ in items_a]
    cols_b = [c for _, _, _, c in items_a]
    bars = ax.barh(yp, vals_b, color=cols_b, height=0.6, alpha=0.88)
    for b, v in zip(bars, vals_b):
        ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in items_a])
    ax.set_xlim(0.16, 0.24)
    ax.set_xlabel("Macro 3-Cohort LOCO IPCW Brier Score (Lower = Better)")
    ax.set_title("A. Population vs Patient-Adaptive Brier")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    # Panel B: Sequential Adaptation Learning Curve (IPCW Brier by Prior Episodes)
    ax = axes[1]
    strata = ["0_cold_start", "1_plus_prior", "2_plus_prior", "3_plus_prior", "5_plus_prior"]
    labels = ["0\n(Cold)", "≥1", "≥2", "≥3", "≥5"]
    x = np.arange(len(strata))
    for mod, arm, lbl, col, mk, ls in [
        ("BayesianGammaFrailty", "ArmD_ConvHistory_Pop", "Pop Gamma-PE (No Frailty)", "#dd6b20", "o", "--"),
        ("SurvivalPFN", "ArmD_ConvHistory", "SurvivalPFN (ConvHist)", "#805ad5", "s", ":"),
        ("BayesianGammaFrailty", "ArmF_ConvHistory_BayesFrailty", "BayesGammaFrailty (Pers F)", "#2b6cb0", "o", "-"),
        ("BayesianGammaFrailty", "ArmI_BayesFrailty_AbsAndRelDensity", "BayesGammaFrailty (+Abs&Rel I)", "#c53030", "^", "-"),
    ]:
        ys = [float(lc[(lc["prior_stratum"] == s) & (lc["model"] == mod) & (lc["arm"] == arm)]["pooled_stratum_ipcw_brier"].iloc[0]) for s in strata]
        ax.plot(x, ys, marker=mk, color=col, ls=ls, lw=1.9, ms=5.5, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Prior Observed Complete AF Episodes (Identical Test Strata)")
    ax.set_ylabel("1-Hour IPCW Brier Score (Lower = Better)")
    ax.set_title("B. Sequential Patient Adaptation Curve")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="lower left", fontsize=7.4)

    # Panel C: Paired Bootstrap Contrasts (Delta IPCW Brier, 1000 reps)
    ax = axes[2]
    sub_i = inc[inc["split_type"] == "leave_one_cohort_out"]
    c_items = [
        ("BayesFrailty: F vs D (Personalization)", "BayesianGammaFrailty", "F_vs_D_BayesFrailty_Beyond_Pop", "#2b6cb0"),
        ("BayesFrailty: G vs F (+Abs Density)", "BayesianGammaFrailty", "G_vs_F_BayesFrailty_AbsDensity", "#dd6b20"),
        ("BayesFrailty: H vs F (+Rel Density)", "BayesianGammaFrailty", "H_vs_F_BayesFrailty_RelDensity", "#2f855a"),
        ("BayesFrailty: I vs G (+Rel vs Abs)", "BayesianGammaFrailty", "I_vs_G_BayesFrailty_Contextual", "#c53030"),
        ("SurvivalPFN: I vs G (+Rel vs Abs)", "SurvivalPFN", "I_vs_G_Contextual_Beyond_AbsAndPers", "#805ad5"),
        ("LightGBM: H vs F (+Rel Density)", "LightGBM", "H_vs_F_RelDensity_Beyond_Personalized", "#319795"),
    ]
    ypc = np.arange(len(c_items))[::-1]
    ax.axvline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
    for yi, (lbl, m, c, col) in zip(ypc, c_items):
        r = sub_i[(sub_i["model"] == m) & (sub_i["contrast"] == c)].iloc[0]
        d = float(r["delta_brier"])
        lo = float(r["delta_brier_ci_low"])
        hi = float(r["delta_brier_ci_high"])
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=5.5)
    ax.set_yticks(ypc)
    ax.set_yticklabels([x[0] for x in c_items])
    ax.set_xlabel("Δ IPCW Brier Score (95% Bootstrap CI; < 0 = Better)")
    ax.set_title("C. Personalization vs Density Incremental Value")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    fig.savefig(OUT_DIR / "fig_persist_af.png", dpi=300)
    fig.savefig(OUT_DIR / "fig_persist_af.pdf")
    print("Saved fig_persist_af.png and .pdf")


if __name__ == "__main__":
    main()
