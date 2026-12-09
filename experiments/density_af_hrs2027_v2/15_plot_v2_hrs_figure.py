#!/home/mithunmanivannan/.venv/bin/python3
"""Generate V2 publication-quality 3-panel Heart Rhythm 2027 figure from verified V2 CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    wb = pd.read_csv(V2_DIR / "within_between_density_models.csv")
    ident = pd.read_csv(V2_DIR / "identical_support_cox_comparisons.csv")
    mr = pd.read_csv(V2_DIR / "multirun_density_sensitivity.csv")
    re_df = pd.read_csv(V2_DIR / "matched_termination_reinitiation_models.csv")
    sup = pd.read_csv(V2_DIR / "joint_density_burden_support.csv")
    ml = pd.read_csv(V2_DIR / "cohort_specific_ml_validation.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Within-Patient vs Between-Patient Density Associations
    ax = axes[0]
    pool_row = ident[ident["model"] == "A_Original_Pooled_106pts"].iloc[0]
    f106 = wb[wb["analysis"] == "F_Contextual_Mundlak_106pts"].iloc[0]
    f46 = wb[wb["analysis"] == "F2_Contextual_Mundlak_46pts"].iloc[0]
    mr_w = mr[mr["model"] == "Mundlak_d_within_10"].iloc[0]
    mr_b = mr[mr["model"] == "Mundlak_d_between_10"].iloc[0]
    re_row = re_df[(re_df["model"] == "Matched_Reinitiation_nonAF_to_AF") & (re_df["exposure"] == "frozen_preonset_6h") & (re_df["subgroup"] == "ALL_ge6m_terminated")].iloc[0]

    items = [
        ("Pooled Termination (106 pts)", pool_row["hr_per_010"], pool_row["ci_low"], pool_row["ci_high"], "#4a5568"),
        ("Between-Patient (106 pts)", f106["hr_between"], f106["ci_between_low"], f106["ci_between_high"], "#c53030"),
        ("Between-Patient (46 pts)", f46["hr_between"], f46["ci_between_low"], f46["ci_between_high"], "#e53e3e"),
        ("Between-Patient (Multirun ≥2)", mr_b["hr_per_010"], mr_b["ci_low"], mr_b["ci_high"], "#dd6b20"),
        ("Within-Patient (106 pts)", f106["hr_within"], f106["ci_within_low"], f106["ci_within_high"], "#2b6cb0"),
        ("Within-Patient (46 pts)", f46["hr_within"], f46["ci_within_low"], f46["ci_within_high"], "#3182ce"),
        ("Within-Patient (Multirun ≥2)", mr_w["hr_per_010"], mr_w["ci_low"], mr_w["ci_high"], "#00b5d8"),
        ("Matched Reinitiation (99 pts)", re_row["hr_per_010"], re_row["ci_low"], re_row["ci_high"], "#2f855a"),
    ]
    y_pos = np.arange(len(items))[::-1]
    ax.axvline(1.0, color="black", lw=1.0, ls="--", alpha=0.7)
    for yi, (lbl, hr, lo, hi, col) in zip(y_pos, items):
        ax.errorbar(hr, yi, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=5.5)
        ax.text(max(hi, 1.02) + 0.01, yi, f"{hr:.3f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=7.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in items])
    ax.set_xlim(0.70, 1.32)
    ax.set_xlabel("Hazard Ratio per +0.10 Density (95% CI)")
    ax.set_title("A. Within- vs Between-Patient Density")
    ax.grid(True, axis="x", alpha=0.25, linestyle="--")

    # Panel B: Empirically Supported Conditional 1-Hour Termination Probabilities
    ax = axes[1]
    sup_only = sup[sup["empirically_supported"] == True].copy()
    b_styles = {
        "Low_0.15": ("#2b6cb0", "o", "Low Burden (0.15), D=0.90"),
        "Moderate_0.35": ("#2f855a", "s", "Mod Burden (0.35), D=0.90"),
        "High_0.65": ("#c53030", "^", "High Burden (0.65), D=0.90"),
    }
    for b_str, (col, mk, lbl) in b_styles.items():
        sub = sup_only[sup_only["burden_stratum"] == b_str].sort_values("elapsed_min")
        if len(sub) == 0:
            continue
        x = sub["elapsed_min"].to_numpy(float)
        y = sub["cond_1h_term_prob"].to_numpy(float) * 100.0
        lo = sub["prob_ci_low"].to_numpy(float) * 100.0
        hi = sub["prob_ci_high"].to_numpy(float) * 100.0
        ax.plot(x, y, marker=mk, color=col, lw=2.0, ms=6, label=lbl)
        ax.fill_between(x, lo, hi, color=col, alpha=0.14)
    ax.set_xscale("log")
    ax.set_xticks([6, 30, 60, 120])
    ax.set_xticklabels(["6m", "30m", "60m", "120m"])
    ax.set_ylim(15, 95)
    ax.set_xlabel("Elapsed AF Duration (Empirically Supported Cells Only)")
    ax.set_ylabel("1-Hour Conditional Termination Probability (%)")
    ax.set_title("B. Supported Entrenchment Trajectories")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)

    # Panel C: Macro 3-Cohort LOCO AUROC Across Arms B-I (Beyond Burden, ConvHist, ExpMem, Hawkes-P)
    ax = axes[2]
    arms_c = [
        ("ArmB_Burden", "B: Burden"),
        ("ArmC_Burden_Density", "C: +Density"),
        ("ArmD_ConvHistory", "D: ConvHist"),
        ("ArmE_ConvHistory_Density", "E: +Density"),
        ("ArmF_Burden_ExpMemory", "F: ExpMem"),
        ("ArmG_Burden_ExpMemory_Density", "G: +Density"),
        ("ArmH_Burden_HawkesP", "H: Hawkes-P"),
        ("ArmI_Burden_HawkesP_Density", "I: +Density"),
    ]
    sub_ml = ml[(ml["split_type"] == "leave_one_cohort_out") & (ml["weighting"] == "episode_weighted") & (ml["cohort"] == "MACRO_3COHORT_MEAN")]
    x_i = np.arange(len(arms_c))
    for mod, col, mk in [("DiscreteLogit", "#2b6cb0", "o"), ("LightGBM", "#2f855a", "^"), ("SurvivalPFN", "#805ad5", "s")]:
        vals = [float(sub_ml[(sub_ml["model"] == mod) & (sub_ml["arm"] == a_k)]["auroc_1h"].iloc[0]) for a_k, _ in arms_c]
        ax.plot(x_i, vals, marker=mk, color=col, lw=1.8, ms=5.5, label=mod)
    ax.axhline(0.50, color="gray", ls=":", lw=1.0)
    ax.set_xticks(x_i)
    ax.set_xticklabels([x[1] for x in arms_c], rotation=28, ha="right")
    ax.set_ylim(0.48, 0.74)
    ax.set_ylabel("Macro 3-Cohort Held-Out AUROC (LOCO)")
    ax.set_title("C. Incremental Value Beyond History & Hawkes-P")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="lower right")

    fig.savefig(V2_DIR / "fig_v2_hrs2027.png", dpi=300)
    fig.savefig(V2_DIR / "fig_v2_hrs2027.pdf")
    print("Saved fig_v2_hrs2027.png and .pdf")


if __name__ == "__main__":
    main()
