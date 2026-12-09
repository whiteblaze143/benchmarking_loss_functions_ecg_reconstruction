#!/home/mithunmanivannan/.venv/bin/python3
"""Generate publication-quality Heart Rhythm 2027 3-panel summary figure from verified CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent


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

    surf = pd.read_csv(OUT_DIR / "density_duration_interactions.csv")
    surf = surf[(surf["row_type"] == "response_surface") & (surf["empirically_supported"] == True)].copy()

    burden_df = pd.read_csv(OUT_DIR / "density_burden_response.csv")
    alt_df = pd.read_csv(OUT_DIR / "alternating_transition_models.csv")
    ml_df = pd.read_csv(OUT_DIR / "internal_external_prediction_results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)

    # Panel A: Density x Elapsed Duration Entrenchment Trajectory
    ax = axes[0]
    palette = {0.2: ("#2b6cb0", "o", "Low density (D = 0.20)"),
               0.5: ("#2f855a", "s", "Moderate density (D = 0.50)"),
               0.8: ("#c53030", "^", "High density (D = 0.80)")}
    for d_val, (col, mk, lbl) in palette.items():
        sub = surf[np.isclose(surf["density_eval"], d_val)].sort_values("elapsed_min")
        if len(sub) == 0:
            continue
        x = sub["elapsed_min"].to_numpy(float)
        y = sub["cond_1h_term_prob"].to_numpy(float) * 100.0
        lo = sub["prob_ci_low"].to_numpy(float) * 100.0
        hi = sub["prob_ci_high"].to_numpy(float) * 100.0
        ax.plot(x, y, marker=mk, color=col, lw=2.0, ms=5.5, label=lbl)
        ax.fill_between(x, lo, hi, color=col, alpha=0.14)
    ax.set_xscale("log")
    ax.set_xticks([6, 15, 30, 60, 120])
    ax.set_xticklabels(["6m", "15m", "30m", "60m", "120m"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Elapsed AF Episode Duration (log scale)")
    ax.set_ylabel("1-Hour Conditional Termination Probability (%)")
    ax.set_title("A. Early Entrenchment vs Preceding Density")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="lower left")

    # Panel B: Termination vs Reinitiation Forest Plot (HR per +0.10 density)
    ax = axes[1]
    m3_row = burden_df[(burden_df["row_type"] == "nested_model") & (burden_df["track"] == "defined_density_only") & (burden_df["model"] == "M3_duration_plus_burden_density")].iloc[0]
    m5_row = burden_df[(burden_df["row_type"] == "nested_model") & (burden_df["track"] == "defined_density_only") & (burden_df["model"] == "M5_duration_plus_conv_history_density")].iloc[0]
    wp_row = burden_df[burden_df["row_type"] == "within_patient_stratified"].iloc[0]
    re_fr = alt_df[(alt_df["transition"] == "nonAF_to_AF_overall") & (alt_df["exposure_spec"] == "frozen_preonset_6h")].iloc[0]
    re_up = alt_df[(alt_df["transition"] == "nonAF_to_AF_overall") & (alt_df["exposure_spec"] == "updated_preoffset_6h")].iloc[0]
    sin_re = alt_df[(alt_df["transition"] == "sinus_to_AF_overall") & (alt_df["exposure_spec"] == "frozen_preonset_6h")].iloc[0]

    forest_items = [
        ("Termination (AF→nonAF, +Burden)", m3_row["density_hr_per_010"], m3_row["density_ci_low"], m3_row["density_ci_high"], "#c53030"),
        ("Termination (+Conv. History)", m5_row["density_hr_per_010"], m5_row["density_ci_low"], m5_row["density_ci_high"], "#718096"),
        ("Termination (Within-Patient)", wp_row["density_hr_per_010"], wp_row["density_ci_low"], wp_row["density_ci_high"], "#2b6cb0"),
        ("Reinitiation (Frozen Pre-Onset)", re_fr["density_hr_per_010"], re_fr["ci_low"], re_fr["ci_high"], "#2f855a"),
        ("Reinitiation (Updated Pre-Offset)", re_up["density_hr_per_010"], re_up["ci_low"], re_up["ci_high"], "#2f855a"),
        ("Reinitiation (Confirmed Sinus→AF)", sin_re["density_hr_per_010"], sin_re["ci_low"], sin_re["ci_high"], "#319795"),
    ]
    y_pos = np.arange(len(forest_items))[::-1]
    ax.axvline(1.0, color="black", lw=1.0, ls="--", alpha=0.7)
    for y_i, (lbl, hr, lo, hi, col) in zip(y_pos, forest_items):
        ax.errorbar(hr, y_i, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=6)
        ax.text(max(hi, 1.02) + 0.01, y_i, f"{hr:.3f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=7.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in forest_items])
    ax.set_xlim(0.84, 1.30)
    ax.set_xlabel("Hazard Ratio per +0.10 Density (95% CI)")
    ax.set_title("B. Persistence vs Reinitiation Associations")
    ax.grid(True, axis="x", alpha=0.25, linestyle="--")

    # Panel C: Incremental Predictive Contribution (5-fold Patient CV & LOCO)
    ax = axes[2]
    arms_show = [
        ("ArmB_Burden", "B: Burden"),
        ("ArmC_Burden_Density", "C: +Density"),
        ("ArmD_ConvHistory", "D: ConvHist"),
        ("ArmE_ConvHistory_Density", "E: +Density"),
        ("ArmF_Multiscale_Memory", "F: MultiScale"),
        ("ArmH_Plus_ECG_Physiology", "H: +ECG Phys"),
    ]
    sub_ml = ml_df[(ml_df["cohort"] == "ALL") & (ml_df["weighting"] == "episode_weighted")]
    x_idx = np.arange(len(arms_show))
    styles = [
        ("patient_5fold_cv", "DiscreteLogit", "-", "o", "#2b6cb0", "DiscreteLogit (5-fold CV)"),
        ("patient_5fold_cv", "SurvivalPFN", "-", "s", "#805ad5", "SurvivalPFN (5-fold CV)"),
        ("leave_one_cohort_out", "DiscreteLogit", "--", "o", "#2b6cb0", "DiscreteLogit (LOCO)"),
        ("leave_one_cohort_out", "SurvivalPFN", "--", "s", "#805ad5", "SurvivalPFN (LOCO)"),
    ]
    for st, mod, ls, mk, col, lbl in styles:
        vals = []
        for a_key, _ in arms_show:
            row = sub_ml[(sub_ml["split_type"] == st) & (sub_ml["model"] == mod) & (sub_ml["arm"] == a_key)]
            vals.append(float(row["auroc_1h"].iloc[0]) if len(row) else np.nan)
        ax.plot(x_idx, vals, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5, label=lbl)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([x[1] for x in arms_show], rotation=22, ha="right")
    ax.set_ylim(0.62, 0.83)
    ax.set_ylabel("1-Hour Termination AUROC")
    ax.set_title("C. Incremental Value Across Feature Arms")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    fig.savefig(OUT_DIR / "fig_density_duration_hrs2027.png", dpi=300)
    fig.savefig(OUT_DIR / "fig_density_duration_hrs2027.pdf")
    print("Saved fig_density_duration_hrs2027.png and .pdf")


if __name__ == "__main__":
    main()
