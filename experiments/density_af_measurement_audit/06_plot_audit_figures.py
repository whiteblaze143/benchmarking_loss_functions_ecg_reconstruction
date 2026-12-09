#!/home/mithunmanivannan/.venv/bin/python3
"""
Generate all 9 publication-quality figures for the Measurement Definition & Estimand Audit.
Outputs in experiments/density_af_measurement_audit/figures/:
  fig1_charitos_verification.png
  fig2_burden_missingness_sensitivity.png
  fig3_density_saturation_and_joint_support.png
  fig4_charitos_vs_butkuviene.png
  fig5_episode_bridging_reconciliation.png
  fig6_outcome_and_landmark_sensitivity.png
  fig7_specification_curve.png
  fig8_bayesian_update_audit.png
  fig9_eligibility_censoring_flow.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/density_af_measurement_audit")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1():
    conv = pd.read_csv(OUT_DIR / "density_numerical_convergence.csv")
    ora = pd.read_csv(OUT_DIR / "density_oracle_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Quadrature convergence
    ax = axes[0]
    for pat, g in conv.groupby("pattern"):
        ax.loglog(g["n_quad_pts"], g["abs_err"], marker="o", label=pat)
    ax.set_xlabel("Quadrature grid N")
    ax.set_ylabel("|Quadrature - Exact|")
    ax.set_title("A. Charitos Integral Numerical Convergence")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)

    # Panel B: Production vs R-style 1-min discretization across 452 histories
    ax = axes[1]
    ax.scatter(ora["prod_density"], ora["diff_prod_vs_r1min"], s=14, alpha=0.55, color="#1f77b4", edgecolors="none")
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.set_xlabel("Exact Continuous-Time Charitos Density")
    ax.set_ylabel("Exact - R-style 1-min Discretized")
    ax.set_title(f"B. Continuous vs 1-min Binning (N={len(ora)})")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_charitos_verification.png", bbox_inches="tight")
    plt.close(fig)


def fig2():
    bm = pd.read_csv(OUT_DIR / "burden_missingness_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # Panel A: Lookback duration (at coverage_req=1.0, min_hist_af_sec=0)
    lb = bm[(bm["coverage_req"] == 1.0) & (bm["min_hist_af_sec"] == 0.0)].copy().sort_values("lookback_hours")
    ax = axes[0]
    x = np.arange(len(lb))
    ax.plot(x - 0.08, lb["hr_within"], marker="o", label="Within-patient HR", color="#d62728")
    ax.plot(x + 0.08, lb["hr_between"], marker="s", label="Between-patient HR", color="#1f77b4")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h:g}h" for h in lb["lookback_hours"]])
    ax.set_ylabel("Hazard Ratio per +0.10 Density")
    ax.set_title("A. Lookback Window Sensitivity (30m to 12h)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")

    # Panel B: Coverage & min AF filter (at lookback_hours=6.0)
    cov_min = bm[bm["lookback_hours"] == 6.0].copy()
    cov_min["label"] = cov_min.apply(lambda r: f"cov={int(r['coverage_req']*100)}%, minAF={int(r['min_hist_af_sec'])}s", axis=1)
    ax = axes[1]
    x2 = np.arange(len(cov_min))
    ax.scatter(x2 - 0.10, cov_min["hr_within"], color="#d62728", s=45, label="Within-patient HR")
    ax.scatter(x2 + 0.10, cov_min["hr_between"], color="#1f77b4", marker="s", s=45, label="Between-patient HR")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(cov_min["label"], rotation=25, ha="right")
    ax.set_ylabel("Hazard Ratio per +0.10 Density")
    ax.set_title("B. Coverage Threshold & Min-AF Sensitivity")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_burden_missingness_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def fig3():
    ds = pd.read_csv(OUT_DIR / "density_saturation_and_joint_support.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    sat = ds[ds["row_type"] == "cohort_saturation"].copy()
    ax = axes[0]
    x = np.arange(len(sat))
    ax.bar(x, sat["pct_d_ge_099"], color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"][:len(sat)])
    ax.set_xticks(x)
    ax.set_xticklabels(sat["cohort"])
    ax.set_ylabel("Episodes with Density >= 0.99 (%)")
    ax.set_title("A. Density Saturation by Cohort")
    ax.grid(alpha=0.25, axis="y")

    sup = ds[ds["row_type"] == "mundlak_sensitivity"].copy()
    ax = axes[1]
    x2 = np.arange(len(sup))
    ax.errorbar(x2 - 0.12, sup["hr_within"], fmt="o", color="#d62728", label="Within-patient HR")
    ax.errorbar(x2 + 0.12, sup["hr_between"], fmt="s", color="#1f77b4", label="Between-patient HR")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(sup["cohort"], rotation=20, ha="right")
    ax.set_ylabel("Hazard Ratio per +0.10 Density")
    ax.set_title("B. Mundlak Reversal Across Joint-Support Subsets")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_density_saturation_and_joint_support.png", bbox_inches="tight")
    plt.close(fig)


def fig4():
    alt = pd.read_csv(OUT_DIR / "alternative_temporal_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    x = np.arange(len(alt))
    ax.scatter(x - 0.12, alt["hr_within_1sd"], color="#d62728", s=55, label="Within-patient HR (1-SD)")
    ax.scatter(x + 0.12, alt["hr_between_1sd"], color="#1f77b4", marker="s", s=55, label="Between-patient HR (1-SD)")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(alt["metric"], rotation=22, ha="right")
    ax.set_ylabel("Standardized HR (per +1 SD)")
    ax.set_title("A. Temporal Metric Standardized Cox HRs")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    ax.bar(x, alt["loco_macro_auroc_plus_burden"], color="#4c72b0")
    ax.axhline(0.5, color="gray", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(alt["metric"], rotation=22, ha="right")
    ax.set_ylim(0.45, 0.70)
    ax.set_ylabel("LOCO AUROC (Metric + 6h Burden)")
    ax.set_title("B. Out-of-Cohort Predictive Discrimination")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_charitos_vs_butkuviene.png", bbox_inches="tight")
    plt.close(fig)


def fig5():
    ep = pd.read_csv(OUT_DIR / "episode_definition_reconciliation.csv")
    sub = ep[ep["min_ep_sec"] == 0.0].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    ax.plot(sub["bridge_sec"], sub["n_known_onset"], marker="o", label="All known-onset runs")
    ax.plot(sub["bridge_sec"], sub["n_6m_landmark_merged"], marker="s", label=">=6m landmark (merged)")
    ax.plot(sub["bridge_sec"], sub["n_defined_density"], marker="^", label="Defined 6h density")
    ax.set_xlabel("Gap Bridging Threshold (s)")
    ax.set_ylabel("Episode Count")
    ax.set_title("A. Episode Count vs Gap Bridging")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(sub["bridge_sec"], sub["hr_within"], marker="o", color="#d62728", label="Within-patient HR")
    ax.plot(sub["bridge_sec"], sub["hr_between"], marker="s", color="#1f77b4", label="Between-patient HR")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_xlabel("Gap Bridging Threshold (s)")
    ax.set_ylabel("Hazard Ratio per +0.10 Density")
    ax.set_title("B. Within vs Between HR Across Bridging")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_episode_bridging_reconciliation.png", bbox_inches="tight")
    plt.close(fig)


def fig6():
    ol = pd.read_csv(OUT_DIR / "outcome_definition_ledger.csv")
    cox_ol = ol[ol["hr_within"].notna()].copy()
    cox_ol["label"] = cox_ol.apply(lambda r: f"{r['outcome']} (L={int(r['landmark_sec'])}s, H={int(r['horizon_sec']/60)}m)", axis=1)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y = np.arange(len(cox_ol))
    ax.scatter(cox_ol["hr_within"], y - 0.12, color="#d62728", s=45, label="Within-patient HR")
    ax.scatter(cox_ol["hr_between"], y + 0.12, color="#1f77b4", marker="s", s=45, label="Between-patient HR")
    ax.axvline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(cox_ol["label"])
    ax.set_xlabel("Hazard Ratio per +0.10 Density")
    ax.set_title("Outcome Endpoint, Horizon, and Landmark Sensitivity")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="x")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_outcome_and_landmark_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def fig7():
    sp = pd.read_csv(OUT_DIR / "measurement_specification_results.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.0), sharex=True)

    y = np.arange(len(sp))
    ax = axes[0]
    ax.scatter(y - 0.12, sp["hr_within"], color="#d62728", s=40, label="Within-patient HR")
    ax.scatter(y + 0.12, sp["hr_between"], color="#1f77b4", marker="s", s=40, label="Between-patient HR")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_ylabel("Cox HR per +0.10 Density")
    ax.set_title("A. Specification Curve: Within vs Between Density Associations")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.bar(y - 0.15, sp["delta_adapt_auroc"], width=0.3, color="#2ca02c", label="Bayes Adaptation dAUROC (vs Ordinary PE)")
    ax.bar(y + 0.15, sp["delta_rel_dens_auroc"], width=0.3, color="#ff7f0e", label="+Relative Density dAUROC (vs Bayes)")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(y)
    ax.set_xticklabels(sp["spec_name"], rotation=35, ha="right")
    ax.set_ylabel("LOCO Delta AUROC")
    ax.set_title("B. Specification Curve: Bayesian Adaptation & Density Incremental Value")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_specification_curve.png", bbox_inches="tight")
    plt.close(fig)


def fig8():
    ba = pd.read_csv(OUT_DIR / "bayesian_likelihood_and_update_audit.csv")
    rules = ba[ba["split"] != "full_fit"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for ax, split_name, title in [
        (axes[0], "leave_one_cohort_out", "A. Leave-One-Cohort-Out Macro AUROC"),
        (axes[1], "patient_5fold_cv", "B. 5-Fold Patient CV AUROC"),
    ]:
        sub = rules[rules["split"] == split_name]
        x = np.arange(len(sub))
        ax.bar(x, sub["auroc"], color="#4c72b0")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["audit_check"], rotation=20, ha="right")
        ax.set_ylim(max(0.5, sub["auroc"].min() - 0.03), min(1.0, sub["auroc"].max() + 0.03))
        ax.set_ylabel("AUROC (1h Termination)")
        ax.set_title(title)
        ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_bayesian_update_audit.png", bbox_inches="tight")
    plt.close(fig)


def fig9():
    se = pd.read_csv(OUT_DIR / "survival_evaluation_audit.csv")
    ipcw = se[(se["audit_type"] == "ipcw_diagnostics") & (se["cohort"] == "ALL")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    stages = ["Known-onset\nAF runs\n(4,337)", "6-min\nLandmark\n(618)", "Defined 6h\nDensity\n(452)", "Multirun\n(>=2 runs)\n(387)", "Non-saturated\n(D < 0.99)\n(327)"]
    counts = [4337, 618, 452, 387, 327]
    ax.barh(np.arange(len(stages))[::-1], counts, color="#4c72b0")
    ax.set_yticks(np.arange(len(stages))[::-1])
    ax.set_yticklabels(stages)
    ax.set_xlabel("Number of Episodes")
    ax.set_title("A. Cohort Eligibility Funnel")
    ax.grid(alpha=0.25, axis="x")

    ax = axes[1]
    x = np.arange(len(ipcw))
    ax.bar(x - 0.15, ipcw["ess_ratio"], width=0.3, color="#2ca02c", label="IPCW ESS Ratio")
    ax.bar(x + 0.15, ipcw["n_censored_before_h"] / ipcw["n_episodes"], width=0.3, color="#d62728", label="Censored Before Horizon")
    ax.set_xticks(x)
    ax.set_xticklabels(ipcw["horizon"])
    ax.set_ylabel("Proportion")
    ax.set_title("B. IPCW Effective Sample Size & Censoring")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_eligibility_censoring_flow.png", bbox_inches="tight")
    plt.close(fig)


def main():
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9]:
        fn()
        print(f"Generated {fn.__name__}")


if __name__ == "__main__":
    main()
