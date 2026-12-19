"""Generate publication draft figures from aggregate longitudinal analysis outputs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "figure.dpi": 160,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: full-record convergence, two imputation scenarios.
d = pd.read_csv(RESULTS / "zenodo_duration_convergence_multimetric.csv")
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for regime, label, color in [
    ("cov9500_unknown_as_nonAF_nogap", "Unknown assigned non-AF", "#2468a2"),
    ("cov9500_unknown_as_AF_nogap", "Unknown assigned AF", "#c64b40"),
]:
    x = d[(d.regime == regime) & d.median_patient_median_abs_error.notna()].sort_values("horizon_h")
    ax.plot(x.horizon_h, x.median_patient_median_abs_error, "o-", label=label, color=color, lw=2)
    ax.fill_between(x.horizon_h, x.median_patient_median_abs_error_ci_low,
                    x.median_patient_median_abs_error_ci_high, color=color, alpha=.15)
ax.set(xlabel="Observation window (hours)", ylabel="Median patient-level absolute density error",
       title="Convergence toward each recording's full-record density")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "figure2_duration_convergence.png")
plt.close(fig)

# Figure 2: strict-complete Charitos ICC by horizon, alongside unknown-time sensitivities.
r = pd.read_csv(RESULTS / "zenodo_reliability_multimetric_summary.csv")
r = r[(r.metric == "charitos_density") & r.regime.isin([
    "strict", "cov9500_unknown_as_nonAF_nogap", "cov9500_unknown_as_AF_nogap"])]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
styles = [("strict", "Complete coverage", "#202020"),
          ("cov9500_unknown_as_nonAF_nogap", "95%; unknown non-AF", "#2468a2"),
          ("cov9500_unknown_as_AF_nogap", "95%; unknown AF", "#c64b40")]
for j, (regime, label, color) in enumerate(styles):
    x = r[r.regime == regime].copy()
    x["horizon"] = pd.to_numeric(x.horizon_h)
    x = x[x.status == "estimable"].sort_values("horizon")
    if len(x):
        ax.errorbar(x.horizon + (j - 1) * .8, x.icc1_1,
                    yerr=[x.icc1_1 - x.icc1_1_ci_low, x.icc1_1_ci_high - x.icc1_1],
                    fmt="o", capsize=3, color=color, label=label)
ax.axhline(0, color="gray", lw=.8)
ax.set(xlabel="Nonoverlapping window (hours)", ylabel="ICC(1,1) with 95% patient-bootstrap interval",
       title="Independent-window density reliability")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "figure3_density_reliability.png")
plt.close(fig)

# Figure 1: study cohorts kept separate.
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.axis("off")
boxes = [
    (0.50, .87, "Original Holter measurement cohorts", "349 annotated recordings | 329 patients | 10,981.8 h"),
    (.19, .61, "IRIDIA-AF", "167 recordings\n152 patients"),
    (.50, .61, "SHDB-AF", "98 recordings\n93 patients"),
    (.81, .61, "LTAFDB", "84 recordings\n84 patients"),
    (.50, .25, "Separate Zenodo longitudinal cohort", "39 mapped ECG timelines | exploratory analyses"),
]
for x, y, title, detail in boxes:
    ax.text(x, y, f"{title}\n{detail}", ha="center", va="center", fontsize=10,
            bbox={"boxstyle":"round,pad=.6", "fc":"#e8f1f8" if y > .3 else "#f6eee3",
                  "ec":"#2468a2" if y > .3 else "#b56a2e", "lw":1.4}, transform=ax.transAxes)
for x in (.19, .5, .81):
    ax.annotate("", xy=(x, .69), xytext=(.5, .81), xycoords="axes fraction",
                arrowprops={"arrowstyle":"->", "color":"#555", "lw":1.2})
ax.set_title("Cohorts were analyzed separately", pad=10)
fig.tight_layout()
fig.savefig(FIGURES / "figure1_cohort_flow.png")
plt.close(fig)

# Figure 4: observed density relative to the constrained surrogate and prediction change.
n = pd.read_csv(RESULTS / "zenodo_conditional_surrogate_null_summary_v2.csv")
p = pd.read_csv(RESULTS / "zenodo_conditional_surrogate_prediction_v2.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 4.1))
primary = n[n.surrogate == "primary"].iloc[0]
a.errorbar(primary.mean_patient_value, 0,
           xerr=[[primary.mean_patient_value-primary.ci_low], [primary.ci_high-primary.mean_patient_value]],
           fmt="o", capsize=4, color="#2468a2")
a.axvline(0, color="gray", lw=.8)
a.set(yticks=[0], yticklabels=["Observed − reference"])
a.set_xlabel("Density residual")
a.set_title("528 histories; 11 patients")
row = p[p.model == "history_plus_density"].iloc[0]
b.errorbar(row.delta_rmse_vs_conventional, 0,
           xerr=[[row.delta_rmse_vs_conventional-row.delta_rmse_ci_low],
                 [row.delta_rmse_ci_high-row.delta_rmse_vs_conventional]],
           fmt="o", capsize=4, color="#c64b40")
b.axvline(0, color="gray", lw=.8)
b.set(yticks=[0], yticklabels=["Add density"])
b.set_xlabel("Change in patient-macro CV RMSE")
b.set_title("Negative values favor adding density")
fig.suptitle("Observed temporal difference; incremental prediction remains uncertain")
fig.tight_layout()
fig.savefig(FIGURES / "figure4_conditional_specificity_prediction.png")
plt.close(fig)

# Figure 5: matched imputation effect on exactly the same partial-unknown windows.
m = pd.read_csv(RESULTS / "zenodo_matched_imputation_density_difference_v1.csv")
m = m[m.coverage_stratum == "partial_unknown"].sort_values("horizon_h")
fig, ax = plt.subplots(figsize=(6.6, 3.8))
ax.errorbar(m.mean_patient_paired_density_difference, m.horizon_h,
            xerr=[m.mean_patient_paired_density_difference-m.ci_low,
                  m.ci_high-m.mean_patient_paired_density_difference],
            fmt="o", capsize=4, color="#7b5aa6")
ax.axvline(0, color="gray", lw=.8)
ax.set(yticks=m.horizon_h, yticklabels=[f"{int(h)} h" for h in m.horizon_h],
       xlabel="Density difference: unknown as AF minus unknown as non-AF",
       title="Matched partial-unknown windows")
fig.tight_layout()
fig.savefig(FIGURES / "figure5_matched_imputation.png")
plt.close(fig)

# Figure 6: paired density-specific AUROC difference-in-differences.
z = pd.read_csv(RESULTS / "zenodo_density_specific_increment_did_v1.csv")
fig, ax = plt.subplots(figsize=(6.6, 3.7))
y = range(len(z))
ax.errorbar(z.density_specific_zenodo_interaction_mean, list(y),
            xerr=[z.density_specific_zenodo_interaction_mean-z.density_specific_zenodo_interaction_ci_low,
                  z.density_specific_zenodo_interaction_ci_high-z.density_specific_zenodo_interaction_mean],
            fmt="o", capsize=4, color="#2468a2")
ax.axvline(0, color="gray", lw=.8)
ax.set_yticks(list(y), z.heldout_cohort)
ax.set(xlabel="Density-specific AUROC change (paired difference-in-differences)",
       title="Paired training contrast; 100 refits per cohort")
fig.tight_layout()
fig.savefig(FIGURES / "figure6_density_specific_increment.png")
plt.close(fig)
