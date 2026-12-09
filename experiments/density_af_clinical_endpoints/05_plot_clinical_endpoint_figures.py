#!/home/mithunmanivannan/.venv/bin/python3
"""
Generate 5 author-review figures for DENSITY-AF Clinical Endpoint Extension
in experiments/density_af_clinical_endpoints/figures/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/density_af_clinical_endpoints")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COL_BETWEEN = "#2166AC"
COL_WITHIN = "#C56C29"
COL_BAYES = "#147D73"
COL_COMP = "#7B818A"

plt.rcParams.update({
    "font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180,
})


def main():
    dec = pd.read_csv(OUT_DIR / "future_exposure_decomposition.csv")
    assoc = pd.read_csv(OUT_DIR / "future_af_exposure_associations.csv")
    pred = pd.read_csv(OUT_DIR / "future_af_exposure_prediction_metrics.csv")
    arc = pd.read_csv(OUT_DIR / "arc_threshold_discordance_corrected.csv")
    off_df = pd.read_parquet(OUT_DIR / "durable_recovery_manifest.parquet")
    off_c6 = off_df[off_df["complete_6h_post"]]

    # Fig 1: Early termination vs subsequent 6h AF burden
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    sub = dec[dec["scope"].isin(["EarlyTerm_le1h", "IndexPersist_gt1h"])].copy()
    x = np.arange(len(sub))
    ax.bar(x - 0.16, sub["index_rem_min_mean"], width=0.32, color=COL_BETWEEN, label="Index remaining AF (min)")
    ax.bar(x + 0.16, sub["recurrent_af_min_mean"], width=0.32, color=COL_WITHIN, label="Recurrent AF (min)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Terminated <=1h\n(n=228, 67 pts)", "Persisted >1h\n(n=207, 129 pts)"])
    ax.set_ylabel("Mean AF minutes in next 6h")
    ax.set_title("1. First Termination vs Subsequent 6h AF Exposure", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_first_term_vs_future_burden.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Cohort exposure & durable recovery
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    coh_d = dec[dec["scope"].isin(["IRIDIA", "SHDB", "LTAFDB"])]
    xc = np.arange(len(coh_d))
    axes[0].bar(xc, coh_d["fut_af_min_mean"], color=[COL_BETWEEN, COL_BAYES, COL_WITHIN])
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(coh_d["scope"])
    axes[0].set_ylabel("Mean 6h future AF (min)")
    axes[0].set_title("A. 6h Future AF Exposure by Cohort", loc="left", fontweight="bold")
    axes[0].grid(alpha=0.2, axis="y")

    rec_rates = []
    for c in ["IRIDIA", "SHDB", "LTAFDB"]:
        sg = off_c6[off_c6["cohort"] == c]
        rec_rates.append((c, sg["durable_nonaf_60m"].mean() * 100.0, sg["durable_sinus_60m"].mean() * 100.0 if c != "IRIDIA" else 0.0))
    axes[1].bar(xc - 0.16, [r[1] for r in rec_rates], width=0.32, color=COL_COMP, label="Durable non-AF >=60m (%)")
    axes[1].bar(xc + 0.16, [r[2] for r in rec_rates], width=0.32, color=COL_BAYES, label="Durable sinus >=60m (%)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([r[0] for r in rec_rates])
    axes[1].set_ylabel("Percentage of terminated episodes")
    axes[1].set_title("B. Durable 60m Recovery After Offset", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cohort_exposure_and_recovery.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Index vs Recurrent cancellation
    m1 = assoc[assoc["model"] == "M1_Burden_Adjusted"].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    y = np.arange(len(m1))[::-1]
    ax.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax.errorbar(m1["beta_w"], y + 0.12, xerr=1.96 * m1["se_w"], fmt="o", color=COL_WITHIN, capsize=3, label="Within-patient (+0.10 density)")
    ax.errorbar(m1["beta_b"], y - 0.12, xerr=1.96 * m1["se_b"], fmt="s", color=COL_BETWEEN, capsize=3, label="Between-patient (+0.10 density)")
    ax.set_yticks(y)
    ax.set_yticklabels(["Total 6h AF (min)", "Index Remaining AF (min)", "Recurrent AF (min)"])
    ax.set_xlabel("Adjusted difference in 6h AF minutes per +0.10 density (95% CI)")
    ax.set_title("3. Opposite Index vs Recurrent Effects Cancel in Total 6h Exposure", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_index_vs_recurrent_cancellation.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Prediction MAE
    p_loco = pred[(pred["split_type"] == "leave_one_cohort_out") & (pred["task"] == "future_af_min_6h")].copy()
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    xp = np.arange(len(p_loco))
    ax.bar(xp, p_loco["mae_min"], color=COL_BAYES)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_loco["model"], rotation=25, ha="right")
    ax.set_ylabel("LOCO MAE (minutes in 6h window)")
    ax.set_title("4. Direct 6h AF Exposure Prediction (435 Episodes, 162 Patients)", loc="left", fontweight="bold")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_exposure_prediction_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: ARC 30s vs 6m discordance
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    xa = np.arange(len(arc))
    ax.bar(xa, arc["n_discordant_recordings"], color=COL_WITHIN)
    for i, r in arc.iterrows():
        ax.text(i, r["n_discordant_recordings"] + 0.5, f"{int(r['n_discordant_recordings'])} recs\n(med {r['median_burden_pct']:.2f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xa)
    ax.set_xticklabels(arc["definition"], rotation=18, ha="right")
    ax.set_ylabel("Recordings >=30s without >=6m episode")
    ax.set_title("5. 30-Second vs 6-Minute Duration Threshold Discordance", loc="left", fontweight="bold")
    ax.set_ylim(0, arc["n_discordant_recordings"].max() * 1.25)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_arc_30s_vs_6m_discordance.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated all 5 clinical endpoint figures.")


if __name__ == "__main__":
    main()
