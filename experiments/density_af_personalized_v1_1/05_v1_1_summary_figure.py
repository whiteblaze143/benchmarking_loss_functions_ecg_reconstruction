#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF V1.1 Part 5: Generate V1.1 3-panel audit figure and verify unified HRS 2027 abstract."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V1_1_DIR = Path(__file__).resolve().parent


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.2, "axes.titlesize": 10.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6, "axes.spines.top": False, "axes.spines.right": False,
    })

    iso = pd.read_csv(V1_1_DIR / "isolated_adaptation_metrics.csv")
    lc = pd.read_csv(V1_1_DIR / "fixed_target_learning_curves.csv")
    tr = pd.read_csv(V1_1_DIR / "ltafdb_independent_transfer.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Isolation of Bayesian Adaptation (LOCO Macro)
    ax = axes[0]
    sub_iso = iso[(iso["split_type"] == "leave_one_cohort_out") & (iso["weighting"] == "episode_weighted")].set_index("model")
    mods = ["Ordinary_PE_NoFrailty", "GammaFrailty_PriorOnly", "GammaFrailty_PosteriorUpdated"]
    lbls = ["Ordinary PE\n(No Frailty)", "Gamma-Frailty\n(Prior Only)", "Gamma-Frailty\n(Posterior Updated)"]
    aucs = [float(sub_iso.loc[m, "auroc_1h"]) for m in mods]
    brs = [float(sub_iso.loc[m, "ipcw_brier_1h"]) for m in mods]
    x = np.arange(len(mods))
    cols = ["#718096", "#dd6b20", "#2b6cb0"]
    bars = ax.bar(x, aucs, color=cols, width=0.52, alpha=0.88)
    for b, a, br in zip(bars, aucs, brs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.008, f"AUC {a:.3f}\n(Brier {br:.3f})", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0.50, 0.79)
    ax.set_ylabel("Macro 3-Cohort LOCO AUROC")
    ax.set_title("A. Isolating Genuine Bayesian Adaptation")
    ax.grid(True, axis="y", alpha=0.25, ls="--")

    # Panel B: Fixed-Target Sequential Learning Curve (n=250 identical targets)
    ax = axes[1]
    xk = np.arange(len(lc))
    y_br = lc["ipcw_brier_1h"].to_numpy(float)
    y_auc = lc["auroc_1h"].to_numpy(float)
    ax.plot(xk, y_br, marker="o", color="#2b6cb0", lw=2.0, ms=6, label="IPCW Brier (↓)")
    ax2 = ax.twinx()
    ax2.plot(xk, y_auc, marker="s", color="#2f855a", lw=2.0, ms=5.5, ls="--", label="AUROC (↑)")
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(xk)
    ax.set_xticklabels(lc["k_prior_ge6m"].astype(str).tolist())
    ax.set_xlabel("Most Recent Prior ≥6-min Episodes (Fixed Targets, n=250)")
    ax.set_ylabel("1-Hour IPCW Brier Score", color="#2b6cb0")
    ax2.set_ylabel("1-Hour AUROC", color="#2f855a")
    ax.set_ylim(0.11, 0.24)
    ax2.set_ylim(0.54, 0.78)
    ax.set_title("B. Fixed-Target Adaptation Learning Curve")
    ax.grid(True, alpha=0.25, ls="--")

    # Panel C: Genuine LTAFDB-Independent External Transfer (IRIDIA <-> SHDB)
    ax = axes[2]
    sub_tr = tr[tr["weighting"] == "episode_weighted"]
    arms_tr = [
        ("01_Ordinary_PE_NoFrailty", "Ordinary PE"),
        ("02_GammaFrailty_PriorOnly", "Prior Only"),
        ("03_GammaFrailty_PosteriorUpdated_F", "Adapted (F)"),
        ("04_GammaFrailty_AbsDensity_G", "+AbsDens (G)"),
        ("06_GammaFrailty_AbsAndRelDensity_I", "+Both (I)"),
    ]
    xt = np.arange(len(arms_tr))
    w = 0.34
    for ti, (t_name, col, lbl) in enumerate([("IRIDIA_to_SHDB", "#2b6cb0", "IRIDIA → SHDB"), ("SHDB_to_IRIDIA", "#805ad5", "SHDB → IRIDIA")]):
        vals = [float(sub_tr[(sub_tr["transfer"] == t_name) & (sub_tr["arm"] == a_k)]["auroc_1h"].iloc[0]) for a_k, _ in arms_tr]
        ax.bar(xt + (ti - 0.5) * w, vals, width=w, color=col, alpha=0.88, label=lbl)
    ax.axhline(0.50, color="gray", ls=":", lw=1.0)
    ax.set_xticks(xt)
    ax.set_xticklabels([x[1] for x in arms_tr], rotation=20, ha="right")
    ax.set_ylim(0.38, 0.75)
    ax.set_ylabel("External Transfer 1-Hour AUROC")
    ax.set_title("C. LTAFDB-Independent External Transfer")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left")

    fig.savefig(V1_1_DIR / "fig_v1_1_audit.png", dpi=300)
    fig.savefig(V1_1_DIR / "fig_v1_1_audit.pdf")
    print("Saved fig_v1_1_audit.png and .pdf")

    # Verify Unified HRS 2027 Abstract (<= 2,500 chars incl spaces, excl title)
    title = "Does Atrial Fibrillation Density Reflect Episode Persistence? A Multicohort Study Using Patient-Adaptive Survival Modeling"
    abstract_body = (
        "Background: Atrial fibrillation (AF) density quantifies temporal concentration beyond cumulative burden, yet whether it reflects patient-level persistence or dynamic termination propensity remains unclear.\n"
        "Objective: To decompose within- and between-patient AF density associations with episode termination and test whether density adds predictive value beyond patient-adaptive survival modeling.\n"
        "Methods: We analyzed 349 ambulatory ECG recordings from IRIDIA-AF, SHDB-AF, and LTAFDB. Known-onset AF episodes with 6-hour preceding rhythm history were landmarked at 6 minutes (618 episodes; 201 patients). "
        "Contextual Cox models separated within- and between-patient density associations. A causal Bayesian Gamma-frailty piecewise-exponential model updated patient termination propensity sequentially from prior observed episodes, "
        "and was compared against ordinary survival, LightGBM, SurvivalPFN, and a compact GRU under leave-one-cohort-out (LOCO) validation.\n"
        "Results: Among 452 episodes with defined density (106 patients), higher burden-adjusted density associated with slower termination (HR 0.946 per +0.10, 95% CI 0.899-0.996). "
        "Contextual decomposition revealed opposing associations: between-patient HR 0.844 (0.772-0.922) vs within-patient HR 1.076 (1.015-1.140; p<0.001), though within-patient reversal attenuated without LTAFDB (HR 0.999). "
        "In LOCO validation, Bayesian posterior adaptation improved macro AUROC from 0.629 (prior-only) and 0.669 (ordinary survival) to 0.714 (Brier 0.1915 vs 0.2065, p<0.05), performing comparably to LightGBM (0.701), SurvivalPFN (0.699), and GRU (0.702), "
        "and transferring bidirectionally without LTAFDB (IRIDIA->SHDB AUROC 0.671; SHDB->IRIDIA 0.659). On identical 5+-prior-episode targets (n=250), Brier fell monotonically from 0.221 (0 prior) to 0.135 (3 prior). "
        "Adding absolute or patient-relative density to the Bayesian adaptive model did not improve prediction (AUROC 0.683-0.695 vs 0.714).\n"
        "Conclusion: AF density exhibits distinct between- and cohort-dependent within-patient associations with termination, but adds no consistent predictive value once patient-specific termination propensity is sequentially learned."
    )
    print(f"Unified HRS 2027 Abstract body character count: {len(abstract_body)} / 2500")
    assert len(abstract_body) <= 2500, f"Too long: {len(abstract_body)}"


if __name__ == "__main__":
    main()
