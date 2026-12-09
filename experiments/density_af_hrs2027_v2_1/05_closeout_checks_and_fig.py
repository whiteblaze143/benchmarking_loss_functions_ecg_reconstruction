#!/home/mithunmanivannan/.venv/bin/python3
"""V2.1 Closeout: Past-only SE/CI check, renewal config archive, and HRS 2027 3-panel figure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_1_DIR = Path(__file__).resolve().parent


def main() -> None:
    # 1. Compute clustered SE/CI for strictly past-only reference sensitivity
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")
    df_all = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    df_all["density_10"] = df_all["density"] * 10.0
    df_all["burden_10"] = df_all["burden"] * 10.0
    df_p = df_all.sort_values(["patient", "onset_sec"]).copy()
    df_p["ep_rank"] = df_p.groupby("patient").cumcount()
    df_p["d_past_mean"] = df_p.groupby("patient")["density_10"].transform(lambda s: s.expanding().mean().shift(1))
    df_p["b_past_mean"] = df_p.groupby("patient")["burden_10"].transform(lambda s: s.expanding().mean().shift(1))
    df_past = df_p[df_p["ep_rank"] >= 1].copy().reset_index(drop=True)
    df_past["d_within_10"] = df_past["density_10"] - df_past["d_past_mean"]
    df_past["d_between_10"] = df_past["d_past_mean"]
    df_past["b_within_10"] = df_past["burden_10"] - df_past["b_past_mean"]
    df_past["b_between_10"] = df_past["b_past_mean"]

    cph_past = CoxPHFitter(penalizer=1e-3).fit(
        df_past[["remaining_sec", "terminated", "patient", "cohort", "b_within_10", "b_between_10", "d_within_10", "d_between_10"]],
        duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True
    )
    past_summary = {}
    for col in ["d_within_10", "d_between_10"]:
        ci = cph_past.confidence_intervals_.loc[col]
        past_summary[col] = dict(
            hr=float(np.exp(cph_past.params_[col])),
            ci_low=float(np.exp(ci.iloc[0])),
            ci_high=float(np.exp(ci.iloc[1])),
            p=float(cph_past.summary.loc[col, "p"]),
        )
    print(f"Past-only sensitivity (n={len(df_past)}, pts={df_past['patient'].nunique()}):", past_summary)

    # 2. Archive Renewal Simulation Configuration
    renewal_cfg = {
        "purpose": "Illustrative null scenario demonstrating that patient-level rate heterogeneity + 6h/6m selection can induce opposing within/between associations without a direct causal effect of density.",
        "not_a_formal_hypothesis_test": True,
        "seed": 2027,
        "n_patients_simulated": 106,
        "cohort_sampling_probs": {"IRIDIA": 0.35, "SHDB": 0.31, "LTAFDB": 0.34},
        "patient_mean_af_min_dist": "lognormal(mu=log(12.0), sigma=0.9)",
        "patient_mean_nonaf_min_dist": "lognormal(mu=log(25.0), sigma=0.9)",
        "episode_duration_dist": "weibull(k=0.75) * mu_af * 60s (independent of prior history)",
        "gap_duration_dist": "exponential(mu_sr * 60s)",
        "recording_duration_sec": 86400.0,
        "eligibility_pipeline": "onset >= 21600s, dur > 360s, 0 < af_6h < 21600s",
    }
    (V2_1_DIR / "renewal_simulation_config.json").write_text(json.dumps(renewal_cfg, indent=2), encoding="utf-8")

    # 3. Verify Exact HRS 2027 Abstract Character Count (<= 2500 chars incl spaces, excl title)
    abstract_title = "Does Atrial Fibrillation Density Reflect Episode Persistence? A Within- and Between-Patient Analysis of Continuous Ambulatory ECG"
    abstract_body = (
        "Background: Atrial fibrillation (AF) density quantifies the temporal concentration of AF beyond cumulative burden. "
        "Whether density reflects a patient-level propensity for sustained AF or dynamic changes in episode termination remains unclear.\n"
        "Objective: To characterize within- and between-patient associations of AF density with subsequent termination and assess its incremental predictive value.\n"
        "Methods: We analyzed 349 ambulatory ECG recordings from three annotated Holter cohorts. "
        "Known-onset AF episodes with six-hour preceding rhythm observation were landmarked at six minutes (618 episodes; 201 patients). "
        "Cohort-stratified contextual Cox models separated within- and between-patient density and burden associations. "
        "Sensitivity analyses examined episode definitions and cohort heterogeneity. "
        "Alternating renewal simulations assessed whether associations could arise without a direct density effect. "
        "Discrete-time survival models, LightGBM and SurvivalPFN evaluated one-hour termination prediction using leave-one-cohort-out validation.\n"
        "Results: Among 452 episodes with defined density (106 patients), higher density was associated with slower termination after adjusting for burden (HR 0.946 per 0.10 increase; 95% CI 0.899-0.996). "
        "Contextual decomposition revealed opposing associations: between-patient HR 0.844 (95% CI 0.772-0.922) and within-patient HR 1.076 (95% CI 1.015-1.140; difference p<0.001). "
        "The within-patient association attenuated after excluding LTAFDB (HR 0.999, 95% CI 0.949-1.051). "
        "Renewal simulation without a direct density effect reproduced differing associations (between-patient HR 0.698; within-patient HR 1.027). "
        "Adding density to conventional episode history did not improve macro-averaged discrimination across discrete-time survival models (AUROC 0.678 vs 0.661), LightGBM (0.701 vs 0.680) or SurvivalPFN (0.699 vs 0.694).\n"
        "Conclusion: AF density has distinct within- and between-patient associations with episode termination, partly reproducible through heterogeneous rhythm dynamics without a direct density effect. "
        "Its incremental predictive value beyond conventional episode history was limited. These findings caution against interpreting AF density as a uniform marker of AF persistence."
    )
    print(f"Abstract body character count (incl. spaces, excl. title): {len(abstract_body)} / 2500")
    assert len(abstract_body) <= 2500, "Abstract exceeds 2500 characters!"

    # 4. Generate Recommended HRS 2027 3-Panel Submission Figure
    plt.rcParams.update({
        "font.size": 9.2, "axes.titlesize": 10.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    })
    wb = pd.read_csv(V2_1_DIR / "within_between_reconciliation.csv").set_index("analysis")
    val_df = pd.read_csv(V2_1_DIR / "hawkes_p_corrected_validation.csv")
    sub_ml = val_df[(val_df["split_type"] == "leave_one_cohort_out") & (val_df["weighting"] == "episode_weighted")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Same burden (~25%), different temporal organization (Illustrative)
    ax = axes[0]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 3.2)
    ax.set_yticks([0.8, 2.2])
    ax.set_yticklabels(["Concentrated\n(High Density)", "Dispersed\n(Low Density)"])
    ax.set_xlabel("Preceding Observation Window (Hours)")
    ax.set_title("A. Same ~25% Burden, Different Organization")
    # Dispersed: 6 x 0.25h episodes spread across 6h
    for x0 in [0.2, 1.15, 2.1, 3.05, 4.0, 4.95]:
        ax.add_patch(patches.Rectangle((x0, 1.9), 0.25, 0.6, color="#2b6cb0", alpha=0.85))
    ax.add_patch(patches.Rectangle((0, 1.9), 6.0, 0.6, fill=False, edgecolor="#cbd5e0", lw=1.0))
    # Concentrated: 1.5h consolidated block
    ax.add_patch(patches.Rectangle((4.1, 0.5), 1.5, 0.6, color="#c53030", alpha=0.85))
    ax.add_patch(patches.Rectangle((0, 0.5), 6.0, 0.6, fill=False, edgecolor="#cbd5e0", lw=1.0))
    ax.text(3.0, 2.65, "6 × 15 min AF = 25% Burden", ha="center", fontsize=8.0, color="#2b6cb0")
    ax.text(3.0, 1.25, "1 × 90 min AF = 25% Burden", ha="center", fontsize=8.0, color="#c53030")
    ax.spines["left"].set_visible(False)

    # Panel B: Observed Within-Between Association Reversal
    ax = axes[1]
    items = [
        ("Full Cohort (106 pts) — Between", wb.loc["01_Full_Cohort_PHReg_Efron", "d_between_10_hr"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_between_10_lo"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_between_10_hi"], "#c53030"),
        ("Excl. LTAFDB (70 pts) — Between", wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_between_10_hr"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_between_10_lo"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_between_10_hi"], "#dd6b20"),
        ("Renewal Null Sim — Between", wb.loc["Renewal_Null_Simulation_106pts", "d_between_10_hr"], wb.loc["Renewal_Null_Simulation_106pts", "d_between_10_lo"], wb.loc["Renewal_Null_Simulation_106pts", "d_between_10_hi"], "#718096"),
        ("Full Cohort (106 pts) — Within", wb.loc["01_Full_Cohort_PHReg_Efron", "d_within_10_hr"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_within_10_lo"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_within_10_hi"], "#2b6cb0"),
        ("Excl. LTAFDB (70 pts) — Within", wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_within_10_hr"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_within_10_lo"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_within_10_hi"], "#00b5d8"),
        ("Renewal Null Sim — Within", wb.loc["Renewal_Null_Simulation_106pts", "d_within_10_hr"], wb.loc["Renewal_Null_Simulation_106pts", "d_within_10_lo"], wb.loc["Renewal_Null_Simulation_106pts", "d_within_10_hi"], "#718096"),
    ]
    yp = np.arange(len(items))[::-1]
    ax.axvline(1.0, color="black", ls="--", lw=1.0, alpha=0.7)
    for yi, (lbl, hr, lo, hi, col) in zip(yp, items):
        ax.errorbar(hr, yi, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=5.5)
        ax.text(max(hi, 1.02) + 0.01, yi, f"{hr:.3f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=7.6)
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in items])
    ax.set_xlim(0.60, 1.32)
    ax.set_xlabel("Termination HR per +0.10 Density (95% CI)")
    ax.set_title("B. Within–Between Association Reversal")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    # Panel C: Predictive Value of Adding AF Density (LOCO Macro AUROC)
    ax = axes[2]
    groups = [
        ("Burden", "ArmB_Burden", "ArmC_Burden_Density"),
        ("Conv. History", "ArmD_ConvHistory", "ArmE_ConvHistory_Density"),
        ("Burden + Hawkes", "ArmH_Burden_HawkesP_Corr", "ArmI_Burden_HawkesP_Corr_Density"),
    ]
    models = [("DiscreteLogit", "#2b6cb0"), ("LightGBM", "#2f855a"), ("SurvivalPFN", "#805ad5")]
    x = np.arange(len(groups))
    w = 0.13
    for mi, (mod, col) in enumerate(models):
        v_no = [float(sub_ml[(sub_ml["model"] == mod) & (sub_ml["arm"] == g[1])]["auroc_1h"].iloc[0]) for g in groups]
        v_yes = [float(sub_ml[(sub_ml["model"] == mod) & (sub_ml["arm"] == g[2])]["auroc_1h"].iloc[0]) for g in groups]
        offset = (mi - 1.0) * (2.2 * w)
        ax.bar(x + offset - w / 2, v_no, width=w, color=col, alpha=0.45, edgecolor=col, label=f"{mod} (No Density)")
        ax.bar(x + offset + w / 2, v_yes, width=w, color=col, alpha=0.92, label=f"{mod} (+Density)")
    ax.axhline(0.50, color="gray", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0.48, 0.76)
    ax.set_ylabel("Macro 3-Cohort LOCO AUROC")
    ax.set_title("C. Predictive Value of Adding Density")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(frameon=False, ncol=2, fontsize=6.8, loc="upper right")

    fig.savefig(V2_1_DIR / "fig_hrs2027_submission.png", dpi=300)
    fig.savefig(V2_1_DIR / "fig_hrs2027_submission.pdf")
    print("Saved fig_hrs2027_submission.png and .pdf")

    # 5. Generate SHA256SUMS for V2.1 freeze
    lines = []
    for p in sorted(V2_1_DIR.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    (V2_1_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote SHA256SUMS ({len(lines)} files)")


if __name__ == "__main__":
    main()
