#!/home/mithunmanivannan/.venv/bin/python3
"""V2.1 Part D3 & E: Score corrected Arms H/I + generate V2.1 corrective forest/validation figure."""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027_v2"
V2_1_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000


def compute_ipcw(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(df))])
    w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
    return y, w


def main() -> None:
    df = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    p_v2 = pd.concat([pd.read_parquet(V2_DIR / "v2_oof_partA.parquet"), pd.read_parquet(V2_DIR / "v2_oof_survivalpfn.parquet")], ignore_index=True)
    p_hi = pd.concat([pd.read_parquet(V2_1_DIR / "v2_1_oof_hi_partA.parquet"), pd.read_parquet(V2_1_DIR / "v2_1_oof_hi_survivalpfn.parquet")], ignore_index=True)
    preds = pd.concat([p_v2[p_v2["arm"].isin(["ArmB_Burden", "ArmC_Burden_Density", "ArmD_ConvHistory", "ArmE_ConvHistory_Density"])], p_hi], ignore_index=True)

    y1h, w1h = compute_ipcw(df, 3600.0)
    cohorts = ["IRIDIA", "SHDB", "LTAFDB"]

    val_rows = []
    for (split_type, arm, model), g in preds.groupby(["split_type", "arm", "model"]):
        sub = g.sort_values("row_idx").reset_index(drop=True)
        p1h = np.clip(sub["p_term_1h"].to_numpy(float), 1e-6, 1 - 1e-6)
        for weighting in ["episode_weighted", "patient_weighted"]:
            aucs, brs = [], []
            for coh in cohorts:
                cm = (df["cohort"].to_numpy() == coh)
                if weighting == "patient_weighted":
                    sub_pts = df.loc[cm, "patient"]
                    bw = np.zeros(len(df))
                    bw[cm] = 1.0 / sub_pts.map(sub_pts.value_counts()).to_numpy(float)
                else:
                    bw = np.ones(len(df))
                m = cm & ((w1h * bw) > 0)
                wt = (w1h * bw)[m]
                aucs.append(float(roc_auc_score(y1h[m], p1h[m], sample_weight=wt)))
                brs.append(float(np.average((y1h[m] - p1h[m]) ** 2, weights=wt)))
            val_rows.append(dict(
                split_type=split_type, arm=arm, model=model, weighting=weighting, cohort="MACRO_3COHORT_MEAN",
                auroc_1h=float(np.mean(aucs)), ipcw_brier_1h=float(np.mean(brs)),
            ))

    # Contrasts: I_Corr vs H_Corr and H_Corr vs B
    rng = np.random.default_rng(SEED)
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in cohorts}
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in df["patient"].unique()}
    boot_rows = []
    for split_type in ["patient_5fold_cv", "leave_one_cohort_out"]:
        for model in ["DiscreteLogit", "LightGBM", "SurvivalPFN"]:
            for cname, a_new, a_base in [
                ("I_vs_H_Corr_Density_Beyond_HawkesP", "ArmI_Burden_HawkesP_Corr_Density", "ArmH_Burden_HawkesP_Corr"),
                ("H_Corr_vs_B_HawkesP_Beyond_Burden", "ArmH_Burden_HawkesP_Corr", "ArmB_Burden"),
            ]:
                gn = preds[(preds["split_type"] == split_type) & (preds["model"] == model) & (preds["arm"] == a_new)].sort_values("row_idx")
                gb = preds[(preds["split_type"] == split_type) & (preds["model"] == model) & (preds["arm"] == a_base)].sort_values("row_idx")
                pn, pb = gn["p_term_1h"].to_numpy(float), gb["p_term_1h"].to_numpy(float)
                da_c, db_c, obs_da, obs_db = {}, {}, [], []
                for c in cohorts:
                    mc = (df["cohort"].to_numpy() == c) & (w1h > 0)
                    obs_da.append(float(roc_auc_score(y1h[mc], pn[mc], sample_weight=w1h[mc]) - roc_auc_score(y1h[mc], pb[mc], sample_weight=w1h[mc])))
                    obs_db.append(float(np.average((y1h[mc] - pn[mc]) ** 2, weights=w1h[mc]) - np.average((y1h[mc] - pb[mc]) ** 2, weights=w1h[mc])))
                    da_l, db_l = [], []
                    for _ in range(N_BOOT):
                        sp = rng.choice(pts_by_coh[c], size=len(pts_by_coh[c]), replace=True)
                        idx = np.concatenate([pt_to_idx[p] for p in sp])
                        idx = idx[w1h[idx] > 0]
                        if len(np.unique(y1h[idx])) < 2:
                            continue
                        da_l.append(roc_auc_score(y1h[idx], pn[idx], sample_weight=w1h[idx]) - roc_auc_score(y1h[idx], pb[idx], sample_weight=w1h[idx]))
                        db_l.append(np.average((y1h[idx] - pn[idx]) ** 2, weights=w1h[idx]) - np.average((y1h[idx] - pb[idx]) ** 2, weights=w1h[idx]))
                    da_c[c], db_c[c] = da_l, db_l
                nm = min(len(da_c[c]) for c in cohorts)
                mda = np.mean([da_c[c][:nm] for c in cohorts], axis=0)
                mdb = np.mean([db_c[c][:nm] for c in cohorts], axis=0)
                boot_rows.append(dict(
                    split_type=split_type, model=model, contrast=cname, cohort="MACRO_3COHORT_MEAN",
                    delta_auroc=float(np.mean(obs_da)),
                    delta_auroc_ci_low=float(np.percentile(mda, 2.5)),
                    delta_auroc_ci_high=float(np.percentile(mda, 97.5)),
                    delta_brier=float(np.mean(obs_db)),
                    delta_brier_ci_low=float(np.percentile(mdb, 2.5)),
                    delta_brier_ci_high=float(np.percentile(mdb, 97.5)),
                ))

    val_df = pd.DataFrame(val_rows)
    boot_df = pd.DataFrame(boot_rows)
    val_df.to_csv(V2_1_DIR / "hawkes_p_corrected_validation.csv", index=False)
    boot_df.to_csv(V2_1_DIR / "hawkes_p_corrected_contrasts.csv", index=False)

    print("=== V2.1 Corrected Hawkes-P Arms (LOCO Macro 3-Cohort Mean, Episode-Weighted) ===")
    print(val_df[(val_df["split_type"] == "leave_one_cohort_out") & (val_df["weighting"] == "episode_weighted")][["arm", "model", "auroc_1h", "ipcw_brier_1h"]].to_string(index=False))
    print("\n=== V2.1 Corrected Hawkes-P Macro Bootstrap Contrasts (LOCO) ===")
    print(boot_df[boot_df["split_type"] == "leave_one_cohort_out"][["model", "contrast", "delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high", "delta_brier", "delta_brier_ci_low", "delta_brier_ci_high"]].to_string(index=False))

    # ------------------------------------------------------------------
    # Generate V2.1 Corrective Figure (3 panels)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 9.2, "axes.titlesize": 10.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    })
    wb = pd.read_csv(V2_1_DIR / "within_between_reconciliation.csv").set_index("analysis")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Within- vs Between-Patient Sensitivity & Cohort Heterogeneity
    ax = axes[0]
    items = [
        ("Full Cohort (106 pts) — Between", wb.loc["01_Full_Cohort_PHReg_Efron", "d_between_10_hr"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_between_10_lo"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_between_10_hi"], "#c53030"),
        ("Excl. LTAFDB (70 pts) — Between", wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_between_10_hr"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_between_10_lo"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_between_10_hi"], "#dd6b20"),
        ("Renewal Null Sim (105 pts) — Between", wb.loc["Renewal_Null_Simulation_106pts", "d_between_10_hr"], wb.loc["Renewal_Null_Simulation_106pts", "d_between_10_lo"], wb.loc["Renewal_Null_Simulation_106pts", "d_between_10_hi"], "#718096"),
        ("Full Cohort (106 pts) — Within", wb.loc["01_Full_Cohort_PHReg_Efron", "d_within_10_hr"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_within_10_lo"], wb.loc["01_Full_Cohort_PHReg_Efron", "d_within_10_hi"], "#2b6cb0"),
        ("LTAFDB Only (36 pts) — Within", wb.loc["05_CohortOnly_LTAFDB", "d_within_10_hr"], wb.loc["05_CohortOnly_LTAFDB", "d_within_10_lo"], wb.loc["05_CohortOnly_LTAFDB", "d_within_10_hi"], "#3182ce"),
        ("Excl. LTAFDB (70 pts) — Within", wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_within_10_hr"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_within_10_lo"], wb.loc["02_Excl_LTAFDB_PHReg_Efron", "d_within_10_hi"], "#00b5d8"),
        ("Renewal Null Sim (105 pts) — Within", wb.loc["Renewal_Null_Simulation_106pts", "d_within_10_hr"], wb.loc["Renewal_Null_Simulation_106pts", "d_within_10_lo"], wb.loc["Renewal_Null_Simulation_106pts", "d_within_10_hi"], "#718096"),
    ]
    yp = np.arange(len(items))[::-1]
    ax.axvline(1.0, color="black", ls="--", lw=1.0, alpha=0.7)
    for yi, (lbl, hr, lo, hi, col) in zip(yp, items):
        ax.errorbar(hr, yi, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=5.5)
        ax.text(max(hi, 1.02) + 0.01, yi, f"{hr:.3f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=7.5)
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in items])
    ax.set_xlim(0.60, 1.38)
    ax.set_xlabel("Hazard Ratio per +0.10 Density (Wald 95% CI)")
    ax.set_title("A. Within–Between Sensitivity & Null Sim")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    # Panel B: Corrected Hawkes-R & Hawkes-P Audit
    ax = axes[1]
    cats = ["V2 Hawkes-R\n(d=3s, Broken)", "V2.1 Hawkes-R\n(d=0, Valid)", "V2.1 Hawkes-R\n(KS Pass Both)"]
    vals = [46 / 65 * 100, 65 / 65 * 100, 34 / 65 * 100]
    cols = ["#c53030", "#2f855a", "#2b6cb0"]
    bars = ax.bar(cats, vals, color=cols, width=0.55, alpha=0.88)
    for b, v, txt in zip(bars, vals, ["46/65", "65/65", "34/65"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%\n({txt})", ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percentage of Eligible Recordings (%)")
    ax.set_title("B. Hawkes-R Convergence & KS Audit")
    ax.grid(True, axis="y", alpha=0.25, ls="--")

    # Panel C: Corrected Macro 3-Cohort LOCO AUROC
    ax = axes[2]
    arms_c = [
        ("ArmB_Burden", "B: Burden"),
        ("ArmC_Burden_Density", "C: +Density"),
        ("ArmD_ConvHistory", "D: ConvHist"),
        ("ArmE_ConvHistory_Density", "E: +Density"),
        ("ArmH_Burden_HawkesP_Corr", "H: Hawkes-P*"),
        ("ArmI_Burden_HawkesP_Corr_Density", "I: +Density*"),
    ]
    sub_ml = val_df[(val_df["split_type"] == "leave_one_cohort_out") & (val_df["weighting"] == "episode_weighted")]
    xi = np.arange(len(arms_c))
    for mod, col, mk in [("DiscreteLogit", "#2b6cb0", "o"), ("LightGBM", "#2f855a", "^"), ("SurvivalPFN", "#805ad5", "s")]:
        vs = [float(sub_ml[(sub_ml["model"] == mod) & (sub_ml["arm"] == ak)]["auroc_1h"].iloc[0]) for ak, _ in arms_c]
        ax.plot(xi, vs, marker=mk, color=col, lw=1.8, ms=5.5, label=mod)
    ax.axhline(0.50, color="gray", ls=":", lw=1.0)
    ax.set_xticks(xi)
    ax.set_xticklabels([x[1] for x in arms_c], rotation=22, ha="right")
    ax.set_ylim(0.50, 0.74)
    ax.set_ylabel("Macro 3-Cohort Held-Out AUROC (LOCO)")
    ax.set_title("C. Corrected Arms B–E & Hawkes-P*")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="lower right")

    fig.savefig(V2_1_DIR / "fig_v2_1_corrective.png", dpi=300)
    fig.savefig(V2_1_DIR / "fig_v2_1_corrective.pdf")
    print("Saved fig_v2_1_corrective.png and .pdf")


if __name__ == "__main__":
    main()
