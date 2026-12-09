#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 8: Within-patient vs between-patient density survival decomposition (Mundlak & identical support)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 2000


def fit_cph(df: pd.DataFrame, cols: list[str], strata: list[str], weights_col: str | None = None, cluster: str | None = "patient") -> CoxPHFitter:
    use_cols = ["remaining_sec", "terminated"] + list(set(cols + strata + ([cluster] if cluster else []) + ([weights_col] if weights_col else [])))
    work = df[use_cols].copy().reset_index(drop=True)
    cph = CoxPHFitter(penalizer=1e-3)
    cph.fit(
        work,
        duration_col="remaining_sec",
        event_col="terminated",
        strata=strata if strata else None,
        weights_col=weights_col,
        cluster_col=cluster,
        robust=True,
    )
    return cph


def extract_hr(cph: CoxPHFitter, col: str) -> tuple[float, float, float, float, float, float]:
    beta = float(cph.params_[col])
    se = float(cph.standard_errors_[col])
    ci = cph.confidence_intervals_.loc[col]
    p = float(cph.summary.loc[col, "p"])
    return beta, se, float(np.exp(beta)), float(np.exp(ci.iloc[0])), float(np.exp(ci.iloc[1])), p


def main() -> None:
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")
    df_all = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    df_all["density_10"] = df_all["density"] * 10.0
    df_all["burden_10"] = df_all["burden"] * 10.0

    # Patient-stratified eligible population (>=2 episodes, std(density)>0.01, >=1 event)
    pt_stats = df_all.groupby("patient").agg(
        n=("run_id", "size"),
        d_std=("density", "std"),
        ev=("terminated", "sum"),
    )
    strat_pts = pt_stats[(pt_stats["n"] >= 2) & (pt_stats["d_std"] > 0.01) & (pt_stats["ev"] >= 1)].index
    df_strat = df_all[df_all["patient"].isin(strat_pts)].copy().reset_index(drop=True)

    # Patient weights (1 / n_ep_patient)
    for d in (df_all, df_strat):
        cnt = d["patient"].map(d["patient"].value_counts())
        d["pt_weight"] = 1.0 / cnt.astype(float)
        d["pt_weight"] *= len(d) / d["pt_weight"].sum()

    # Mundlak decomposition (within & between) on df_all and df_strat
    for d in (df_all, df_strat):
        d["d_between_10"] = d.groupby("patient")["density_10"].transform("mean")
        d["d_within_10"] = d["density_10"] - d["d_between_10"]
        d["b_between_10"] = d.groupby("patient")["burden_10"].transform("mean")
        d["b_within_10"] = d["burden_10"] - d["b_between_10"]

    # 1. Identical-support & model sequence A-G
    ident_rows = []
    specs = [
        ("A_Original_Pooled_106pts", df_all, ["burden_10", "density_10"], ["cohort"], None, "patient", "density_10"),
        ("B_Pooled_on_StratSupport_46pts", df_strat, ["burden_10", "density_10"], ["cohort"], None, "patient", "density_10"),
        ("C_PatientStratified_46pts", df_strat, ["burden_10", "density_10"], ["patient"], None, None, "density_10"),
        ("D_CohortStratified_106pts", df_all, ["burden_10", "density_10"], ["cohort"], None, "patient", "density_10"),
        ("E_PatientWeighted_106pts", df_all, ["burden_10", "density_10"], ["cohort"], "pt_weight", "patient", "density_10"),
        ("E2_PatientWeighted_46pts", df_strat, ["burden_10", "density_10"], ["cohort"], "pt_weight", "patient", "density_10"),
    ]
    for name, d, cols, st, wcol, cl, target in specs:
        cph = fit_cph(d, cols, st, wcol, cl)
        beta, se, hr, lo, hi, p = extract_hr(cph, target)
        ident_rows.append(
            dict(
                model=name,
                n_episodes=len(d),
                n_patients=int(d["patient"].nunique()),
                n_events=int(d["terminated"].sum()),
                target_term=target,
                beta=beta,
                se=se,
                hr_per_010=hr,
                ci_low=lo,
                ci_high=hi,
                p_value=p,
            )
        )

    # 2. Contextual Mundlak Models (F on 106 pts, F2 on 46 pts) + Wald test of beta_W - beta_B
    wb_rows = []
    for name, d in [("F_Contextual_Mundlak_106pts", df_all), ("F2_Contextual_Mundlak_46pts", df_strat)]:
        cph = fit_cph(d, ["b_within_10", "b_between_10", "d_within_10", "d_between_10"], ["cohort"], None, "patient")
        bw, sew, hrw, low, hiw, pw = extract_hr(cph, "d_within_10")
        bb, seb, hrb, lob, hib, pb = extract_hr(cph, "d_between_10")
        cov_wb = float(cph.variance_matrix_.loc["d_within_10", "d_between_10"])
        diff = bw - bb
        se_diff = float(np.sqrt(max(sew ** 2 + seb ** 2 - 2.0 * cov_wb, 1e-12)))
        z_diff = diff / se_diff
        from scipy.stats import norm
        p_diff = float(2.0 * (1.0 - norm.cdf(abs(z_diff))))
        wb_rows.append(
            dict(
                analysis=name,
                n_episodes=len(d),
                n_patients=int(d["patient"].nunique()),
                n_events=int(d["terminated"].sum()),
                beta_within=bw,
                se_within=sew,
                hr_within=hrw,
                ci_within_low=low,
                ci_within_high=hiw,
                p_within=pw,
                beta_between=bb,
                se_between=seb,
                hr_between=hrb,
                ci_between_low=lob,
                ci_between_high=hib,
                p_between=pb,
                cov_within_between=cov_wb,
                diff_within_minus_between=diff,
                se_diff=se_diff,
                p_diff_wald=p_diff,
            )
        )
        # Also add F/F2 rows to identical_support_cox_comparisons
        ident_rows.append(dict(model=f"{name}_WITHIN", n_episodes=len(d), n_patients=int(d["patient"].nunique()), n_events=int(d["terminated"].sum()), target_term="d_within_10", beta=bw, se=sew, hr_per_010=hrw, ci_low=low, ci_high=hiw, p_value=pw))
        ident_rows.append(dict(model=f"{name}_BETWEEN", n_episodes=len(d), n_patients=int(d["patient"].nunique()), n_events=int(d["terminated"].sum()), target_term="d_between_10", beta=bb, se=seb, hr_per_010=hrb, ci_low=lob, ci_high=hib, p_value=pb))

    # 3. Model G: Contextual-effects with penalized patient frailty (L2 ridge on patient indicators)
    pt_dummies = pd.get_dummies(df_all["patient"], prefix="pt", drop_first=True, dtype=float)
    work_g = pd.concat([df_all[["remaining_sec", "terminated", "cohort", "b_within_10", "b_between_10", "d_within_10", "d_between_10"]], pt_dummies], axis=1)
    cph_g = CoxPHFitter(penalizer=0.5, l1_ratio=0.0)  # Gaussian/L2 frailty-like shrinkage on patient intercepts
    cph_g.fit(work_g, duration_col="remaining_sec", event_col="terminated", strata=["cohort"], robust=True)
    bw_g, sew_g, hrw_g, low_g, hiw_g, pw_g = extract_hr(cph_g, "d_within_10")
    bb_g, seb_g, hrb_g, lob_g, hib_g, pb_g = extract_hr(cph_g, "d_between_10")
    wb_rows.append(
        dict(
            analysis="G_Contextual_PenalizedFrailty_106pts",
            n_episodes=len(df_all),
            n_patients=int(df_all["patient"].nunique()),
            n_events=int(df_all["terminated"].sum()),
            beta_within=bw_g, se_within=sew_g, hr_within=hrw_g, ci_within_low=low_g, ci_within_high=hiw_g, p_within=pw_g,
            beta_between=bb_g, se_between=seb_g, hr_between=hrb_g, ci_between_low=lob_g, ci_between_high=hib_g, p_between=pb_g,
            cov_within_between=float(cph_g.variance_matrix_.loc["d_within_10", "d_between_10"]),
            diff_within_minus_between=bw_g - bb_g,
            se_diff=np.nan,
            p_diff_wald=np.nan,
        )
    )

    # 4. 2,000 Patient-Cluster Bootstrap Replicates on Mundlak Model (106 pts)
    rng = np.random.default_rng(SEED)
    patients = df_all["patient"].unique()
    pt_to_idx = {p: np.where(df_all["patient"].to_numpy() == p)[0] for p in patients}
    bw_boot, bb_boot, diff_boot = [], [], []
    for _ in range(N_BOOT):
        s_pts = rng.choice(patients, size=len(patients), replace=True)
        # Rename sampled patients so duplicate draws don't merge patient means incorrectly, or keep original patient means?
        # Standard cluster bootstrap resamples patients as clusters with their cluster-level D_between and D_within
        b_idx = np.concatenate([pt_to_idx[p] for p in s_pts])
        bdf = df_all.iloc[b_idx][["remaining_sec", "terminated", "cohort", "b_within_10", "b_between_10", "d_within_10", "d_between_10"]].reset_index(drop=True)
        try:
            cph_b = CoxPHFitter(penalizer=1e-3)
            cph_b.fit(bdf, duration_col="remaining_sec", event_col="terminated", strata=["cohort"])
            bw_i = float(cph_b.params_["d_within_10"])
            bb_i = float(cph_b.params_["d_between_10"])
            bw_boot.append(bw_i)
            bb_boot.append(bb_i)
            diff_boot.append(bw_i - bb_i)
        except Exception:
            continue

    wb_rows[0]["boot2000_hr_within_ci_low"] = float(np.exp(np.percentile(bw_boot, 2.5)))
    wb_rows[0]["boot2000_hr_within_ci_high"] = float(np.exp(np.percentile(bw_boot, 97.5)))
    wb_rows[0]["boot2000_hr_between_ci_low"] = float(np.exp(np.percentile(bb_boot, 2.5)))
    wb_rows[0]["boot2000_hr_between_ci_high"] = float(np.exp(np.percentile(bb_boot, 97.5)))
    wb_rows[0]["boot2000_diff_ci_low"] = float(np.percentile(diff_boot, 2.5))
    wb_rows[0]["boot2000_diff_ci_high"] = float(np.percentile(diff_boot, 97.5))
    wb_rows[0]["boot2000_n_valid"] = len(diff_boot)

    # 5. Cohort-specific Mundlak, Top-3 exclusion, and Leave-One-Patient-Out influence
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        csub = df_all[df_all["cohort"] == coh].copy().reset_index(drop=True)
        if csub["d_within_10"].std() > 1e-3 and csub["terminated"].sum() >= 10:
            cph_c = fit_cph(csub, ["b_within_10", "b_between_10", "d_within_10", "d_between_10"], [], None, "patient")
            bw_c, sew_c, hrw_c, low_c, hiw_c, pw_c = extract_hr(cph_c, "d_within_10")
            bb_c, seb_c, hrb_c, lob_c, hib_c, pb_c = extract_hr(cph_c, "d_between_10")
            wb_rows.append(
                dict(
                    analysis=f"Cohort_{coh}_Mundlak",
                    n_episodes=len(csub),
                    n_patients=int(csub["patient"].nunique()),
                    n_events=int(csub["terminated"].sum()),
                    beta_within=bw_c, se_within=sew_c, hr_within=hrw_c, ci_within_low=low_c, ci_within_high=hiw_c, p_within=pw_c,
                    beta_between=bb_c, se_between=seb_c, hr_between=hrb_c, ci_between_low=lob_c, ci_between_high=hib_c, p_between=pb_c,
                    diff_within_minus_between=bw_c - bb_c,
                )
            )

    top3_pts = df_all["patient"].value_counts().head(3).index
    df_notop3 = df_all[~df_all["patient"].isin(top3_pts)].copy().reset_index(drop=True)
    cph_nt3 = fit_cph(df_notop3, ["b_within_10", "b_between_10", "d_within_10", "d_between_10"], ["cohort"], None, "patient")
    bw_3, sew_3, hrw_3, low_3, hiw_3, pw_3 = extract_hr(cph_nt3, "d_within_10")
    bb_3, seb_3, hrb_3, lob_3, hib_3, pb_3 = extract_hr(cph_nt3, "d_between_10")
    wb_rows.append(
        dict(
            analysis="Exclude_Top3_Contributors_Mundlak",
            n_episodes=len(df_notop3),
            n_patients=int(df_notop3["patient"].nunique()),
            n_events=int(df_notop3["terminated"].sum()),
            beta_within=bw_3, se_within=sew_3, hr_within=hrw_3, ci_within_low=low_3, ci_within_high=hiw_3, p_within=pw_3,
            beta_between=bb_3, se_between=seb_3, hr_between=hrb_3, ci_between_low=lob_3, ci_between_high=hib_3, p_between=pb_3,
            diff_within_minus_between=bw_3 - bb_3,
        )
    )

    pd.DataFrame(ident_rows).to_csv(V2_DIR / "identical_support_cox_comparisons.csv", index=False)
    pd.DataFrame(wb_rows).to_csv(V2_DIR / "within_between_density_models.csv", index=False)

    print("=== Experiment 8: Within-Between Survival Decomposition ===")
    print(f"Patients with >=2 episodes & std(D)>0.01: {len(strat_pts)} / {df_all['patient'].nunique()} "
          f"(std(D)>0.05: {(pt_stats['n']>=2) & (pt_stats['d_std']>0.05) | False})")
    print("Informative within-patient variation counts:",
          f"std>0.01: {int(((pt_stats['n']>=2) & (pt_stats['d_std']>0.01)).sum())},",
          f"std>0.05: {int(((pt_stats['n']>=2) & (pt_stats['d_std']>0.05)).sum())},",
          f"std>0.10: {int(((pt_stats['n']>=2) & (pt_stats['d_std']>0.10)).sum())}")
    print("\nIdentical Support Comparisons:")
    print(pd.DataFrame(ident_rows)[["model", "n_episodes", "n_patients", "hr_per_010", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print("\nMundlak Within vs Between Models:")
    print(pd.DataFrame(wb_rows)[["analysis", "n_episodes", "n_patients", "hr_within", "ci_within_low", "ci_within_high", "p_within", "hr_between", "ci_between_low", "ci_between_high", "p_between", "p_diff_wald"]].to_string(index=False))


if __name__ == "__main__":
    main()
