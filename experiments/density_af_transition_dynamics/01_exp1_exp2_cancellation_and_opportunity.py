#!/home/mithunmanivannan/.venv/bin/python3
"""
Experiments 1 & 2: Validate Exposure Cancellation (2,000-rep joint patient bootstrap)
and Separate Recurrence Opportunity from Recurrence Propensity (R, fixed post-offset
occupancy A_post_60 / A_post_360, and state-specific Poisson/NB transition rates).
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, pearsonr, spearmanr

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics"
SEED = 2027
N_BOOT = 2000


def clip_sum(clips, t0, t1):
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def main():
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()

    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    p1 = exp_df[exp_df["active_af_at_landmark"]].copy()
    p3 = p1[p1["complete_6h"] & p1["w6h_density"].notna()].copy().reset_index(drop=True)

    # =========================================================================
    # EXP 1.1: Row-level exposure identity audit on P3
    # =========================================================================
    p3["Y_T"] = p3["future_af_min_6h"].astype(float)
    p3["Y_I"] = p3["future_index_rem_min_6h"].astype(float)
    p3["Y_R"] = p3["future_recurrent_af_min_6h"].astype(float)
    # F = time from landmark to first qualifying index offset, truncated at 6h (360 min)
    p3["F_min"] = np.where(p3["terminated"], np.minimum(p3["remaining_sec"].astype(float) / 60.0, 360.0), 360.0)
    p3["R_min"] = np.maximum(0.0, 360.0 - p3["F_min"])
    p3["diff_YT_YI_YR"] = p3["Y_T"] - (p3["Y_I"] + p3["Y_R"])

    max_id_err = float(np.max(np.abs(p3["diff_YT_YI_YR"])))
    assert max_id_err < 1e-9, f"Identity failed: {max_id_err}"
    assert (p3["Y_R"] <= p3["R_min"] + 1e-6).all(), "Y_R > R_min!"
    p3[["cohort", "record", "patient", "run_id", "onset_sec", "offset_sec", "w6h_density", "w6h_burden",
        "Y_T", "Y_I", "Y_R", "F_min", "R_min", "diff_YT_YI_YR"]].to_parquet(OUT_DIR / "exposure_identity_audit.parquet", index=False)
    print(f"Exp 1.1 Identity audit PASSED: N={len(p3)}, max|Y_T-(Y_I+Y_R)|={max_id_err:.2e}")

    # =========================================================================
    # EXP 1.2 & 1.3: Contextual regressions & 2,000-rep joint patient bootstrap
    # =========================================================================
    pt = p3.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    p3["D_W"] = (p3["w6h_density"] - pt["w6h_density"]) * 10.0
    p3["D_B"] = pt["w6h_density"] * 10.0
    p3["B_W"] = (p3["w6h_burden"] - pt["w6h_burden"]) * 10.0
    p3["B_B"] = pt["w6h_burden"] * 10.0
    coh_d = pd.get_dummies(p3["cohort"], drop_first=True, dtype=float)
    X_mat = pd.concat([pd.Series(1.0, index=p3.index), p3[["D_W", "D_B", "B_W", "B_B"]], coh_d], axis=1).values

    fit_I = sm.OLS(p3["Y_I"].values, X_mat).fit(cov_type="cluster", cov_kwds={"groups": p3["patient"].values})
    fit_R = sm.OLS(p3["Y_R"].values, X_mat).fit(cov_type="cluster", cov_kwds={"groups": p3["patient"].values})
    fit_T = sm.OLS(p3["Y_T"].values, X_mat).fit(cov_type="cluster", cov_kwds={"groups": p3["patient"].values})

    # 2,000-rep joint patient bootstrap stratified by cohort
    rng = np.random.default_rng(SEED)
    cohs = sorted(p3["cohort"].unique())
    pts_by_c = {c: p3.loc[p3["cohort"] == c, "patient"].unique() for c in cohs}
    pt_idx = {p: np.where(p3["patient"].values == p)[0] for p in p3["patient"].unique()}
    boot_vecs = []
    for _ in range(N_BOOT):
        bi, pids = [], []
        k_pt = 0
        for c in cohs:
            for pt_id in rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True):
                ix = pt_idx[pt_id]
                bi.extend(ix)
                pids.extend([k_pt] * len(ix))
                k_pt += 1
        bi = np.array(bi, dtype=int)
        db = p3.iloc[bi].copy()
        db["b_pt"] = pids
        ptb = db.groupby("b_pt")[["w6h_density", "w6h_burden"]].transform("mean")
        Xb = np.column_stack([
            np.ones(len(db)),
            (db["w6h_density"] - ptb["w6h_density"]) * 10.0, ptb["w6h_density"] * 10.0,
            (db["w6h_burden"] - ptb["w6h_burden"]) * 10.0, ptb["w6h_burden"] * 10.0,
            pd.get_dummies(db["cohort"], drop_first=True, dtype=float).reindex(columns=coh_d.columns, fill_value=0.0).values,
        ])
        bI = np.linalg.lstsq(Xb, db["Y_I"].values, rcond=None)[0]
        bR = np.linalg.lstsq(Xb, db["Y_R"].values, rcond=None)[0]
        bT = np.linalg.lstsq(Xb, db["Y_T"].values, rcond=None)[0]
        boot_vecs.append([bI[1], bR[1], bT[1], bI[2], bR[2], bT[2]])  # W then B
    bv = np.array(boot_vecs)  # (N_BOOT, 6)

    joint_rows = []
    for col_i, (nm, est, se_cl) in enumerate([
        ("beta_I_within", fit_I.params[1], fit_I.bse[1]),
        ("beta_R_within", fit_R.params[1], fit_R.bse[1]),
        ("beta_T_within", fit_T.params[1], fit_T.bse[1]),
        ("beta_I_between", fit_I.params[2], fit_I.bse[2]),
        ("beta_R_between", fit_R.params[2], fit_R.bse[2]),
        ("beta_T_between", fit_T.params[2], fit_T.bse[2]),
    ]):
        joint_rows.append({
            "parameter": nm, "estimate": float(est), "se_clustered": float(se_cl),
            "ci95_cl_lo": float(est - 1.96 * se_cl), "ci95_cl_hi": float(est + 1.96 * se_cl),
            "ci95_boot_lo": float(np.percentile(bv[:, col_i], 2.5)),
            "ci95_boot_hi": float(np.percentile(bv[:, col_i], 97.5)),
        })
    # Add beta_I - beta_R
    for lbl, d_est, arr in [
        ("beta_I_minus_R_within", fit_I.params[1] - fit_R.params[1], bv[:, 0] - bv[:, 1]),
        ("beta_I_minus_R_between", fit_I.params[2] - fit_R.params[2], bv[:, 3] - bv[:, 4]),
    ]:
        joint_rows.append({
            "parameter": lbl, "estimate": float(d_est), "se_clustered": float(np.std(arr)),
            "ci95_cl_lo": np.nan, "ci95_cl_hi": np.nan,
            "ci95_boot_lo": float(np.percentile(arr, 2.5)), "ci95_boot_hi": float(np.percentile(arr, 97.5)),
        })
    pd.DataFrame(joint_rows).to_csv(OUT_DIR / "joint_exposure_coefficients.csv", index=False)

    cov_mat = pd.DataFrame(np.cov(bv, rowvar=False),
                           index=["I_W", "R_W", "T_W", "I_B", "R_B", "T_B"],
                           columns=["I_W", "R_W", "T_W", "I_B", "R_B", "T_B"])
    cov_mat.to_csv(OUT_DIR / "exposure_coefficient_covariance.csv")
    print("Exp 1.3 Joint coefficients:\n", pd.DataFrame(joint_rows)[["parameter", "estimate", "ci95_boot_lo", "ci95_boot_hi"]].to_string(index=False))

    # =========================================================================
    # EXP 2.1: Remaining calendar opportunity R
    # =========================================================================
    fit_R_opp = sm.OLS(p3["R_min"].values, X_mat).fit(cov_type="cluster", cov_kwds={"groups": p3["patient"].values})
    corr_R_YR_p, _ = pearsonr(p3["R_min"], p3["Y_R"])
    corr_R_YR_s, _ = spearmanr(p3["R_min"], p3["Y_R"])
    opp_df = pd.DataFrame([{
        "n_ep": len(p3), "n_pt": int(p3["patient"].nunique()),
        "R_median_min": float(p3["R_min"].median()), "R_iqr": f"{p3['R_min'].quantile(0.25):.1f}-{p3['R_min'].quantile(0.75):.1f}",
        "frac_R_eq_0": float((p3["R_min"] <= 1e-6).mean()),
        "pearson_R_YR": float(corr_R_YR_p), "spearman_R_YR": float(corr_R_YR_s),
        "beta_D_W_on_R_min": float(fit_R_opp.params[1]), "p_D_W_on_R": float(fit_R_opp.pvalues[1]),
        "beta_D_B_on_R_min": float(fit_R_opp.params[2]), "p_D_B_on_R": float(fit_R_opp.pvalues[2]),
    }])
    opp_df.to_csv(OUT_DIR / "postoffset_opportunity_analysis.csv", index=False)
    print("\nExp 2.1 Opportunity R:\n", opp_df.to_string(index=False))

    # =========================================================================
    # EXP 2.2: Fixed-horizon post-offset occupancy (A_post_60 & A_post_360)
    # =========================================================================
    p6m = p1[p1["w6h_density"].notna() & p1["terminated"]].copy().reset_index(drop=True)
    post_rows = []
    for _, r in p6m.iterrows():
        coh, rec = r["cohort"], r["record"]
        t_off = float(r["offset_sec"])
        rec_end = float(rec_ends[(coh, rec)])
        g = ri_by_rec[(coh, rec)]
        af_c = list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
        unk_c = list(zip(g[g["rhythm"] == "unknown"]["start_sec"].values, g[g["rhythm"] == "unknown"]["end_sec"].values))
        row_p = dict(r)
        for H_m in [60, 360]:
            t1 = t_off + H_m * 60.0
            unk_t = clip_sum(unk_c, t_off, min(t1, rec_end)) + max(0.0, t1 - rec_end)
            row_p[f"comp_post_{H_m}"] = (unk_t <= 1e-6)
            row_p[f"A_post_{H_m}"] = clip_sum(af_c, t_off, min(t1, rec_end)) / 60.0
        row_p["log_just_term_dur"] = float(np.log1p(r["dur_sec"]))
        post_rows.append(row_p)
    post_df = pd.DataFrame(post_rows)

    post_res = []
    for H_m in [60, 360]:
        sub = post_df[post_df[f"comp_post_{H_m}"]].copy().reset_index(drop=True)
        pt_s = sub.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
        sub["D_W"] = (sub["w6h_density"] - pt_s["w6h_density"]) * 10.0
        sub["D_B"] = pt_s["w6h_density"] * 10.0
        sub["B_W"] = (sub["w6h_burden"] - pt_s["w6h_burden"]) * 10.0
        sub["B_B"] = pt_s["w6h_burden"] * 10.0
        cd = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
        for adj_lbl, extra in [("burden_only", []), ("plus_log_just_term_dur", ["log_just_term_dur"])]:
            X_p = pd.concat([pd.Series(1.0, index=sub.index), sub[["D_W", "D_B", "B_W", "B_B"] + extra], cd], axis=1).values
            m_p = sm.OLS(sub[f"A_post_{H_m}"].values, X_p).fit(cov_type="cluster", cov_kwds={"groups": sub["patient"].values})
            post_res.append({
                "horizon_min": H_m, "adjustment": adj_lbl, "n_ep": len(sub), "n_pt": int(sub["patient"].nunique()),
                "mean_A_post": float(sub[f"A_post_{H_m}"].mean()),
                "beta_D_W": float(m_p.params[1]), "se_W": float(m_p.bse[1]), "p_W": float(m_p.pvalues[1]),
                "beta_D_B": float(m_p.params[2]), "se_B": float(m_p.bse[2]), "p_B": float(m_p.pvalues[2]),
            })
    pd.DataFrame(post_res).to_csv(OUT_DIR / "fixed_postoffset_occupancy_models.csv", index=False)
    print("\nExp 2.2 Fixed post-offset occupancy:\n", pd.DataFrame(post_res).to_string(index=False))

    # =========================================================================
    # EXP 2.3 & 2.4: State-specific initiation & termination Poisson/NB rates
    # =========================================================================
    # Count raw transitions and harmonized transitions in [t_L, t_L + 6h) on P3
    n_init_raw, n_term_raw, n_init_harm, n_term_harm = [], [], [], []
    af_h_raw, nonaf_h_raw = [], []
    for _, r in p3.iterrows():
        coh, rec = r["cohort"], r["record"]
        tL, t1 = float(r["onset_sec"]) + 360.0, float(r["onset_sec"]) + 360.0 + 21600.0
        g = ri_by_rec[(coh, rec)]
        af_s = clip_sum(list(zip(g[g["rhythm"] == "AF"]["start_sec"], g[g["rhythm"] == "AF"]["end_sec"])), tL, t1)
        na_s = clip_sum(list(zip(g[g["rhythm"] == "nonAF"]["start_sec"], g[g["rhythm"] == "nonAF"]["end_sec"])), tL, t1)
        af_h_raw.append(af_s / 3600.0)
        nonaf_h_raw.append(na_s / 3600.0)
        # Raw transitions inside (tL, t1)
        sub_g = g[(g["end_sec"] > tL) & (g["start_sec"] < t1)].reset_index(drop=True)
        rhy_seq = sub_g["rhythm"].values
        n_init_raw.append(int(np.sum((rhy_seq[1:] == "AF") & (rhy_seq[:-1] == "nonAF"))))
        n_term_raw.append(int(np.sum((rhy_seq[1:] == "nonAF") & (rhy_seq[:-1] == "AF"))))
        # Harmonized transitions from runs_g0
        gr = runs_by_rec[(coh, rec)]
        n_init_harm.append(int(((gr["onset_sec"] > tL) & (gr["onset_sec"] < t1) & (~gr["boundary_censored_start"])).sum()))
        n_term_harm.append(int(((gr["offset_sec"] > tL) & (gr["offset_sec"] < t1) & (~gr["boundary_censored_end"])).sum()))

    p3["af_h"] = af_h_raw
    p3["nonaf_h"] = nonaf_h_raw
    p3["n_init_raw"] = n_init_raw
    p3["n_term_raw"] = n_term_raw
    p3["n_init_harm"] = n_init_harm
    p3["n_term_harm"] = n_term_harm

    rate_rows = []
    conv_extra = ["w6h_log_runs", "w6h_log_recency", "log_exact_last_dur"]
    for tr_type, cnt_col, exp_col in [
        ("initiation_raw", "n_init_raw", "nonaf_h"),
        ("termination_raw", "n_term_raw", "af_h"),
        ("initiation_harm", "n_init_harm", "nonaf_h"),
        ("termination_harm", "n_term_harm", "af_h"),
    ]:
        sub = p3[p3[exp_col] > 1e-6].copy().reset_index(drop=True)
        n_zero = int((p3[exp_col] <= 1e-6).sum())
        pt_s = sub.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
        sub["D_W"] = (sub["w6h_density"] - pt_s["w6h_density"]) * 10.0
        sub["D_B"] = pt_s["w6h_density"] * 10.0
        sub["B_W"] = (sub["w6h_burden"] - pt_s["w6h_burden"]) * 10.0
        sub["B_B"] = pt_s["w6h_burden"] * 10.0
        cd = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
        off_v = np.log(sub[exp_col].values)
        for adj_lbl, ex in [("burden_only", []), ("conv_history_adj", conv_extra)]:
            Xr = pd.concat([pd.Series(1.0, index=sub.index), sub[["D_W", "D_B", "B_W", "B_B"] + ex], cd], axis=1).values
            gp = sm.GLM(sub[cnt_col].values, Xr, family=sm.families.Poisson(), offset=off_v).fit(
                cov_type="cluster", cov_kwds={"groups": sub["patient"].values}
            )
            gnb = sm.GLM(sub[cnt_col].values, Xr, family=sm.families.NegativeBinomial(alpha=1.0), offset=off_v).fit(
                cov_type="cluster", cov_kwds={"groups": sub["patient"].values}
            )
            rate_rows.append({
                "transition": tr_type, "adjustment": adj_lbl, "n_ep": len(sub), "n_zero_exposure_excl": n_zero,
                "n_pt": int(sub["patient"].nunique()), "total_events": int(sub[cnt_col].sum()),
                "irr_W_poisson": float(np.exp(gp.params[1])), "p_W_poisson": float(gp.pvalues[1]),
                "irr_B_poisson": float(np.exp(gp.params[2])), "p_B_poisson": float(gp.pvalues[2]),
                "irr_W_negbin": float(np.exp(gnb.params[1])), "p_W_negbin": float(gnb.pvalues[1]),
                "irr_B_negbin": float(np.exp(gnb.params[2])), "p_B_negbin": float(gnb.pvalues[2]),
            })
    pd.DataFrame(rate_rows).to_csv(OUT_DIR / "state_specific_transition_rates.csv", index=False)
    print("\nExp 2.3/2.4 State-specific transition IRRs:\n", pd.DataFrame(rate_rows)[["transition", "adjustment", "n_ep", "n_zero_exposure_excl", "irr_W_poisson", "p_W_poisson", "irr_B_poisson", "p_B_poisson"]].to_string(index=False))


if __name__ == "__main__":
    main()
