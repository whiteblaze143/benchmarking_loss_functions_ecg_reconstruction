#!/home/mithunmanivannan/.venv/bin/python3
"""
V2.1 P0: Common-Reference Transition Analysis (Models A, B, C) & Complete
4-Hypothesis Inferential Family (lifelines robust Wald + 2,000-rep patient bootstrap + Holm).
Outputs in experiments/density_af_transition_dynamics_v2_1/:
  - transition_common_reference_results.csv
  - transition_bootstrap_diagnostics.csv
  - complete_primary_inference_family.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
TD_DIR = ROOT / "experiments/density_af_transition_dynamics"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2027
N_BOOT = 2000


def prepare_common_ref_datasets(m_df: pd.DataFrame, exp_df: pd.DataFrame):
    m_T = m_df[m_df["transition_type"] == "T_termination"].copy().reset_index(drop=True)
    m_R = m_df[m_df["transition_type"] == "R_reinitiation"].copy().reset_index(drop=True)

    # Model A: patient reference means EXCLUSIVELY from full 449 T population
    pt_ref_A = m_T.groupby("patient")[["w6h_density", "w6h_burden"]].mean().rename(
        columns={"w6h_density": "ref_dens", "w6h_burden": "ref_burd"}
    )
    m_A_T = m_T.merge(pt_ref_A, on="patient", how="left")
    m_A_R = m_R.merge(pt_ref_A, on="patient", how="left")
    m_A = pd.concat([m_A_T, m_A_R], ignore_index=True)

    # Model B: matched observed-termination episodes (425 T + 425 R) with common reference means
    m_B_T = m_T[m_T["index_terminated"]].copy()
    pt_ref_B = m_B_T.groupby("patient")[["w6h_density", "w6h_burden"]].mean().rename(
        columns={"w6h_density": "ref_dens", "w6h_burden": "ref_burd"}
    )
    m_B = pd.concat([m_B_T.merge(pt_ref_B, on="patient", how="left"), m_R.merge(pt_ref_B, on="patient", how="left")], ignore_index=True)

    # Model C: strictly past-only contextual reference (>=1 prior defined-density episode, no median fill)
    p1_def = exp_df[exp_df["active_af_at_landmark"] & exp_df["w6h_density"].notna()].copy()
    p1_def["ep_id"] = p1_def["cohort"] + ":" + p1_def["record"] + ":" + p1_def["run_id"]
    past_map = p1_def.set_index("ep_id")[["hist_mean_density", "hist_mean_burden", "n_prior_defined_dens"]].to_dict("index")

    m_C_rows = []
    for _, r in m_df.iterrows():
        pm = past_map.get(r["ep_id"])
        if pm and pm["n_prior_defined_dens"] >= 1 and np.isfinite(pm["hist_mean_density"]) and np.isfinite(pm["hist_mean_burden"]):
            rr = dict(r)
            rr["ref_dens"] = float(pm["hist_mean_density"])
            rr["ref_burd"] = float(pm["hist_mean_burden"])
            m_C_rows.append(rr)
    m_C = pd.DataFrame(m_C_rows)
    return m_A, m_B, m_C


def add_wb_cols(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["D_W"] = (d["w6h_density"] - d["ref_dens"]) * 10.0
    d["D_B"] = d["ref_dens"] * 10.0
    d["B_W"] = (d["w6h_burden"] - d["ref_burd"]) * 10.0
    d["B_B"] = d["ref_burd"] * 10.0
    return d


def fit_lifelines_robust(d: pd.DataFrame, cols: list[str], strata_col: str):
    """Fit CoxPHFitter with robust cluster SEs (resolves PHReg NaN robust SE on R_reinitiation)."""
    cph = CoxPHFitter(penalizer=1e-6)
    fit_df = d[["time_sec", "event", "patient", strata_col] + cols].copy()
    cph.fit(fit_df, duration_col="time_sec", event_col="event", strata=strata_col, cluster_col="patient", robust=True)
    return cph


def main():
    m_df = pd.read_parquet(TD_DIR / "matched_transition_manifest.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    m_A, m_B, m_C = prepare_common_ref_datasets(m_df, exp_df)
    print(f"Model A (full): {len(m_A)} rows (T={int((m_A['transition_type']=='T_termination').sum())}, R={int((m_A['transition_type']=='R_reinitiation').sum())})")
    print(f"Model B (matched obs): {len(m_B)} rows")
    print(f"Model C (strictly past-only >=1 prior def): {len(m_C)} rows (T={int((m_C['transition_type']=='T_termination').sum())}, R={int((m_C['transition_type']=='R_reinitiation').sum())}, {m_C['patient'].nunique()} pts)")

    conv_cols = ["log_exact_last_dur", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill"]
    res_rows = []
    boot_diag_rows = []
    fam_rows = []

    for m_name, d_raw in [("ModelA_Full_CommonRef", m_A), ("ModelB_MatchedObs_CommonRef", m_B), ("ModelC_PastOnly_CommonRef", m_C)]:
        d = add_wb_cols(d_raw)
        d["strata_joint"] = d["cohort"] + "_" + d["transition_type"]
        is_T = (d["transition_type"] == "T_termination").astype(float)
        is_R = 1.0 - is_T
        for v in ["D_W", "D_B", "B_W", "B_B"]:
            d[f"{v}_T"] = d[v] * is_T
            d[f"{v}_R"] = d[v] * is_R
        for ec in conv_cols:
            d[f"{ec}_T"] = d[ec] * is_T
            d[f"{ec}_R"] = d[ec] * is_R

        for adj_name, use_conv in [("burden_adjusted", False), ("conv_history_adjusted", True)]:
            # 1. Separate T and R via lifelines CoxPHFitter (robust cluster SE)
            cols_sep = ["D_W", "D_B", "B_W", "B_B"] + (conv_cols if use_conv else [])
            cph_T = fit_lifelines_robust(d[d["transition_type"] == "T_termination"], cols_sep, "cohort")
            cph_R = fit_lifelines_robust(d[d["transition_type"] == "R_reinitiation"], cols_sep, "cohort")

            # 2. Joint stacked CoxPHFitter
            cols_j = ["D_W_T", "D_B_T", "B_W_T", "B_B_T", "D_W_R", "D_B_R", "B_W_R", "B_B_R"]
            if use_conv:
                for ec in conv_cols:
                    cols_j.extend([f"{ec}_T", f"{ec}_R"])
            cph_J = fit_lifelines_robust(d, cols_j, "strata_joint")
            cov_J = cph_J.variance_matrix_
            p_J = cph_J.params_

            diff_B = float(p_J["D_B_T"] - p_J["D_B_R"])
            se_diff_B = float(np.sqrt(cov_J.loc["D_B_T", "D_B_T"] + cov_J.loc["D_B_R", "D_B_R"] - 2 * cov_J.loc["D_B_T", "D_B_R"]))
            p_diff_B_wald = float(2 * norm.sf(abs(diff_B / se_diff_B)))

            diff_W = float(p_J["D_W_T"] - p_J["D_W_R"])
            se_diff_W = float(np.sqrt(cov_J.loc["D_W_T", "D_W_T"] + cov_J.loc["D_W_R", "D_W_R"] - 2 * cov_J.loc["D_W_T", "D_W_R"]))
            p_diff_W_wald = float(2 * norm.sf(abs(diff_W / se_diff_W)))

            # 3. 2,000-replicate cohort-stratified patient-clustered bootstrap (for Model A/B/C burden_adjusted)
            b_BT, b_BR, b_WT, b_WR, b_dB, b_dW = [], [], [], [], [], []
            n_fail = 0
            if not use_conv:
                rng = np.random.default_rng(SEED)
                cohs = sorted(d["cohort"].unique())
                pts_by_c = {c: d.loc[d["cohort"] == c, "patient"].unique() for c in cohs}
                pt_idx = {p: np.where(d["patient"].values == p)[0] for p in d["patient"].unique()}
                for _ in range(N_BOOT):
                    bi, pids = [], []
                    k_pt = 0
                    for c in cohs:
                        for pt_id in rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True):
                            ix = pt_idx[pt_id]
                            bi.extend(ix)
                            pids.extend([k_pt] * len(ix))
                            k_pt += 1
                    db = d.iloc[bi].copy().reset_index(drop=True)
                    db["b_pt"] = pids
                    if m_name != "ModelC_PastOnly_CommonRef":
                        # Recompute common patient reference from T (or matched T) inside bootstrap draw
                        t_sub = db[db["transition_type"] == "T_termination"]
                        if m_name == "ModelB_MatchedObs_CommonRef":
                            t_sub = t_sub[t_sub["index_terminated"]]
                        ref_b = t_sub.groupby("b_pt")[["w6h_density", "w6h_burden"]].mean().rename(
                            columns={"w6h_density": "rb_d", "w6h_burden": "rb_b"}
                        )
                        db = db.merge(ref_b, on="b_pt", how="left")
                        db["D_W"] = (db["w6h_density"] - db["rb_d"]) * 10.0
                        db["D_B"] = db["rb_d"] * 10.0
                        db["B_W"] = (db["w6h_burden"] - db["rb_b"]) * 10.0
                        db["B_B"] = db["rb_b"] * 10.0
                    it = (db["transition_type"] == "T_termination").astype(float).values
                    ir = 1.0 - it
                    Xb = np.column_stack([
                        db["D_W"].values * it, db["D_B"].values * it, db["B_W"].values * it, db["B_B"].values * it,
                        db["D_W"].values * ir, db["D_B"].values * ir, db["B_W"].values * ir, db["B_B"].values * ir,
                    ])
                    try:
                        rb = PHReg(db["time_sec"].values, Xb, status=db["event"].astype(int).values,
                                   strata=db["strata_joint"].values, ties="efron").fit()
                        pb = rb.params
                        if np.all(np.isfinite(pb)):
                            b_WT.append(pb[0]); b_BT.append(pb[1])
                            b_WR.append(pb[4]); b_BR.append(pb[5])
                            b_dB.append(pb[1] - pb[5]); b_dW.append(pb[0] - pb[4])
                        else:
                            n_fail += 1
                    except Exception:
                        n_fail += 1

                boot_diag_rows.append({
                    "model": m_name, "n_boot_requested": N_BOOT, "n_finite": len(b_dB), "n_failed": n_fail,
                    "cond_num_joint": float(np.linalg.cond(d[cols_j].values)),
                })

            res_rows.append({
                "model": m_name, "adjustment": adj_name,
                "n_T": int((d["transition_type"] == "T_termination").sum()),
                "n_R": int((d["transition_type"] == "R_reinitiation").sum()),
                "n_pt": int(d["patient"].nunique()),
                "hr_B_T": float(np.exp(cph_T.params_["D_B"])), "p_B_T": float(cph_T.summary.loc["D_B", "p"]),
                "hr_W_T": float(np.exp(cph_T.params_["D_W"])), "p_W_T": float(cph_T.summary.loc["D_W", "p"]),
                "hr_B_R": float(np.exp(cph_R.params_["D_B"])), "p_B_R": float(cph_R.summary.loc["D_B", "p"]),
                "hr_W_R": float(np.exp(cph_R.params_["D_W"])), "p_W_R": float(cph_R.summary.loc["D_W", "p"]),
                "diff_B_T_minus_R": diff_B, "se_diff_B": se_diff_B, "p_diff_B_wald": p_diff_B_wald,
                "diff_W_T_minus_R": diff_W, "se_diff_W": se_diff_W, "p_diff_W_wald": p_diff_W_wald,
                "boot_B_T_ci": f"[{np.percentile(b_BT, 2.5):.4f}, {np.percentile(b_BT, 97.5):.4f}]" if b_BT else "",
                "boot_B_R_ci": f"[{np.percentile(b_BR, 2.5):.4f}, {np.percentile(b_BR, 97.5):.4f}]" if b_BR else "",
                "boot_diff_B_ci": f"[{np.percentile(b_dB, 2.5):.4f}, {np.percentile(b_dB, 97.5):.4f}]" if b_dB else "",
                "boot_diff_W_ci": f"[{np.percentile(b_dW, 2.5):.4f}, {np.percentile(b_dW, 97.5):.4f}]" if b_dW else "",
            })

            # Complete 4-hypothesis primary inference family for Model A burden-adjusted
            if m_name == "ModelA_Full_CommonRef" and not use_conv:
                fam = [
                    ("1_Between_Density_Termination_T", float(cph_T.params_["D_B"]), float(cph_T.summary.loc["D_B", "p"]),
                     float(np.percentile(b_BT, 2.5)), float(np.percentile(b_BT, 97.5))),
                    ("2_Between_Density_Reinitiation_R", float(cph_R.params_["D_B"]), float(cph_R.summary.loc["D_B", "p"]),
                     float(np.percentile(b_BR, 2.5)), float(np.percentile(b_BR, 97.5))),
                    ("3_Joint_Contrast_H1B_T_minus_R", diff_B, p_diff_B_wald,
                     float(np.percentile(b_dB, 2.5)), float(np.percentile(b_dB, 97.5))),
                    ("4_Joint_Contrast_H1W_T_minus_R", diff_W, p_diff_W_wald,
                     float(np.percentile(b_dW, 2.5)), float(np.percentile(b_dW, 97.5))),
                ]
                order = sorted(range(4), key=lambda i: fam[i][2])
                holm = [0.0] * 4
                pmax = 0.0
                for rank, idx in enumerate(order):
                    adj_p = min(1.0, (4 - rank) * fam[idx][2])
                    pmax = max(pmax, adj_p)
                    holm[idx] = pmax
                for i, (nm, est, rp, blo, bhi) in enumerate(fam):
                    fam_rows.append({
                        "hypothesis": nm, "beta_estimate": est, "hr_or_ratio": float(np.exp(est)),
                        "raw_robust_wald_p": rp, "holm_4test_adjusted_p": holm[i],
                        "significant_holm_005": holm[i] < 0.05,
                        "boot2000_ci95_lo": blo, "boot2000_ci95_hi": bhi,
                    })

    pd.DataFrame(res_rows).to_csv(OUT_DIR / "transition_common_reference_results.csv", index=False)
    pd.DataFrame(boot_diag_rows).to_csv(OUT_DIR / "transition_bootstrap_diagnostics.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(OUT_DIR / "complete_primary_inference_family.csv", index=False)

    print("\n=== COMMON-REFERENCE TRANSITION RESULTS ===")
    print(pd.DataFrame(res_rows)[["model", "adjustment", "n_T", "n_R", "hr_B_T", "p_B_T", "hr_B_R", "p_B_R", "diff_B_T_minus_R", "p_diff_B_wald", "diff_W_T_minus_R", "p_diff_W_wald"]].to_string(index=False))
    print("\n=== COMPLETE 4-TEST HOLM FAMILY (Model A) ===")
    print(pd.DataFrame(fam_rows).to_string(index=False))


if __name__ == "__main__":
    main()
