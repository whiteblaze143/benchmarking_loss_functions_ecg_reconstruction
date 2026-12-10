#!/home/mithunmanivannan/.venv/bin/python3
"""
DENSITY-AF V2.2 Task 1 (P0): Exact Cluster-Robust Sandwich Cox Inference &
2,000-Replicate Patient-Clustered Bootstrap (Models A, B, C; both adjustments).

Parallelized across 6 (model, adjustment) workers with warm-started PHReg.
Outputs in experiments/density_af_transition_dynamics_v2_2_closeout/:
  - robust_cox_inference_reconciliation.csv
  - cluster_bootstrap_diagnostics.csv
  - complete_primary_inference_family_v2_2.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
TD_DIR = ROOT / "experiments/density_af_transition_dynamics"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2027
N_BOOT = 2000
CONV_COLS = ["log_exact_last_dur", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill"]


def prepare_common_ref_datasets(m_df: pd.DataFrame, exp_df: pd.DataFrame):
    m_T = m_df[m_df["transition_type"] == "T_termination"].copy().reset_index(drop=True)
    m_R = m_df[m_df["transition_type"] == "R_reinitiation"].copy().reset_index(drop=True)

    pt_ref_A = m_T.groupby("patient")[["w6h_density", "w6h_burden"]].mean().rename(
        columns={"w6h_density": "ref_dens", "w6h_burden": "ref_burd"}
    )
    m_A = pd.concat([m_T.merge(pt_ref_A, on="patient", how="left"), m_R.merge(pt_ref_A, on="patient", how="left")], ignore_index=True)

    m_B_T = m_T[m_T["index_terminated"]].copy()
    pt_ref_B = m_B_T.groupby("patient")[["w6h_density", "w6h_burden"]].mean().rename(
        columns={"w6h_density": "ref_dens", "w6h_burden": "ref_burd"}
    )
    m_B = pd.concat([m_B_T.merge(pt_ref_B, on="patient", how="left"), m_R.merge(pt_ref_B, on="patient", how="left")], ignore_index=True)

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


def fit_lifelines_robust_with_sandwich(d: pd.DataFrame, cols: list[str], strata_col: str):
    cph = CoxPHFitter(penalizer=1e-6)
    fit_df = d[["time_sec", "event", "patient", strata_col] + cols].copy()
    cph.fit(fit_df, duration_col="time_sec", event_col="event", strata=strata_col, cluster_col="patient", robust=True)

    X, T, E, W, _, _, _ = cph._preprocess_dataframe(fit_df)
    X_norm = (X - cph._norm_mean) / cph._norm_std
    S = cph._compute_sandwich_estimator(X_norm, T, E, W)
    sandwich_df = pd.DataFrame(S, index=X.columns, columns=X.columns)
    assert np.allclose(np.sqrt(np.diag(S)), cph.summary.loc[X.columns, "se(coef)"].values, atol=1e-10)
    return cph, sandwich_df


def contrast_stats(params: pd.Series, cov_df: pd.DataFrame, a: str, b: str):
    diff = float(params[a] - params[b])
    var = float(cov_df.loc[a, a] + cov_df.loc[b, b] - 2.0 * cov_df.loc[a, b])
    se = float(np.sqrt(max(var, 0.0)))
    p = float(2.0 * norm.sf(abs(diff / se))) if se > 0 else np.nan
    return diff, se, p


def count_tied_events(d: pd.DataFrame) -> int:
    ev = d[d["event"].astype(int) == 1]
    vc = ev.groupby(["cohort", "time_sec"]).size()
    return int((vc > 1).sum())


def run_one_combo(task):
    m_name, ref_type, d_raw, adj_name, use_conv = task
    d = add_wb_cols(d_raw)
    d["strata_joint"] = d["cohort"] + "_" + d["transition_type"]
    is_T = (d["transition_type"] == "T_termination").astype(float)
    is_R = 1.0 - is_T
    for v in ["D_W", "D_B", "B_W", "B_B"]:
        d[f"{v}_T"] = d[v] * is_T
        d[f"{v}_R"] = d[v] * is_R
    for ec in CONV_COLS:
        d[f"{ec}_T"] = d[ec] * is_T
        d[f"{ec}_R"] = d[ec] * is_R

    tied_T = count_tied_events(d[d["transition_type"] == "T_termination"])
    tied_R = count_tied_events(d[d["transition_type"] == "R_reinitiation"])

    cols_sep = ["D_W", "D_B", "B_W", "B_B"] + (CONV_COLS if use_conv else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph_T, _ = fit_lifelines_robust_with_sandwich(d[d["transition_type"] == "T_termination"], cols_sep, "cohort")
        cph_R, _ = fit_lifelines_robust_with_sandwich(d[d["transition_type"] == "R_reinitiation"], cols_sep, "cohort")

    cols_j = ["D_W_T", "D_B_T", "B_W_T", "B_B_T", "D_W_R", "D_B_R", "B_W_R", "B_B_R"]
    if use_conv:
        for ec in CONV_COLS:
            cols_j.extend([f"{ec}_T", f"{ec}_R"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph_J, sand_J = fit_lifelines_robust_with_sandwich(d, cols_j, "strata_joint")

    init_params = cph_J.params_[cols_j].values.astype(float)
    ph_j = PHReg(
        d["time_sec"].values,
        d[cols_j].values.astype(float),
        status=d["event"].astype(int).values,
        strata=d["strata_joint"].values,
        ties="efron",
    )
    score_norm_joint = float(np.linalg.norm(ph_j.score(init_params)))
    cond_num_joint = float(np.linalg.cond(d[cols_j].values.astype(float)))

    diff_B, se_diff_B_naive, p_diff_B_naive = contrast_stats(cph_J.params_, cph_J.variance_matrix_, "D_B_T", "D_B_R")
    _, se_diff_B_sand, p_diff_B_sand = contrast_stats(cph_J.params_, sand_J, "D_B_T", "D_B_R")

    diff_W, se_diff_W_naive, p_diff_W_naive = contrast_stats(cph_J.params_, cph_J.variance_matrix_, "D_W_T", "D_W_R")
    _, se_diff_W_sand, p_diff_W_sand = contrast_stats(cph_J.params_, sand_J, "D_W_T", "D_W_R")

    rng = np.random.default_rng(SEED)
    cohs = sorted(d["cohort"].unique())
    pts_by_c = {c: d.loc[d["cohort"] == c, "patient"].unique() for c in cohs}
    pt_idx = {p: np.where(d["patient"].values == p)[0] for p in d["patient"].unique()}

    b_BT, b_BR, b_WT, b_WR, b_dB, b_dW = [], [], [], [], [], []
    n_fail = 0
    n_warn = 0

    for b_i in range(N_BOOT):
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
        x_cols = [
            db["D_W"].values * it, db["D_B"].values * it, db["B_W"].values * it, db["B_B"].values * it,
            db["D_W"].values * ir, db["D_B"].values * ir, db["B_W"].values * ir, db["B_B"].values * ir,
        ]
        if use_conv:
            for ec in CONV_COLS:
                x_cols.append(db[ec].values * it)
                x_cols.append(db[ec].values * ir)
        Xb = np.column_stack(x_cols)

        try:
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                rb = PHReg(
                    db["time_sec"].values,
                    Xb,
                    status=db["event"].astype(int).values,
                    strata=db["strata_joint"].values,
                    ties="efron",
                ).fit(start_params=init_params)
                if len(wlist) > 0:
                    n_warn += 1
            pb = rb.params
            if np.all(np.isfinite(pb)) and np.max(np.abs(pb)) < 20.0:
                b_WT.append(pb[0]); b_BT.append(pb[1])
                b_WR.append(pb[4]); b_BR.append(pb[5])
                b_dB.append(pb[1] - pb[5]); b_dW.append(pb[0] - pb[4])
            else:
                n_fail += 1
        except Exception:
            n_fail += 1

        if (b_i + 1) % 500 == 0:
            print(f"[{m_name} | {adj_name}] {b_i + 1}/{N_BOOT} done (finite={len(b_dB)}, fail={n_fail})", flush=True)

    diag_row = {
        "model": m_name,
        "reference_type": ref_type,
        "adjustment": adj_name,
        "n_boot_requested": N_BOOT,
        "n_finite": len(b_dB),
        "n_failed": n_fail,
        "n_warnings": n_warn,
        "tied_event_times_T": tied_T,
        "tied_event_times_R": tied_R,
        "score_norm_joint": score_norm_joint,
        "cond_num_joint": cond_num_joint,
    }

    def b_stats(arr):
        if len(arr) == 0:
            return np.nan, np.nan, np.nan
        a = np.asarray(arr, dtype=float)
        return float(np.std(a, ddof=1)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    se_b_BT, ci_lo_BT, ci_hi_BT = b_stats(b_BT)
    se_b_BR, ci_lo_BR, ci_hi_BR = b_stats(b_BR)
    se_b_WT, ci_lo_WT, ci_hi_WT = b_stats(b_WT)
    se_b_WR, ci_lo_WR, ci_hi_WR = b_stats(b_WR)
    se_b_dB, ci_lo_dB, ci_hi_dB = b_stats(b_dB)
    se_b_dW, ci_lo_dW, ci_hi_dW = b_stats(b_dW)

    rec_row = {
        "model": m_name,
        "reference_type": ref_type,
        "adjustment": adj_name,
        "n_T": int((d["transition_type"] == "T_termination").sum()),
        "n_R": int((d["transition_type"] == "R_reinitiation").sum()),
        "n_pt": int(d["patient"].nunique()),
        "beta_B_T": float(cph_T.params_["D_B"]),
        "hr_B_T": float(np.exp(cph_T.params_["D_B"])),
        "se_B_T_sandwich": float(cph_T.summary.loc["D_B", "se(coef)"]),
        "p_B_T_sandwich": float(cph_T.summary.loc["D_B", "p"]),
        "se_B_T_boot": se_b_BT,
        "boot_B_T_ci95_lo": ci_lo_BT,
        "boot_B_T_ci95_hi": ci_hi_BT,
        "beta_B_R": float(cph_R.params_["D_B"]),
        "hr_B_R": float(np.exp(cph_R.params_["D_B"])),
        "se_B_R_sandwich": float(cph_R.summary.loc["D_B", "se(coef)"]),
        "p_B_R_sandwich": float(cph_R.summary.loc["D_B", "p"]),
        "se_B_R_boot": se_b_BR,
        "boot_B_R_ci95_lo": ci_lo_BR,
        "boot_B_R_ci95_hi": ci_hi_BR,
        "beta_W_T": float(cph_T.params_["D_W"]),
        "hr_W_T": float(np.exp(cph_T.params_["D_W"])),
        "se_W_T_sandwich": float(cph_T.summary.loc["D_W", "se(coef)"]),
        "p_W_T_sandwich": float(cph_T.summary.loc["D_W", "p"]),
        "se_W_T_boot": se_b_WT,
        "boot_W_T_ci95_lo": ci_lo_WT,
        "boot_W_T_ci95_hi": ci_hi_WT,
        "beta_W_R": float(cph_R.params_["D_W"]),
        "hr_W_R": float(np.exp(cph_R.params_["D_W"])),
        "se_W_R_sandwich": float(cph_R.summary.loc["D_W", "se(coef)"]),
        "p_W_R_sandwich": float(cph_R.summary.loc["D_W", "p"]),
        "se_W_R_boot": se_b_WR,
        "boot_W_R_ci95_lo": ci_lo_WR,
        "boot_W_R_ci95_hi": ci_hi_WR,
        "diff_B_T_minus_R": diff_B,
        "se_diff_B_naive_v2_1": se_diff_B_naive,
        "p_diff_B_naive_v2_1": p_diff_B_naive,
        "se_diff_B_sandwich": se_diff_B_sand,
        "p_diff_B_sandwich": p_diff_B_sand,
        "sand_diff_B_ci95_lo": diff_B - 1.95996398454 * se_diff_B_sand,
        "sand_diff_B_ci95_hi": diff_B + 1.95996398454 * se_diff_B_sand,
        "se_diff_B_boot": se_b_dB,
        "boot_diff_B_ci95_lo": ci_lo_dB,
        "boot_diff_B_ci95_hi": ci_hi_dB,
        "diff_W_T_minus_R": diff_W,
        "se_diff_W_naive_v2_1": se_diff_W_naive,
        "p_diff_W_naive_v2_1": p_diff_W_naive,
        "se_diff_W_sandwich": se_diff_W_sand,
        "p_diff_W_sandwich": p_diff_W_sand,
        "sand_diff_W_ci95_lo": diff_W - 1.95996398454 * se_diff_W_sand,
        "sand_diff_W_ci95_hi": diff_W + 1.95996398454 * se_diff_W_sand,
        "se_diff_W_boot": se_b_dW,
        "boot_diff_W_ci95_lo": ci_lo_dW,
        "boot_diff_W_ci95_hi": ci_hi_dW,
    }

    fam_rows = []
    if m_name == "ModelA_Full_CommonRef" and not use_conv:
        raw_pvals = [
            float(cph_T.summary.loc["D_B", "p"]),
            float(cph_R.summary.loc["D_B", "p"]),
            p_diff_B_sand,
            p_diff_W_sand,
        ]
        rej, holm_p, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
        fam_specs = [
            ("1_Between_Density_Termination_T", float(cph_T.params_["D_B"]), float(cph_T.summary.loc["D_B", "se(coef)"]), raw_pvals[0], ci_lo_BT, ci_hi_BT),
            ("2_Between_Density_Reinitiation_R", float(cph_R.params_["D_B"]), float(cph_R.summary.loc["D_B", "se(coef)"]), raw_pvals[1], ci_lo_BR, ci_hi_BR),
            ("3_Joint_Contrast_H1B_T_minus_R", diff_B, se_diff_B_sand, raw_pvals[2], ci_lo_dB, ci_hi_dB),
            ("4_Joint_Contrast_H1W_T_minus_R", diff_W, se_diff_W_sand, raw_pvals[3], ci_lo_dW, ci_hi_dW),
        ]
        for i, (nm, est, se_s, rp, blo, bhi) in enumerate(fam_specs):
            fam_rows.append({
                "hypothesis": nm,
                "beta_estimate": est,
                "hr_or_ratio": float(np.exp(est)),
                "sandwich_se": se_s,
                "sandwich_ci95_lo": est - 1.95996398454 * se_s,
                "sandwich_ci95_hi": est + 1.95996398454 * se_s,
                "raw_sandwich_wald_p": rp,
                "holm_4test_adjusted_p": float(holm_p[i]),
                "significant_holm_005": bool(rej[i]),
                "boot2000_ci95_lo": blo,
                "boot2000_ci95_hi": bhi,
            })

    return rec_row, diag_row, fam_rows


def main():
    m_df = pd.read_parquet(TD_DIR / "matched_transition_manifest.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")
    m_A, m_B, m_C = prepare_common_ref_datasets(m_df, exp_df)

    tasks = [
        ("ModelA_Full_CommonRef", "fixed_retrospective_patient_mean", m_A, "burden_adjusted", False),
        ("ModelA_Full_CommonRef", "fixed_retrospective_patient_mean", m_A, "conv_history_adjusted", True),
        ("ModelB_MatchedObs_CommonRef", "fixed_retrospective_patient_mean", m_B, "burden_adjusted", False),
        ("ModelB_MatchedObs_CommonRef", "fixed_retrospective_patient_mean", m_B, "conv_history_adjusted", True),
        ("ModelC_PastOnly_CommonRef", "time_varying_past_only_historical_mean", m_C, "burden_adjusted", False),
        ("ModelC_PastOnly_CommonRef", "time_varying_past_only_historical_mean", m_C, "conv_history_adjusted", True),
    ]

    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(run_one_combo, tasks))

    rec_rows = [r[0] for r in results]
    diag_rows = [r[1] for r in results]
    fam_rows = []
    for r in results:
        fam_rows.extend(r[2])

    rec_df = pd.DataFrame(rec_rows)
    diag_df = pd.DataFrame(diag_rows)
    fam_df = pd.DataFrame(fam_rows)

    rec_df.to_csv(OUT_DIR / "robust_cox_inference_reconciliation.csv", index=False)
    diag_df.to_csv(OUT_DIR / "cluster_bootstrap_diagnostics.csv", index=False)
    fam_df.to_csv(OUT_DIR / "complete_primary_inference_family_v2_2.csv", index=False)

    print("=== ROBUST COX INFERENCE RECONCILIATION (Naive vs Sandwich vs Bootstrap) ===")
    cols_show = [
        "model", "adjustment", "diff_B_T_minus_R",
        "se_diff_B_naive_v2_1", "p_diff_B_naive_v2_1",
        "se_diff_B_sandwich", "p_diff_B_sandwich",
        "se_diff_B_boot", "boot_diff_B_ci95_lo", "boot_diff_B_ci95_hi",
    ]
    print(rec_df[cols_show].to_string(index=False))
    print("\n=== BOOTSTRAP DIAGNOSTICS ===")
    print(diag_df.to_string(index=False))
    print("\n=== COMPLETE 4-HYPOTHESIS HOLM FAMILY (Model A, Exact Sandwich) ===")
    print(fam_df.to_string(index=False))


if __name__ == "__main__":
    main()
