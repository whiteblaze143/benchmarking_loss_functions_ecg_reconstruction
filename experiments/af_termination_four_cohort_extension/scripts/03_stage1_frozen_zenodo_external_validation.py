#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 3 (Stage I):
Frozen 3-Cohort (IRIDIA + LTAFDB + SHDB, n=618) -> ZENODO External Validation.
Zero tuning on Zenodo. Evaluates Strict (116/16), Relaxed tol5% (175/20) + denominator bounds,
Gap5s/30s/Bridged30s, Binary-resolved sensitivity, Calibration (incl. Train-only vs Exploratory Target Platt),
Harrell C-index, IBS, 5-seed stochastic stability, LOPO sensitivity, and History-depth strata.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_SUB = RES / "external_validation"
RES_SUB.mkdir(parents=True, exist_ok=True)
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"
TRAJ_DIR = LOCAL_OUT / "patient_trajectories"
TRAJ_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import (
    LOCKED_ARMS,
    HORIZON,
    add_eb_prior_column,
    compute_ipcw_weights,
    compute_harrell_c_and_ibs,
    eval_cal_full,
    fast_weighted_auroc_brier,
    fit_model_state,
    patient_bootstrap_ci,
    predict_model_state,
)

MODELS_PRIMARY = [
    "M00_KaplanMeier",
    "M00_EmpiricalBayes",
    "M01_CoxPH",
    "M02_ElasticNet_Cox",
    "M03_DiscreteLogit",
    "M03_RegDiscreteLogit",
    "M04_Cloglog",
    "M06_WeibullAFT",
    "M12_XGBoost_Cox",
    "M14_LightGBM_Discrete",
    "M16_DeepSurv",
    "M17_LogisticHazard",
]
STOCHASTIC_MODELS = ["M16_DeepSurv", "M17_LogisticHazard"]
SEEDS = [2026, 2027, 2028, 2029, 2030]


def depth_bucket(n_res: float) -> str:
    if n_res == 0:
        return "0"
    if n_res == 1:
        return "1"
    if n_res == 2:
        return "2"
    if 3 <= n_res <= 5:
        return "3-5"
    if 6 <= n_res <= 10:
        return "6-10"
    return ">10"


def apply_platt(p_fit: np.ndarray, y_fit: np.ndarray, w_fit: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    m = w_fit > 0
    if m.sum() < 10 or len(np.unique(y_fit[m])) < 2:
        return p_eval.copy()
    lp_f = np.log(np.clip(p_fit[m], 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(p_fit[m], 1e-4, 1.0 - 1e-4)))[:, None]
    lp_e = np.log(np.clip(p_eval, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(p_eval, 1e-4, 1.0 - 1e-4)))[:, None]
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(lp_f, y_fit[m], sample_weight=w_fit[m])
    return np.clip(lr.predict_proba(lp_e)[:, 1], 1e-4, 1.0 - 1e-4)


def evaluate_predictions(
    df_eval: pd.DataFrame,
    p_pred: np.ndarray,
    surv_curves: np.ndarray | None,
    p_tr_self: np.ndarray | None = None,
    y_tr_w: tuple | None = None,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    t_ev = np.maximum(df_eval["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev = df_eval["terminated"].to_numpy(dtype=int)
    pts = df_eval["patient_id"].to_numpy()
    _, yh, wip = compute_ipcw_weights(t_ev, ev, horizon=HORIZON)
    res = patient_bootstrap_ci(pts, yh, wip, p_pred, n_boot=n_boot, seed=seed)

    # Binary resolved sensitivity (dropping episodes censored strictly before 60m)
    res_mask = (wip > 0)
    cens_mask = ~df_eval["censored_before_60m"].to_numpy(dtype=bool)
    bin_mask = res_mask & cens_mask
    if bin_mask.sum() >= 10 and len(np.unique(yh[bin_mask])) >= 2:
        auc_bin, bri_bin = fast_weighted_auroc_brier(yh[bin_mask], np.ones(bin_mask.sum()), np.clip(p_pred[bin_mask], 1e-4, 1.0 - 1e-4))
    else:
        auc_bin, bri_bin = np.nan, np.nan

    c_idx, ibs = compute_harrell_c_and_ibs(t_ev, ev, surv_curves) if surv_curves is not None else (np.nan, np.nan)

    # Train-only Platt vs Exploratory Target Platt
    cal_tr_platt_brier = np.nan
    cal_tr_platt_diff = np.nan
    if p_tr_self is not None and y_tr_w is not None:
        _, ytr, wtr = y_tr_w
        p_pl_tr = apply_platt(p_tr_self, ytr, wtr, p_pred)
        m = wip > 0
        cal_tr_platt_brier = float(np.average((yh[m] - p_pl_tr[m]) ** 2, weights=wip[m]))
        cal_tr_platt_diff = float(np.average(yh[m], weights=wip[m]) - np.average(p_pl_tr[m], weights=wip[m]))

    p_pl_tgt = apply_platt(p_pred, yh, wip, p_pred)
    m = wip > 0
    cal_tgt_platt_brier = float(np.average((yh[m] - p_pl_tgt[m]) ** 2, weights=wip[m])) if m.any() else np.nan
    cal_tgt_platt_diff = float(np.average(yh[m], weights=wip[m]) - np.average(p_pl_tgt[m], weights=wip[m])) if m.any() else np.nan

    res.update({
        "n_episodes": int(len(df_eval)),
        "n_patients": int(df_eval["patient_id"].nunique()),
        "n_events_60m": int(df_eval["event_60m"].sum()),
        "auroc_binary_resolved": auc_bin,
        "brier_binary_resolved": bri_bin,
        "harrell_c_index": c_idx,
        "ibs_5m_60m": ibs,
        "train_platt_brier": cal_tr_platt_brier,
        "train_platt_cal_diff": cal_tr_platt_diff,
        "target_recalibrated_EXPLORATORY_brier": cal_tgt_platt_brier,
        "target_recalibrated_EXPLORATORY_cal_diff": cal_tgt_platt_diff,
    })
    return res


def main():
    holter = pd.read_parquet(LOCAL_OUT / "manifest_holter_3cohort.parquet").reset_index(drop=True)
    eval_sets = {
        "zen_strict_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s.parquet").reset_index(drop=True),
        "zen_tol5pct_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_tol5pct_gap10s.parquet").reset_index(drop=True),
        "zen_tol1pct_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_tol1pct_gap10s.parquet").reset_index(drop=True),
        "zen_strict_gap5s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap5s.parquet").reset_index(drop=True),
        "zen_strict_gap30s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap30s.parquet").reset_index(drop=True),
        "zen_bridged30s_gap10s": pd.read_parquet(LOCAL_OUT / "manifest_zenodo_strict_gap10s_bridged30s.parquet").reset_index(drop=True),
    }

    t_tr = np.maximum(holter["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev_tr = holter["terminated"].to_numpy(dtype=int)
    y_tr_w = compute_ipcw_weights(t_tr, ev_tr, horizon=HORIZON)

    val_rows = []
    contrast_rows = []
    depth_rows = []
    pred_store = {}  # (eval_name, model, arm) -> p60
    oof_core = []

    print("Training frozen 3-cohort models and evaluating on Zenodo...", flush=True)
    for mname in MODELS_PRIMARY:
        print(f"  Running {mname}...", flush=True)
        arms_to_run = ["A1_Burden"] if mname in ("M00_KaplanMeier", "M00_EmpiricalBayes") else list(LOCKED_ARMS.keys())
        for arm in arms_to_run:
            cols = LOCKED_ARMS[arm]
            state = fit_model_state(mname, holter, cols, seed=2026, device="cuda", horizon=HORIZON)
            p_tr_self, _ = predict_model_state(state, holter)

            for ename, df_ev in eval_sets.items():
                p_ev, surv_ev = predict_model_state(state, df_ev)
                pred_store[(ename, mname, arm)] = p_ev
                n_boot = 2000 if ename in ("zen_strict_gap10s", "zen_tol5pct_gap10s") else 500
                met = evaluate_predictions(df_ev, p_ev, surv_ev, p_tr_self=p_tr_self, y_tr_w=y_tr_w, n_boot=n_boot, seed=2026)
                val_rows.append({
                    "eval_regime": ename,
                    "model": mname,
                    "arm": arm,
                    "seed_mode": "primary_2026",
                    **met,
                })
                if ename == "zen_strict_gap10s":
                    oof_core.append(pd.DataFrame({
                        "eval_regime": ename,
                        "model": mname,
                        "arm": arm,
                        "patient_id": df_ev["patient_id"].values,
                        "episode_id": df_ev["episode_id"].values,
                        "p_60m": p_ev,
                    }))

            # 5-seed stochastic check on strict Zenodo
            if mname in STOCHASTIC_MODELS and arm in ("A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"):
                seed_aucs, seed_bris = [], []
                df_st = eval_sets["zen_strict_gap10s"]
                _, yh_st, wip_st = compute_ipcw_weights(np.maximum(df_st["remaining_sec"].to_numpy(float), 1e-3), df_st["terminated"].to_numpy(int), HORIZON)
                m_st = wip_st > 0
                for sd in SEEDS:
                    st_sd = fit_model_state(mname, holter, cols, seed=sd, device="cuda", horizon=HORIZON)
                    p_sd, _ = predict_model_state(st_sd, df_st)
                    a_sd, b_sd = fast_weighted_auroc_brier(yh_st[m_st], wip_st[m_st], np.clip(p_sd[m_st], 1e-4, 1.0 - 1e-4))
                    seed_aucs.append(a_sd); seed_bris.append(b_sd)
                val_rows.append({
                    "eval_regime": "zen_strict_gap10s_5seed_summary",
                    "model": mname,
                    "arm": arm,
                    "seed_mode": "mean_5seeds_2026_2030",
                    "auroc": float(np.mean(seed_aucs)),
                    "auroc_ci_lo": float(np.mean(seed_aucs) - np.std(seed_aucs, ddof=1)),
                    "auroc_ci_hi": float(np.mean(seed_aucs) + np.std(seed_aucs, ddof=1)),
                    "brier": float(np.mean(seed_bris)),
                    "brier_ci_lo": float(np.mean(seed_bris) - np.std(seed_bris, ddof=1)),
                    "brier_ci_hi": float(np.mean(seed_bris) + np.std(seed_bris, ddof=1)),
                    "n_episodes": len(df_st),
                    "n_patients": int(df_st["patient_id"].nunique()),
                    "n_events_60m": int(df_st["event_60m"].sum()),
                })

    # Relaxed tol5pct denominator-bound sensitivity (defined-density subset, A4 & A6)
    df_t5 = eval_sets["zen_tol5pct_gap10s"].copy()
    bound_defs = [
        ("tol5_bound_unk_as_nonaf", "w6h_burden_full_window", "w6h_density_unk_as_nonaf"),
        ("tol5_bound_unk_as_af", "w6h_burden_unk_as_af", "w6h_density_unk_as_af"),
        ("tol5_bound_known_concat", "w6h_burden_known_time", "w6h_density_known_concat"),
    ]
    for b_lbl, b_col, d_col in bound_defs:
        df_sub = df_t5.copy()
        df_sub["w6h_burden"] = df_sub[b_col]
        df_sub["w6h_density"] = df_sub[d_col]
        df_sub["w6h_density_fill"] = df_sub[d_col].fillna(0.0)
        df_sub["w6h_zero"] = (df_sub["w6h_burden"] <= 1e-12).astype(float)
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            for arm in ["A4_ConvHistory_Density", "A6_Pers_Density"]:
                st = fit_model_state(mname, holter, LOCKED_ARMS[arm], seed=2026, device="cuda")
                p_b, surv_b = predict_model_state(st, df_sub)
                met = evaluate_predictions(df_sub, p_b, surv_b, n_boot=500, seed=2026)
                val_rows.append({"eval_regime": b_lbl, "model": mname, "arm": arm, "seed_mode": "primary_2026", **met})

    # Zenodo Leave-One-Patient-Out (16 subsets) stability check
    df_st = eval_sets["zen_strict_gap10s"]
    zen_pts = sorted(df_st["patient_id"].unique())
    for mname in ["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"]:
        for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
            p_full = pred_store[("zen_strict_gap10s", mname, arm)]
            lopo_aucs, lopo_bris = [], []
            for drop_pt in zen_pts:
                keep = (df_st["patient_id"] != drop_pt).to_numpy()
                sub = df_st.loc[keep]
                _, yh_s, w_s = compute_ipcw_weights(np.maximum(sub["remaining_sec"].to_numpy(float), 1e-3), sub["terminated"].to_numpy(int), HORIZON)
                ms = w_s > 0
                a_s, b_s = fast_weighted_auroc_brier(yh_s[ms], w_s[ms], np.clip(p_full[keep][ms], 1e-4, 1.0 - 1e-4))
                if np.isfinite(a_s):
                    lopo_aucs.append(a_s); lopo_bris.append(b_s)
            val_rows.append({
                "eval_regime": "zen_strict_gap10s_LOPO_16pts",
                "model": mname,
                "arm": arm,
                "seed_mode": "lopo_min_max_range",
                "auroc": float(np.median(lopo_aucs)),
                "auroc_ci_lo": float(np.min(lopo_aucs)),
                "auroc_ci_hi": float(np.max(lopo_aucs)),
                "brier": float(np.median(lopo_bris)),
                "brier_ci_lo": float(np.min(lopo_bris)),
                "brier_ci_hi": float(np.max(lopo_bris)),
                "n_episodes": len(df_st),
                "n_patients": len(zen_pts),
            })

    # Paired bootstrap contrasts on Strict and Tol5% Zenodo
    pairs = [("A5_ConvHistory_Pers", "A3_ConvHistory", "A5_minus_A3"),
             ("A6_Pers_Density", "A5_ConvHistory_Pers", "A6_minus_A5"),
             ("A4_ConvHistory_Density", "A3_ConvHistory", "A4_minus_A3")]
    for ename in ["zen_strict_gap10s", "zen_tol5pct_gap10s", "zen_strict_gap5s", "zen_strict_gap30s"]:
        df_ev = eval_sets[ename]
        _, yh, wip = compute_ipcw_weights(np.maximum(df_ev["remaining_sec"].to_numpy(float), 1e-3), df_ev["terminated"].to_numpy(int), HORIZON)
        pts = df_ev["patient_id"].to_numpy()
        for mname in MODELS_PRIMARY:
            if mname in ("M00_KaplanMeier", "M00_EmpiricalBayes"):
                continue
            for arm_b, arm_a, cname in pairs:
                pa = pred_store[(ename, mname, arm_a)]
                pb = pred_store[(ename, mname, arm_b)]
                res_p = patient_bootstrap_ci(pts, yh, wip, pa, pb, n_boot=2000 if "10s" in ename else 500, seed=2026)
                contrast_rows.append({
                    "eval_regime": ename,
                    "model": mname,
                    "contrast": cname,
                    "arm_base": arm_a,
                    "arm_comp": arm_b,
                    "auroc_base": res_p["auroc"],
                    "auroc_comp": res_p["auroc_b"],
                    "delta_auroc": res_p["delta_auroc"],
                    "delta_auroc_ci_lo": res_p["delta_auroc_ci_lo"],
                    "delta_auroc_ci_hi": res_p["delta_auroc_ci_hi"],
                    "brier_base": res_p["brier"],
                    "brier_comp": res_p["brier_b"],
                    "delta_brier": res_p["delta_brier"],
                    "delta_brier_ci_lo": res_p["delta_brier_ci_lo"],
                    "delta_brier_ci_hi": res_p["delta_brier_ci_hi"],
                    "p_boot_delta_auroc_gt0": res_p["p_boot_delta_auroc_gt0"],
                    "n_episodes": len(df_ev),
                    "n_patients": int(df_ev["patient_id"].nunique()),
                })

    # History-depth stratification on strict Zenodo & 4-cohort pooled (frozen Holter -> Zenodo)
    buckets = ["0", "1", "2", "3-5", "6-10", ">10"]
    df_st["depth_bucket"] = df_st["f4_n_prior_resolved_60m"].map(depth_bucket)
    _, yh_st, wip_st = compute_ipcw_weights(np.maximum(df_st["remaining_sec"].to_numpy(float), 1e-3), df_st["terminated"].to_numpy(int), HORIZON)
    for mname in ["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"]:
        for bkt in buckets:
            bm = (df_st["depth_bucket"] == bkt).to_numpy() & (wip_st > 0)
            if bm.sum() < 5 or len(np.unique(yh_st[bm])) < 2:
                for arm in ["A3_ConvHistory", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                    depth_rows.append({"eval_regime": "zen_strict_gap10s", "model": mname, "depth_stratum": bkt, "arm": arm, "n_episodes": int((df_st["depth_bucket"] == bkt).sum()), "n_patients": int(df_st.loc[df_st["depth_bucket"] == bkt, "patient_id"].nunique()), "auroc": np.nan, "brier": np.nan})
                continue
            for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                p_sub = np.clip(pred_store[("zen_strict_gap10s", mname, arm)][bm], 1e-4, 1.0 - 1e-4)
                auc_b, bri_b = fast_weighted_auroc_brier(yh_st[bm], wip_st[bm], p_sub)
                depth_rows.append({
                    "eval_regime": "zen_strict_gap10s",
                    "model": mname,
                    "depth_stratum": bkt,
                    "arm": arm,
                    "n_episodes": int((df_st["depth_bucket"] == bkt).sum()),
                    "n_patients": int(df_st.loc[df_st["depth_bucket"] == bkt, "patient_id"].nunique()),
                    "n_events_60m": int(df_st.loc[df_st["depth_bucket"] == bkt, "event_60m"].sum()),
                    "auroc": auc_b,
                    "brier": bri_b,
                })

    # Private local patient trajectory plots (stored outside Git)
    top_pts = df_st.groupby("patient_id").size().sort_values(ascending=False).head(6).index.tolist()
    for pt in top_pts:
        sub = df_st[df_st["patient_id"] == pt].sort_values("onset_sec")
        idx_sub = sub.index.to_numpy()
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        ep_x = np.arange(1, len(sub) + 1)
        ax.plot(ep_x, pred_store[("zen_strict_gap10s", "M17_LogisticHazard", "A3_ConvHistory")][idx_sub], "o--", label="A3 ConvHistory", color="#555555")
        ax.plot(ep_x, pred_store[("zen_strict_gap10s", "M17_LogisticHazard", "A5_ConvHistory_Pers")][idx_sub], "s-", label="A5 Conv+Pers", color="#0072B2")
        ax.plot(ep_x, pred_store[("zen_strict_gap10s", "M17_LogisticHazard", "A6_Pers_Density")][idx_sub], "^:", label="A6 Pers+Density", color="#D55E00")
        ev_y = sub["event_60m"].astype(float).to_numpy()
        ax.scatter(ep_x, ev_y, marker="x", s=50, color="#009E73", label="Observed 60m term (0/1)", zorder=5)
        ax.set_ylim(-0.08, 1.08)
        ax.set_xlabel("Episode index (within recording)")
        ax.set_ylabel("Predicted P(term <= 60m)")
        ax.set_title(f"Private Local Patient Trajectory: {pt} (M17 frozen 3-cohort)")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(TRAJ_DIR / f"traj_{pt.replace(':', '_')}.png", dpi=180, facecolor="white")
        plt.close(fig)

    val_df = pd.DataFrame(val_rows)
    con_df = pd.DataFrame(contrast_rows)
    dep_df = pd.DataFrame(depth_rows)
    val_df.to_csv(RES / "zenodo_external_validation.csv", index=False)
    val_df.to_csv(RES_SUB / "zenodo_external_validation.csv", index=False)
    con_df.to_csv(RES / "zenodo_external_paired_contrasts.csv", index=False)
    con_df.to_csv(RES_SUB / "zenodo_external_paired_contrasts.csv", index=False)
    dep_df.to_csv(RES / "history_depth_results.csv", index=False)
    dep_df.to_csv(RES_SUB / "history_depth_results.csv", index=False)
    pd.concat(oof_core, ignore_index=True).to_parquet(LOCAL_OUT / "zenodo_external_predictions_core.parquet", index=False)

    print("\n=== STRICT ZENODO EXTERNAL VALIDATION (n=116, 16 pts, M17 / M03_Reg / M14) ===")
    show = val_df[(val_df["eval_regime"] == "zen_strict_gap10s") & (val_df["model"].isin(["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard", "M01_CoxPH", "M00_EmpiricalBayes"]))]
    print(show[["model", "arm", "auroc", "auroc_ci_lo", "auroc_ci_hi", "brier", "harrell_c_index", "cal_in_the_large_prob_diff", "cal_slope"]].to_string(index=False))
    print("\n=== STRICT ZENODO PAIRED CONTRASTS (M17 & M03_Reg) ===")
    show_c = con_df[(con_df["eval_regime"] == "zen_strict_gap10s") & (con_df["model"].isin(["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"]))]
    print(show_c[["model", "contrast", "delta_auroc", "delta_auroc_ci_lo", "delta_auroc_ci_hi", "delta_brier", "p_boot_delta_auroc_gt0"]].to_string(index=False))


if __name__ == "__main__":
    main()
