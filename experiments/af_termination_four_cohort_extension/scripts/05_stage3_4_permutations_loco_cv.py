#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 5 (Stages III & IV):
- All 50 disjoint cross-cohort (train, test) partitions across 14 cached training subsets
- 4-Cohort Leave-One-Cohort-Out (LOCO) validation + 2,000-rep patient-clustered bootstrap CIs
  + 200-rep refitting bootstrap sensitivity for M03_RegDiscreteLogit & M17_LogisticHazard
- All 15 nonempty cohort subsets under 5-fold patient-grouped internal CV
- Calibration summary across external, cross-cohort, and LOCO regimes.
Outputs:
  - cross_cohort_prediction_results.csv
  - four_cohort_loco_results.csv
  - pooled_patient_grouped_cv_results.csv
  - calibration_results.csv
  - paired_bootstrap_contrasts.csv
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import multiprocessing as mp
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_PERM = RES / "cohort_permutations"
RES_CAL = RES / "calibration"
RES_PERM.mkdir(parents=True, exist_ok=True)
RES_CAL.mkdir(parents=True, exist_ok=True)
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import (
    LOCKED_ARMS,
    HORIZON,
    compute_ipcw_weights,
    compute_harrell_c_and_ibs,
    eval_cal_full,
    fast_weighted_auroc_brier,
    fit_model_state,
    predict_model_state,
)

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]
CORE_MODELS = [
    "M00_KaplanMeier",
    "M00_EmpiricalBayes",
    "M01_CoxPH",
    "M03_RegDiscreteLogit",
    "M06_WeibullAFT",
    "M12_XGBoost_Cox",
    "M14_LightGBM_Discrete",
    "M17_LogisticHazard",
]


def gen_subsets_and_partitions():
    all_subs = []
    for k in range(1, 5):
        all_subs.extend(itertools.combinations(COHORTS, k))
    train_subs = [s for s in all_subs if len(s) < 4]  # 14 proper subsets
    partitions = []
    for tr in train_subs:
        rem = [c for c in COHORTS if c not in tr]
        for k in range(1, len(rem) + 1):
            for te in itertools.combinations(rem, k):
                partitions.append((tr, te))
    assert len(train_subs) == 14 and len(partitions) == 50
    return all_subs, train_subs, partitions


def eval_partition_metrics(df_te: pd.DataFrame, p_pred: np.ndarray, surv_curves: np.ndarray | None):
    t_ev = np.maximum(df_te["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev = df_te["terminated"].to_numpy(dtype=int)
    _, yh, wip = compute_ipcw_weights(t_ev, ev, horizon=HORIZON)
    m = wip > 0
    auc, bri = fast_weighted_auroc_brier(yh[m], wip[m], np.clip(p_pred[m], 1e-4, 1.0 - 1e-4))
    # Patient-weighted AUROC
    pt_map = df_te.groupby("patient_id").size()
    w_pt = wip / df_te["patient_id"].map(pt_map).to_numpy(dtype=float)
    auc_pt, _ = fast_weighted_auroc_brier(yh[m], w_pt[m], np.clip(p_pred[m], 1e-4, 1.0 - 1e-4))
    cal = eval_cal_full(yh, wip, p_pred)
    c_idx, ibs = compute_harrell_c_and_ibs(t_ev, ev, surv_curves) if surv_curves is not None else (np.nan, np.nan)
    return {
        "auroc": auc,
        "auroc_patient_weighted": auc_pt,
        "brier": bri,
        "harrell_c_index": c_idx,
        "ibs_5m_60m": ibs,
        **cal,
    }


def loco_macro_pooled_bootstrap(df_all: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray | None = None, n_boot: int = 2000, seed: int = 2026):
    """Cohort-stratified patient-clustered bootstrap for 4-cohort equal-weighted macro and pooled LOCO metrics."""
    cohs = sorted(df_all["cohort"].unique())
    t_ev = np.maximum(df_all["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev = df_all["terminated"].to_numpy(dtype=int)
    yh_all = np.zeros(len(df_all))
    wip_all = np.zeros(len(df_all))
    coh_pt_idx = {}
    for c in cohs:
        cm = (df_all["cohort"] == c).to_numpy()
        _, yhc, wc = compute_ipcw_weights(t_ev[cm], ev[cm], horizon=HORIZON)
        yh_all[cm] = yhc
        wip_all[cm] = wc
        # valid indices per patient within cohort
        valid_c = np.flatnonzero(cm & (wip_all > 0))
        pts_c = df_all["patient_id"].to_numpy()[valid_c]
        uniq_c = np.unique(pts_c)
        coh_pt_idx[c] = [valid_c[pts_c == u] for u in uniq_c]

    pa_c = np.clip(p_a, 1e-4, 1.0 - 1e-4)
    pb_c = np.clip(p_b, 1e-4, 1.0 - 1e-4) if p_b is not None else None

    def calc(sel_by_coh):
        aucs, bris = [], []
        idx_pool = []
        for c in cohs:
            ic = sel_by_coh[c]
            idx_pool.append(ic)
            ac, bc = fast_weighted_auroc_brier(yh_all[ic], wip_all[ic], pa_c[ic])
            aucs.append(ac); bris.append(bc)
        ip = np.concatenate(idx_pool)
        ap, bp = fast_weighted_auroc_brier(yh_all[ip], wip_all[ip], pa_c[ip])
        pt_w = wip_all[ip] / df_all["patient_id"].iloc[ip].map(df_all["patient_id"].iloc[ip].value_counts()).to_numpy(dtype=float)
        apt, _ = fast_weighted_auroc_brier(yh_all[ip], pt_w, pa_c[ip])
        ma, mb = float(np.nanmean(aucs)), float(np.nanmean(bris))
        if pb_c is None:
            return ma, mb, ap, bp, apt, np.nan, np.nan
        aucs_b, bris_b = [], []
        for c in cohs:
            ic = sel_by_coh[c]
            ac, bc = fast_weighted_auroc_brier(yh_all[ic], wip_all[ic], pb_c[ic])
            aucs_b.append(ac); bris_b.append(bc)
        ap_b, bp_b = fast_weighted_auroc_brier(yh_all[ip], wip_all[ip], pb_c[ip])
        return ma, mb, ap, bp, apt, float(np.nanmean(aucs_b)) - ma, float(np.nanmean(bris_b)) - mb, ap_b - ap, bp_b - bp

    base_sel = {c: np.concatenate(coh_pt_idx[c]) for c in cohs}
    p0 = calc(base_sel)
    rng = np.random.default_rng(seed)
    b_ma, b_mb, b_ap, b_bp, b_dma, b_dmb, b_dap, b_dbp = [], [], [], [], [], [], [], []
    for _ in range(n_boot):
        sb = {}
        for c in cohs:
            pl = coh_pt_idx[c]
            draw = rng.integers(0, len(pl), size=len(pl))
            sb[c] = np.concatenate([pl[j] for j in draw])
        r = calc(sb)
        if np.isfinite(r[0]) and np.isfinite(r[2]):
            b_ma.append(r[0]); b_mb.append(r[1]); b_ap.append(r[2]); b_bp.append(r[3])
            if pb_c is not None and np.isfinite(r[5]):
                b_dma.append(r[5]); b_dmb.append(r[6]); b_dap.append(r[7]); b_dbp.append(r[8])

    out = {
        "macro_auroc": p0[0],
        "macro_auroc_ci_lo": float(np.percentile(b_ma, 2.5)),
        "macro_auroc_ci_hi": float(np.percentile(b_ma, 97.5)),
        "macro_brier": p0[1],
        "macro_brier_ci_lo": float(np.percentile(b_mb, 2.5)),
        "macro_brier_ci_hi": float(np.percentile(b_mb, 97.5)),
        "pooled_auroc": p0[2],
        "pooled_auroc_ci_lo": float(np.percentile(b_ap, 2.5)),
        "pooled_auroc_ci_hi": float(np.percentile(b_ap, 97.5)),
        "pooled_brier": p0[3],
        "patient_weighted_auroc": p0[4],
    }
    if pb_c is not None:
        out.update({
            "delta_macro_auroc": p0[5],
            "delta_macro_auroc_ci_lo": float(np.percentile(b_dma, 2.5)),
            "delta_macro_auroc_ci_hi": float(np.percentile(b_dma, 97.5)),
            "delta_macro_brier": p0[6],
            "delta_macro_brier_ci_lo": float(np.percentile(b_dmb, 2.5)),
            "delta_macro_brier_ci_hi": float(np.percentile(b_dmb, 97.5)),
            "delta_pooled_auroc": p0[7],
            "delta_pooled_auroc_ci_lo": float(np.percentile(b_dap, 2.5)),
            "delta_pooled_auroc_ci_hi": float(np.percentile(b_dap, 97.5)),
            "p_boot_delta_macro_auroc_gt0": float(np.mean(np.array(b_dma) > 0.0)),
        })
    return out


def _one_refit_rep(args):
    rep, mname, df_all, cohs, coh_pts, seed = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed + rep)
    boot_dfs = []
    for c in cohs:
        pts_c = coh_pts[c]
        draw = rng.choice(pts_c, size=len(pts_c), replace=True)
        for new_idx, old_pt in enumerate(draw):
            sub_p = df_all[(df_all["cohort"] == c) & (df_all["patient_id"] == old_pt)].copy()
            sub_p["_boot_pt"] = f"{c}:b{new_idx}"
            boot_dfs.append(sub_p)
    bdf = pd.concat(boot_dfs, ignore_index=True)
    arms_needed = ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]
    aucs_by_arm = {a: [] for a in arms_needed}
    for c_te in cohs:
        tr = bdf[bdf["cohort"] != c_te].reset_index(drop=True)
        te = bdf[bdf["cohort"] == c_te].reset_index(drop=True)
        _, yh, w = compute_ipcw_weights(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
        m = w > 0
        if not np.any(m) or len(np.unique(yh[m])) < 2:
            return None
        for arm in arms_needed:
            st = fit_model_state(mname, tr, LOCKED_ARMS[arm], seed=2026, device="cpu")
            p_te, _ = predict_model_state(st, te)
            a_val, _ = fast_weighted_auroc_brier(yh[m], w[m], p_te[m])
            if not np.isfinite(a_val):
                return None
            aucs_by_arm[arm].append(a_val)
    return {a: float(np.mean(aucs_by_arm[a])) for a in arms_needed}


def refitting_loco_bootstrap_all_contrasts(df_all: pd.DataFrame, mname: str, pairs: list, n_rep: int = 200, seed: int = 2026):
    """True out-of-sample model refitting bootstrap (200 replicates) cached across arms and parallelized across 8 CPUs."""
    cohs = sorted(df_all["cohort"].unique())
    coh_pts = {c: np.unique(df_all.loc[df_all["cohort"] == c, "patient_id"].to_numpy()) for c in cohs}
    tasks = [(rep, mname, df_all, cohs, coh_pts, seed) for rep in range(n_rep)]
    rep_results = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(_one_refit_rep, tasks):
            if res is not None:
                rep_results.append(res)
    out = {}
    for arm_b, arm_a, cname in pairs:
        deltas = [r[arm_b] - r[arm_a] for r in rep_results]
        out[cname] = {
            "refit_n_rep": len(deltas),
            "refit_delta_macro_auroc_mean": float(np.mean(deltas)),
            "refit_delta_macro_auroc_ci_lo": float(np.percentile(deltas, 2.5)),
            "refit_delta_macro_auroc_ci_hi": float(np.percentile(deltas, 97.5)),
            "refit_p_gt0": float(np.mean(np.array(deltas) > 0.0)),
        }
    return out


def main():
    df_strict = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    all_subs, train_subs, partitions = gen_subsets_and_partitions()

    # 1. Fit cached models on all 14 proper training subsets & evaluate 50 disjoint partitions
    print(f"Stage III: Caching 14 training subsets and evaluating {len(partitions)} cross-cohort partitions...")
    part_rows = []
    cal_rows = []
    loco_oof = {}  # (model, arm) -> np.ndarray aligned to df_strict
    loco_curves = {}

    for mname in CORE_MODELS:
        arms = ["A1_Burden"] if mname in ("M00_KaplanMeier", "M00_EmpiricalBayes") else list(LOCKED_ARMS.keys())
        for arm in arms:
            cols = LOCKED_ARMS[arm]
            cache = {}
            for tr in train_subs:
                df_tr = df_strict[df_strict["cohort"].isin(tr)].reset_index(drop=True)
                cache[tr] = fit_model_state(mname, df_tr, cols, seed=2026, device="cuda", horizon=HORIZON)

            oof_p = np.full(len(df_strict), np.nan)
            oof_s = np.full((len(df_strict), 12), np.nan)
            for tr, te in partitions:
                df_te_m = df_strict["cohort"].isin(te).to_numpy()
                df_te = df_strict.loc[df_te_m].reset_index(drop=True)
                p_te, s_te = predict_model_state(cache[tr], df_te)
                met = eval_partition_metrics(df_te, p_te, s_te)
                tr_s = "+".join(tr)
                te_s = "+".join(te)
                is_loco = (len(tr) == 3 and len(te) == 1)
                part_rows.append({
                    "train_subset": tr_s, "test_subset": te_s,
                    "n_train_cohorts": len(tr), "n_test_cohorts": len(te),
                    "is_loco_fold": is_loco,
                    "n_train_episodes": int(df_strict["cohort"].isin(tr).sum()),
                    "n_test_episodes": len(df_te),
                    "n_test_patients": int(df_te["patient_id"].nunique()),
                    "model": mname, "arm": arm,
                    **met,
                })
                cal_rows.append({
                    "regime": "4cohort_LOCO_fold" if is_loco else "cross_cohort_partition",
                    "train_subset": tr_s, "test_subset": te_s, "model": mname, "arm": arm,
                    "mean_obs_60m": met["mean_obs_60m"], "mean_pred_60m": met["mean_pred_60m"],
                    "cal_in_the_large_prob_diff": met["cal_in_the_large_prob_diff"],
                    "cal_logit_intercept": met["cal_logit_intercept"], "cal_slope": met["cal_slope"],
                    "ece_10bin": met["ece_10bin"],
                })
                if is_loco:
                    oof_p[df_te_m] = p_te
                    oof_s[df_te_m] = s_te
            loco_oof[(mname, arm)] = oof_p
            loco_curves[(mname, arm)] = oof_s

    # Save OOF predictions privately for SurvivalPFN comparison / Stage VI / tests
    oof_save = []
    for (mname, arm), p_arr in loco_oof.items():
        oof_save.append(pd.DataFrame({
            "model": mname, "arm": arm,
            "cohort": df_strict["cohort"].values, "patient_id": df_strict["patient_id"].values, "episode_id": df_strict["episode_id"].values,
            "p_60m": p_arr,
        }))
    pd.concat(oof_save, ignore_index=True).to_parquet(LOCAL_OUT / "four_cohort_loco_oof_predictions.parquet", index=False)

    # 2. 4-Cohort LOCO summary + paired bootstrap contrasts + refitting bootstrap
    loco_rows = []
    contrast_rows = []
    t_all = np.maximum(df_strict["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev_all = df_strict["terminated"].to_numpy(dtype=int)

    for (mname, arm), p_oof in loco_oof.items():
        bm = loco_macro_pooled_bootstrap(df_strict, p_oof, n_boot=2000, seed=2026)
        c_idx, ibs = compute_harrell_c_and_ibs(t_all, ev_all, loco_curves[(mname, arm)])
        _, yh_all, wip_all = compute_ipcw_weights(t_all, ev_all, HORIZON)
        cal = eval_cal_full(yh_all, wip_all, p_oof)
        # Per-cohort AUROCs
        coh_aucs = {}
        for c in COHORTS:
            cm = (df_strict["cohort"] == c).to_numpy()
            _, yc, wc = compute_ipcw_weights(t_all[cm], ev_all[cm], HORIZON)
            mc = wc > 0
            coh_aucs[f"auroc_{c}"], _ = fast_weighted_auroc_brier(yc[mc], wc[mc], p_oof[cm][mc])
        loco_rows.append({
            "model": mname, "arm": arm, "n_episodes": len(df_strict), "n_patients": int(df_strict["patient_id"].nunique()),
            **bm, "harrell_c_index": c_idx, "ibs_5m_60m": ibs, **cal, **coh_aucs,
        })

    pairs = [("A5_ConvHistory_Pers", "A3_ConvHistory", "A5_minus_A3"),
             ("A6_Pers_Density", "A5_ConvHistory_Pers", "A6_minus_A5"),
             ("A4_ConvHistory_Density", "A3_ConvHistory", "A4_minus_A3")]
    for mname in CORE_MODELS:
        if mname in ("M00_KaplanMeier", "M00_EmpiricalBayes"):
            continue
        refit_map = refitting_loco_bootstrap_all_contrasts(df_strict, mname, pairs, n_rep=200, seed=2026) if mname in ("M03_RegDiscreteLogit", "M17_LogisticHazard") else {}
        if refit_map:
            print(f"  Completed refit bootstrap for {mname}", flush=True)
        for arm_b, arm_a, cname in pairs:
            pb_res = loco_macro_pooled_bootstrap(df_strict, loco_oof[(mname, arm_a)], loco_oof[(mname, arm_b)], n_boot=2000, seed=2026)
            refit = refit_map.get(cname, {})
            contrast_rows.append({
                "regime": "4cohort_LOCO", "model": mname, "contrast": cname, "arm_base": arm_a, "arm_comp": arm_b,
                **pb_res, **refit,
            })

    # Checkpoint Stage III outputs immediately before entering Stage IV
    part_df = pd.DataFrame(part_rows)
    loco_df = pd.DataFrame(loco_rows)
    cal_df = pd.DataFrame(cal_rows)
    con_df = pd.DataFrame(contrast_rows)
    for fn, d in [
        ("cross_cohort_prediction_results.csv", part_df),
        ("four_cohort_loco_results.csv", loco_df),
        ("paired_bootstrap_contrasts.csv", con_df),
    ]:
        d.to_csv(RES / fn, index=False)
        d.to_csv(RES_PERM / fn, index=False)
    cal_df.to_csv(RES / "calibration_results.csv", index=False)
    cal_df.to_csv(RES_CAL / "calibration_results.csv", index=False)
    print("Stage III CSVs checkpointed.", flush=True)

    # 3. Stage IV: 5-fold patient-grouped internal CV across all 15 nonempty cohort subsets
    print("Stage IV: Running 5-fold patient-grouped CV across all 15 cohort subsets...", flush=True)
    cv_rows = []
    for sub in all_subs:
        sub_df = df_strict[df_strict["cohort"].isin(sub)].reset_index(drop=True)
        sub_name = "+".join(sub)
        n_pts = int(sub_df["patient_id"].nunique())
        gkf = GroupKFold(n_splits=min(5, n_pts))
        groups = sub_df["patient_id"].to_numpy()
        t_s = np.maximum(sub_df["remaining_sec"].to_numpy(dtype=float), 1e-3)
        ev_s = sub_df["terminated"].to_numpy(dtype=int)
        _, yh_s, wip_s = compute_ipcw_weights(t_s, ev_s, HORIZON)

        for mname in ["M00_EmpiricalBayes", "M01_CoxPH", "M03_RegDiscreteLogit", "M12_XGBoost_Cox", "M14_LightGBM_Discrete", "M17_LogisticHazard"]:
            arms = ["A1_Burden"] if mname == "M00_EmpiricalBayes" else list(LOCKED_ARMS.keys())
            for arm in arms:
                cols = LOCKED_ARMS[arm]
                p_oof = np.full(len(sub_df), np.nan)
                s_oof = np.full((len(sub_df), 12), np.nan)
                for tr_i, te_i in gkf.split(sub_df, groups=groups):
                    st = fit_model_state(mname, sub_df.iloc[tr_i].reset_index(drop=True), cols, seed=2026, device="cuda")
                    p_f, s_f = predict_model_state(st, sub_df.iloc[te_i].reset_index(drop=True))
                    p_oof[te_i] = p_f
                    s_oof[te_i] = s_f
                met = eval_partition_metrics(sub_df, p_oof, s_oof)
                cv_rows.append({
                    "subset": sub_name, "n_cohorts": len(sub),
                    "n_episodes": len(sub_df), "n_patients": n_pts, "n_events_60m": int(sub_df["event_60m"].sum()),
                    "model": mname, "arm": arm, **met,
                })

    part_df = pd.DataFrame(part_rows)
    loco_df = pd.DataFrame(loco_rows)
    cv_df = pd.DataFrame(cv_rows)
    cal_df = pd.DataFrame(cal_rows)
    con_df = pd.DataFrame(contrast_rows)

    for fn, d in [
        ("cross_cohort_prediction_results.csv", part_df),
        ("four_cohort_loco_results.csv", loco_df),
        ("pooled_patient_grouped_cv_results.csv", cv_df),
        ("paired_bootstrap_contrasts.csv", con_df),
    ]:
        d.to_csv(RES / fn, index=False)
        d.to_csv(RES_PERM / fn, index=False)
    cal_df.to_csv(RES / "calibration_results.csv", index=False)
    cal_df.to_csv(RES_CAL / "calibration_results.csv", index=False)

    print("\n=== 4-COHORT LOCO MACRO RESULTS (M03_Reg, M14, M17) ===")
    print(loco_df[loco_df["model"].isin(["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"])][["model", "arm", "macro_auroc", "macro_auroc_ci_lo", "macro_auroc_ci_hi", "macro_brier", "auroc_ZENODO", "harrell_c_index"]].to_string(index=False))
    print("\n=== 4-COHORT PAIRED CONTRASTS ===")
    print(con_df[con_df["model"].isin(["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"])][["model", "contrast", "delta_macro_auroc", "delta_macro_auroc_ci_lo", "delta_macro_auroc_ci_hi", "p_boot_delta_macro_auroc_gt0"]].to_string(index=False))


if __name__ == "__main__":
    main()
