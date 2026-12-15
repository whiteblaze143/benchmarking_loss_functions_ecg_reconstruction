#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 3 (Part 3):
Unified 2,000-Replicate Cohort-Stratified Patient-Clustered Macro-LOCO & Patient-5Fold
Bootstrap Inference, Head-to-Head Contrasts, Calibration Reconciliation, and
Sequential Personalization Integration across Core Models (incl. M17) and M23 SurvivalPFN.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments/af_termination_survival_benchmark/results"
SEED = 2026
N_BOOT = 2000
HORIZON = 3600.0


def compute_ipcw_weights(t_sec: np.ndarray, ev: np.ndarray, horizon: float = HORIZON):
    cens_ev = (1 - ev).astype(int)
    kmc = KaplanMeierFitter().fit(np.minimum(t_sec, horizon), event_observed=cens_ev)
    known = ((ev == 1) & (t_sec <= horizon)) | (t_sec >= horizon - 1e-6)
    y_h = ((ev == 1) & (t_sec <= horizon)).astype(float)
    w = np.zeros(len(t_sec), dtype=float)
    for i in range(len(t_sec)):
        if not known[i]:
            continue
        t_eval = min(float(t_sec[i]), horizon) if (ev[i] == 1 and t_sec[i] <= horizon) else horizon
        g_val = max(0.05, float(kmc.predict(t_eval)))
        w[i] = 1.0 / g_val
    return known, y_h, w


def fast_weighted_auroc_brier(y_c: np.ndarray, w_c: np.ndarray, p_c: np.ndarray):
    """Exact tie-aware weighted AUROC and Brier score (verified against sklearn roc_auc_score)."""
    if len(y_c) < 10:
        return np.nan, np.nan
    pos_mask = y_c > 0.5
    tot_pos = float(np.sum(w_c[pos_mask]))
    tot_neg = float(np.sum(w_c[~pos_mask]))
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return np.nan, np.nan
    brier = float(np.average((y_c - p_c) ** 2, weights=w_c))
    order = np.argsort(-p_c, kind="mergesort")
    p_s = p_c[order]
    wp = np.where(y_c[order] > 0.5, w_c[order], 0.0)
    wn = np.where(y_c[order] <= 0.5, w_c[order], 0.0)
    # Collapse ties cleanly so trapezoid rule is exact for arbitrary ties
    tie_ends = np.r_[np.flatnonzero(np.diff(p_s) != 0), len(p_s) - 1]
    tp_cum = np.cumsum(wp)[tie_ends]
    fp_cum = np.cumsum(wn)[tie_ends]
    tp_curve = np.r_[0.0, tp_cum]
    fp_curve = np.r_[0.0, fp_cum]
    auc = float(np.trapezoid(tp_curve, fp_curve) / (tot_pos * tot_neg))
    return auc, brier


def eval_cal_full(y_h: np.ndarray, w_ipcw: np.ndarray, p_pred: np.ndarray):
    mask = w_ipcw > 0
    y_c = y_h[mask]
    w_c = w_ipcw[mask]
    p_c = np.clip(p_pred[mask], 1e-4, 1.0 - 1e-4)
    mean_obs = float(np.average(y_c, weights=w_c))
    mean_pred = float(np.average(p_c, weights=w_c))
    cal_prob_diff = float(mean_obs - mean_pred)
    logit_p = np.log(p_c / (1.0 - p_c))
    try:
        glm_int = sm.GLM(
            y_c,
            np.ones((len(y_c), 1), dtype=float),
            family=sm.families.Binomial(),
            freq_weights=w_c,
            offset=logit_p,
        ).fit()
        cal_logit_int = float(glm_int.params[0])
    except Exception:
        cal_logit_int = np.nan
    try:
        glm = sm.GLM(y_c, sm.add_constant(logit_p), family=sm.families.Binomial(), freq_weights=w_c).fit()
        cal_slope = float(glm.params[1])
    except Exception:
        cal_slope = np.nan
    return {
        "mean_obs_60m": mean_obs,
        "mean_pred_60m": mean_pred,
        "cal_in_the_large_prob_diff": cal_prob_diff,
        "cal_logit_intercept": cal_logit_int,
        "cal_slope": cal_slope,
    }


def eval_macro_and_pooled(p_pred: np.ndarray, y_h_all: np.ndarray, w_all: np.ndarray, w_coh: np.ndarray, cohs: list[str], coh_masks: dict, idx_by_c=None, idx_all=None):
    if idx_all is None:
        m_all = w_all > 0
        p_auc, p_bri = fast_weighted_auroc_brier(y_h_all[m_all], w_all[m_all], np.clip(p_pred[m_all], 1e-4, 1.0 - 1e-4))
        c_aucs, c_bris = [], []
        for c in cohs:
            mc = coh_masks[c] & (w_coh > 0)
            ca, cb = fast_weighted_auroc_brier(y_h_all[mc], w_coh[mc], np.clip(p_pred[mc], 1e-4, 1.0 - 1e-4))
            c_aucs.append(ca)
            c_bris.append(cb)
        return float(np.mean(c_aucs)), float(np.mean(c_bris)), p_auc, p_bri
    else:
        y_p = y_h_all[idx_all]
        w_p = w_all[idx_all]
        m_p = w_p > 0
        p_auc, p_bri = fast_weighted_auroc_brier(y_p[m_p], w_p[m_p], np.clip(p_pred[idx_all][m_p], 1e-4, 1.0 - 1e-4))
        c_aucs, c_bris = [], []
        for c in cohs:
            ic = idx_by_c[c]
            yc = y_h_all[ic]
            wc = w_coh[ic]
            mc = wc > 0
            ca, cb = fast_weighted_auroc_brier(yc[mc], wc[mc], np.clip(p_pred[ic][mc], 1e-4, 1.0 - 1e-4))
            if not np.isfinite(ca):
                return np.nan, np.nan, np.nan, np.nan
            c_aucs.append(ca)
            c_bris.append(cb)
        return float(np.mean(c_aucs)), float(np.mean(c_bris)), p_auc, p_bri


def main():
    # Self-check tie-aware AUROC against sklearn before running bootstraps
    rng_chk = np.random.default_rng(7)
    y_chk = rng_chk.integers(0, 2, size=200).astype(float)
    w_chk = rng_chk.uniform(0.5, 3.0, size=200)
    p_chk = np.round(rng_chk.uniform(0.05, 0.95, size=200), 1)  # force heavy ties
    auc_fast, _ = fast_weighted_auroc_brier(y_chk, w_chk, p_chk)
    auc_sk = float(roc_auc_score(y_chk, p_chk, sample_weight=w_chk))
    assert abs(auc_fast - auc_sk) < 1e-12, f"AUROC mismatch: {auc_fast} vs {auc_sk}"

    man = pd.read_parquet(RES / "canonical_episode_manifest.parquet").reset_index(drop=True)
    cohs = sorted(man["cohort"].unique())
    coh_masks = {c: (man["cohort"].values == c) for c in cohs}

    _, y_h_all, w_all = compute_ipcw_weights(man["remaining_sec"].values, man["terminated"].astype(int).values)
    w_coh = w_all.copy()
    for c in cohs:
        cm = coh_masks[c]
        _, _, wc = compute_ipcw_weights(man.loc[cm, "remaining_sec"].values, man.loc[cm, "terminated"].astype(int).values)
        w_coh[cm] = wc

    oof_core = pd.read_parquet(RES / "oof_predictions_core.parquet")
    oof_spfn = pd.read_parquet(RES / "oof_predictions_survivalpfn.parquet")
    oof_all = pd.concat([oof_core, oof_spfn], ignore_index=True)

    oof_map = {}
    for (val, m_nm, arm_nm), grp in oof_all.groupby(["validation", "model", "arm"], sort=False):
        g_s = grp.sort_values("row_idx")
        oof_map[(val, m_nm, arm_nm)] = g_s["p_pred"].to_numpy(dtype=float)

    # 1. Merge M23_SurvivalPFN into cohort_specific_performance.csv & calibration_results.csv
    coh_core = pd.read_csv(RES / "cohort_specific_performance.csv")
    coh_spfn = pd.read_csv(RES / "survivalpfn_cohort_performance.csv")
    coh_merged = pd.concat([coh_core, coh_spfn], ignore_index=True).drop_duplicates(subset=["validation", "cohort", "model", "arm"], keep="last")
    coh_merged.to_csv(RES / "cohort_specific_performance.csv", index=False)

    cal_core = pd.read_csv(RES / "calibration_results.csv")
    spfn_arms = ["A1_Burden", "A2_Burden_Density", "A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density", "A8_Pers_VentECG", "A9_VentECG_Density"]
    spfn_cal_rows = []
    for sp_nm in ["LOCO", "Patient_5Fold"]:
        for arm_nm in spfn_arms:
            p_vec = oof_map[(sp_nm, "M23_SurvivalPFN", arm_nm)]
            cm = eval_cal_full(y_h_all, w_all, p_vec)
            spfn_cal_rows.append({"validation": sp_nm, "model": "M23_SurvivalPFN", "arm": arm_nm, **cm})
    cal_merged = pd.concat([cal_core, pd.DataFrame(spfn_cal_rows)], ignore_index=True).drop_duplicates(subset=["validation", "model", "arm"], keep="last")
    cal_merged.to_csv(RES / "calibration_results.csv", index=False)

    # Merge M23_SurvivalPFN ablation + A5 baseline into personalization_feature_ablation.csv
    ab_core = pd.read_csv(RES / "personalization_feature_ablation.csv")
    ab_spfn = pd.read_csv(RES / "survivalpfn_ablation_performance.csv")
    ab_spfn["model"] = "M23_SurvivalPFN"
    base_a5_rows = []
    for sp_nm in ["LOCO", "Patient_5Fold"]:
        for m_nm in ["M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard", "M23_SurvivalPFN"]:
            p_vec = oof_map[(sp_nm, m_nm, "A5_ConvHistory_Pers")]
            ma, mb, pa, pb = eval_macro_and_pooled(p_vec, y_h_all, w_all, w_coh, cohs, coh_masks)
            base_a5_rows.append({
                "validation": sp_nm, "model": m_nm, "arm": "A5_ConvHistory_Pers_Full_11feat",
                "n_features": 11, "macro_auroc_60m": ma, "macro_brier_60m": mb,
                "auroc_60m_pooled": pa, "brier_60m_pooled": pb,
            })
    ab_merged = pd.concat([pd.DataFrame(base_a5_rows), ab_core, ab_spfn], ignore_index=True).drop_duplicates(subset=["validation", "model", "arm"], keep="last")
    ab_merged.to_csv(RES / "personalization_feature_ablation.csv", index=False)

    # 2. Precompute 2,000 cohort-stratified patient-clustered bootstrap replicates
    rng = np.random.default_rng(SEED)
    pts_by_c = {c: np.sort(man.loc[man["cohort"] == c, "patient"].unique()) for c in cohs}
    pt_idx = {p: np.where(man["patient"].values == p)[0] for p in man["patient"].unique()}
    boot_reps = []
    for _ in range(N_BOOT):
        by_c = {}
        parts = []
        for c in cohs:
            chosen = rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True)
            ic = np.concatenate([pt_idx[pt] for pt in chosen])
            by_c[c] = ic
            parts.append(ic)
        boot_reps.append((by_c, np.concatenate(parts)))

    boot_models = [
        "M01_CoxPH", "M02_ElasticNet_Cox", "M03_DiscreteLogit", "M04_Cloglog",
        "M14_LightGBM_Discrete", "M16_DeepSurv", "M17_LogisticHazard", "M23_SurvivalPFN",
    ]
    # Compute replicate metric cache for every (split, model, arm) needed
    rep_cache = {}
    point_cache = {}
    for sp_nm in ["LOCO", "Patient_5Fold"]:
        for m_nm in boot_models:
            for arm_nm in spfn_arms:
                p_vec = oof_map[(sp_nm, m_nm, arm_nm)]
                point_cache[(sp_nm, m_nm, arm_nm)] = eval_macro_and_pooled(p_vec, y_h_all, w_all, w_coh, cohs, coh_masks)
                arr = np.empty((N_BOOT, 4), dtype=float)
                for r_i, (by_c, idx_all) in enumerate(boot_reps):
                    arr[r_i] = eval_macro_and_pooled(p_vec, y_h_all, w_all, w_coh, cohs, coh_masks, by_c, idx_all)
                rep_cache[(sp_nm, m_nm, arm_nm)] = arr
        print(f"Bootstrapped {sp_nm} across all {len(boot_models)} models x {len(spfn_arms)} arms", flush=True)

    # Output A: patient_bootstrap_confidence_intervals.csv (Absolute Performance 95% CIs)
    abs_rows = []
    for sp_nm in ["LOCO", "Patient_5Fold"]:
        for m_nm in boot_models:
            for arm_nm in spfn_arms:
                ma0, mb0, pa0, pb0 = point_cache[(sp_nm, m_nm, arm_nm)]
                arr = rep_cache[(sp_nm, m_nm, arm_nm)]
                v_m = np.all(np.isfinite(arr), axis=1)
                v_arr = arr[v_m]
                abs_rows.append({
                    "validation": sp_nm, "model": m_nm, "arm": arm_nm,
                    "macro_auroc_60m": ma0,
                    "ci95_macro_auroc_lo": float(np.percentile(v_arr[:, 0], 2.5)),
                    "ci95_macro_auroc_hi": float(np.percentile(v_arr[:, 0], 97.5)),
                    "macro_brier_60m": mb0,
                    "ci95_macro_brier_lo": float(np.percentile(v_arr[:, 1], 2.5)),
                    "ci95_macro_brier_hi": float(np.percentile(v_arr[:, 1], 97.5)),
                    "pooled_auroc_60m": pa0,
                    "ci95_pooled_auroc_lo": float(np.percentile(v_arr[:, 2], 2.5)),
                    "ci95_pooled_auroc_hi": float(np.percentile(v_arr[:, 2], 97.5)),
                    "pooled_brier_60m": pb0,
                    "ci95_pooled_brier_lo": float(np.percentile(v_arr[:, 3], 2.5)),
                    "ci95_pooled_brier_hi": float(np.percentile(v_arr[:, 3], 97.5)),
                    "n_valid_reps": int(v_m.sum()),
                })
    pd.DataFrame(abs_rows).to_csv(RES / "patient_bootstrap_confidence_intervals.csv", index=False)

    # Output B: paired_feature_arm_contrasts.csv (Both Macro & Pooled within-replicate paired contrasts)
    contrast_specs = [
        ("B_minus_A_Density_Beyond_ConvHistory", "A3_ConvHistory", "A4_ConvHistory_Density"),
        ("C_minus_A_Personalization_Beyond_ConvHistory", "A3_ConvHistory", "A5_ConvHistory_Pers"),
        ("D_minus_C_Density_Beyond_Personalization", "A5_ConvHistory_Pers", "A6_Pers_Density"),
        ("A2_minus_A1_Density_Beyond_Burden", "A1_Burden", "A2_Burden_Density"),
        ("A9_minus_A8_Density_Beyond_VentECG", "A8_Pers_VentECG", "A9_VentECG_Density"),
    ]
    c_rows = []
    for sp_nm in ["LOCO", "Patient_5Fold"]:
        for m_nm in boot_models:
            for c_lbl, arm_a, arm_b in contrast_specs:
                pt_a = point_cache[(sp_nm, m_nm, arm_a)]
                pt_b = point_cache[(sp_nm, m_nm, arm_b)]
                diff_r = rep_cache[(sp_nm, m_nm, arm_b)] - rep_cache[(sp_nm, m_nm, arm_a)]
                v_m = np.all(np.isfinite(diff_r), axis=1)
                vd = diff_r[v_m]
                c_rows.append({
                    "validation": sp_nm, "model": m_nm, "contrast": c_lbl,
                    "arm_base": arm_a, "arm_comp": arm_b,
                    "delta_macro_auroc": pt_b[0] - pt_a[0],
                    "ci95_delta_macro_auroc_lo": float(np.percentile(vd[:, 0], 2.5)),
                    "ci95_delta_macro_auroc_hi": float(np.percentile(vd[:, 0], 97.5)),
                    "delta_macro_brier": pt_b[1] - pt_a[1],
                    "ci95_delta_macro_brier_lo": float(np.percentile(vd[:, 1], 2.5)),
                    "ci95_delta_macro_brier_hi": float(np.percentile(vd[:, 1], 97.5)),
                    "delta_pooled_auroc": pt_b[2] - pt_a[2],
                    "ci95_delta_pooled_auroc_lo": float(np.percentile(vd[:, 2], 2.5)),
                    "ci95_delta_pooled_auroc_hi": float(np.percentile(vd[:, 2], 97.5)),
                    "delta_pooled_brier": pt_b[3] - pt_a[3],
                    "ci95_delta_pooled_brier_lo": float(np.percentile(vd[:, 3], 2.5)),
                    "ci95_delta_pooled_brier_hi": float(np.percentile(vd[:, 3], 97.5)),
                    "n_valid_reps": int(v_m.sum()),
                })
    pd.DataFrame(c_rows).to_csv(RES / "paired_feature_arm_contrasts.csv", index=False)

    # Output C: head_to_head_model_contrasts.csv
    h2h_pairs = [
        ("M17_LogisticHazard", "M23_SurvivalPFN", "M23_SurvivalPFN_minus_M17_LogisticHazard"),
        ("M03_DiscreteLogit", "M23_SurvivalPFN", "M23_SurvivalPFN_minus_M03_DiscreteLogit"),
        ("M02_ElasticNet_Cox", "M23_SurvivalPFN", "M23_SurvivalPFN_minus_M02_ElasticNet_Cox"),
        ("M03_DiscreteLogit", "M17_LogisticHazard", "M17_LogisticHazard_minus_M03_DiscreteLogit"),
        ("M14_LightGBM_Discrete", "M17_LogisticHazard", "M17_LogisticHazard_minus_M14_LightGBM_Discrete"),
    ]
    h2h_rows = []
    for sp_nm in ["LOCO", "Patient_5Fold"]:
        for arm_nm in ["A3_ConvHistory", "A5_ConvHistory_Pers"]:
            for m_base, m_comp, c_lbl in h2h_pairs:
                pt_a = point_cache[(sp_nm, m_base, arm_nm)]
                pt_b = point_cache[(sp_nm, m_comp, arm_nm)]
                diff_r = rep_cache[(sp_nm, m_comp, arm_nm)] - rep_cache[(sp_nm, m_base, arm_nm)]
                v_m = np.all(np.isfinite(diff_r), axis=1)
                vd = diff_r[v_m]
                h2h_rows.append({
                    "validation": sp_nm, "arm": arm_nm,
                    "model_base": m_base, "model_comp": m_comp, "contrast": c_lbl,
                    "delta_macro_auroc": pt_b[0] - pt_a[0],
                    "ci95_delta_macro_auroc_lo": float(np.percentile(vd[:, 0], 2.5)),
                    "ci95_delta_macro_auroc_hi": float(np.percentile(vd[:, 0], 97.5)),
                    "delta_macro_brier": pt_b[1] - pt_a[1],
                    "ci95_delta_macro_brier_lo": float(np.percentile(vd[:, 1], 2.5)),
                    "ci95_delta_macro_brier_hi": float(np.percentile(vd[:, 1], 97.5)),
                    "delta_pooled_auroc": pt_b[2] - pt_a[2],
                    "ci95_delta_pooled_auroc_lo": float(np.percentile(vd[:, 2], 2.5)),
                    "ci95_delta_pooled_auroc_hi": float(np.percentile(vd[:, 2], 97.5)),
                    "delta_pooled_brier": pt_b[3] - pt_a[3],
                    "ci95_delta_pooled_brier_lo": float(np.percentile(vd[:, 3], 2.5)),
                    "ci95_delta_pooled_brier_hi": float(np.percentile(vd[:, 3], 97.5)),
                    "n_valid_reps": int(v_m.sum()),
                })
    pd.DataFrame(h2h_rows).to_csv(RES / "head_to_head_model_contrasts.csv", index=False)

    # Output D: Sequential Personalization stratified by prior resolved episodes (incl. M17 & M23)
    pers_rows, sup_rows = [], []
    bins_k = [("0_prior", 0, 0), ("1_prior", 1, 1), ("2_prior", 2, 2), ("3_to_5_prior", 3, 5), ("gt5_prior", 6, 9999)]
    k_res = man["f4_n_prior_resolved_60m"].values
    pers_models = [
        ("M00_EmpiricalBayes", "A1_Burden"),
        ("M03_DiscreteLogit", "A3_ConvHistory"),
        ("M03_DiscreteLogit", "A5_ConvHistory_Pers"),
        ("M14_LightGBM_Discrete", "A5_ConvHistory_Pers"),
        ("M17_LogisticHazard", "A3_ConvHistory"),
        ("M17_LogisticHazard", "A5_ConvHistory_Pers"),
        ("M23_SurvivalPFN", "A3_ConvHistory"),
        ("M23_SurvivalPFN", "A5_ConvHistory_Pers"),
    ]
    for b_lbl, lo_k, hi_k in bins_k:
        mk = (k_res >= lo_k) & (k_res <= hi_k)
        sup_rows.append({"prior_resolved_stratum": b_lbl, "n_episodes": int(mk.sum()), "n_patients": int(man.loc[mk, "patient"].nunique())})
        for m_nm, arm_nm in pers_models:
            p_v = oof_map[("LOCO", m_nm, arm_nm)]
            m_pos = mk & (w_all > 0)
            auc_k, bri_k = fast_weighted_auroc_brier(y_h_all[m_pos], w_all[m_pos], np.clip(p_v[m_pos], 1e-4, 1.0 - 1e-4))
            pers_rows.append({
                "prior_resolved_stratum": b_lbl, "model": f"{m_nm}__{arm_nm}",
                "n_episodes": int(mk.sum()), "n_patients": int(man.loc[mk, "patient"].nunique()),
                "auroc_60m": auc_k, "brier_60m": bri_k,
            })
    pd.DataFrame(pers_rows).to_csv(RES / "personalization_benchmark.csv", index=False)
    pd.DataFrame(sup_rows).to_csv(RES / "patient_history_support.csv", index=False)
    print("Completed 04b_macro_bootstrap_and_calibration.py")


if __name__ == "__main__":
    main()
