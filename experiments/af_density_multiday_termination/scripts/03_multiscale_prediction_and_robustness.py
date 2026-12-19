#!/home/mithunmanivannan/.venv/bin/python3
"""
Multiday & Multiscale AF Density — Step 3:
1) Multiscale Prediction Benchmark (Arms A..H across M03, M17, PrevDur+BetaBinom) under
   corrected untruncated IPCW AUROC, Standard Brier, calibration, and paired patient-cluster bootstrap CIs.
   Multi-cohort uses LOCO; Zenodo-only uses 5-fold patient-grouped CV (labeled INTERNAL_NOT_EXTERNAL).
2) Confirmed non-AF gap-merging robustness (0, 5, 10, 30, 60, 120s — never merging unknown) comparing 6h vs 48h.
3) Top-1/2/3 patient-influence leave-out checks at 24h and 48h.
4) Dynamic termination extension across landmarks (6m-120m) and 1h/6h/24h horizons with support flags.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD2 = ROOT / "experiments/af_termination_four_cohort_audit_v2"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
MULTI = ROOT / "experiments/af_density_multiday_termination"
RES = MULTI / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
MULTI_LOCAL = ZDIR / "multiday_density_local"

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(AUD2 / "scripts"))
sys.path.insert(0, str(SPIT / "scripts"))
sys.path.insert(0, str(MULTI / "scripts"))
from density_fast import exact_density
from common_survival import LOCKED_ARMS, HORIZON, fit_model_state, predict_model_state
_m01_a2 = __import__("01_ipcw_audit_and_reeval")
corrected_ipcw_B_numpy = _m01_a2.corrected_ipcw_B_numpy
fast_weighted_auroc_and_briers = _m01_a2.fast_weighted_auroc_and_briers
eval_cal = _m01_a2.eval_cal
_m02_ext = __import__("02_build_four_cohort_manifests")
build_holter_harmonized_intervals = _m02_ext.build_holter_harmonized_intervals
clip_window_intervals = _m02_ext.clip_window_intervals
merge_intervals = _m02_ext.merge_intervals
compute_known_concat_density = _m02_ext.compute_known_concat_density
extract_episodes_from_intervals = _m02_ext.extract_episodes_from_intervals
_m01_sp = __import__("01_covariate_and_boundary_audit")
collapse_adjacent_intervals = _m01_sp.collapse_adjacent_intervals
_m02_md = __import__("02_matched_window_associations_and_baseline")
fit_cox = _m02_md.fit_cox
ext_term = _m02_md.ext_term
_m02_sp = __import__("02_duration_dependence_replication")
fit_weibull_frailty_lt = _m02_sp.fit_weibull_frailty_lt


def eval_cv_predictions(df_u: pd.DataFrame, mname: str, cols: list[str], cv_mode: str) -> np.ndarray:
    df_u = df_u.reset_index(drop=True)
    p_out = np.full(len(df_u), np.nan)
    if cv_mode == "LOCO":
        for c_te in sorted(df_u["cohort"].unique()):
            tr = df_u[df_u["cohort"] != c_te].reset_index(drop=True)
            m_te = (df_u["cohort"] == c_te).to_numpy()
            te = df_u.loc[m_te].reset_index(drop=True)
            st = fit_model_state(mname, tr, cols, seed=2026, device="cpu", horizon=HORIZON)
            p_out[m_te], _ = predict_model_state(st, te)
    else:
        y_bin = ((df_u["terminated"] == 1) & (df_u["remaining_sec"] <= HORIZON)).astype(int).to_numpy()
        n_splits = min(5, int(df_u["patient_id"].nunique()))
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        for tr_i, te_i in sgkf.split(df_u, y_bin, df_u["patient_id"]):
            tr = df_u.iloc[tr_i].reset_index(drop=True)
            te = df_u.iloc[te_i].reset_index(drop=True)
            st = fit_model_state(mname, tr, cols, seed=2026, device="cpu", horizon=HORIZON)
            p_out[te_i], _ = predict_model_state(st, te)
    return p_out


def paired_boot_delta(t_arr: np.ndarray, e_arr: np.ndarray, pt_arr: np.ndarray, p_b: np.ndarray, p_a: np.ndarray, n_rep: int = 1000):
    rng = np.random.default_rng(2026)
    pts = np.unique(pt_arr)
    pt_idx = [np.where(pt_arr == u)[0] for u in pts]
    deltas = []
    for _ in range(n_rep):
        draw = rng.integers(0, len(pt_idx), size=len(pt_idx))
        idx = np.concatenate([pt_idx[j] for j in draw])
        if np.sum((e_arr[idx] == 1) & (t_arr[idx] <= HORIZON)) < 2:
            continue
        _, yb, wb = corrected_ipcw_B_numpy(t_arr[idx], e_arr[idx], HORIZON)
        ab, _, _ = fast_weighted_auroc_and_briers(yb, wb, p_b[idx])
        aa, _, _ = fast_weighted_auroc_and_briers(yb, wb, p_a[idx])
        if np.isfinite(ab) and np.isfinite(aa):
            deltas.append(ab - aa)
    n_val = len(deltas)
    if n_val < 100:
        return np.nan, np.nan, np.nan, n_val, n_rep - n_val
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)), float(np.mean(np.array(deltas) > 0.0)), n_val, n_rep - n_val


def score_preds(d_sub: pd.DataFrame, t_arr: np.ndarray, e_arr: np.ndarray, yc: np.ndarray, wc: np.ndarray, p_vec: np.ndarray, cv_mode: str):
    au_pool, bs_pool, bn_pool = fast_weighted_auroc_and_briers(yc, wc, p_vec)
    cal = eval_cal(yc, wc, p_vec)
    if cv_mode == "LOCO":
        ca, cbs, cbn = [], [], []
        for c in sorted(d_sub["cohort"].unique()):
            m = (d_sub["cohort"] == c).to_numpy()
            _, yc_c, wc_c = corrected_ipcw_B_numpy(t_arr[m], e_arr[m], HORIZON)
            ac, bsc, bnc = fast_weighted_auroc_and_briers(yc_c, wc_c, p_vec[m])
            if np.isfinite(ac):
                ca.append(ac); cbs.append(bsc); cbn.append(bnc)
        return float(np.mean(ca)), float(np.mean(cbs)), float(np.mean(cbn)), cal, au_pool
    return au_pool, bs_pool, bn_pool, cal, au_pool


def run_multiscale_prediction(df_raw: pd.DataFrame):
    print("Multiday Step 3a: Running Multiscale Prediction Benchmark (Arms A-H)...", flush=True)
    df = df_raw.copy()
    # Add safe fill/availability columns (using exact 0.0 when burden == 0, matching common_survival / Audit V2)
    for w_hr in (24, 48):
        df[f"avail_d{w_hr}h"] = df[f"density_unk_as_nonaf_{w_hr}h"].notna().astype(float)
        df[f"b{w_hr}h_fill"] = df[f"burden_full_{w_hr}h"].fillna(0.0)
        df[f"b{w_hr}h_zero"] = (df[f"b{w_hr}h_fill"] <= 1e-12).astype(float)
        df[f"d{w_hr}h_kc_fill"] = np.where(df[f"b{w_hr}h_fill"] <= 1e-12, 0.0, df[f"density_unk_as_nonaf_{w_hr}h"].fillna(1.0))
    df["d6h_fill"] = np.where(df["burden_full_6h"].fillna(0.0) <= 1e-12, 0.0, df["density_strict100_6h"].fillna(1.0))
    df["delta_6_48_fill"] = np.where(df["avail_d48h"] > 0.5, df["d6h_fill"] - df["d48h_kc_fill"], 0.0)

    regimes = [
        ("Matched_48h_95pct_ChronoNonAF_PtGroupedCV", df[(df["unk_frac_6h"] <= 0.05) & (df["unk_frac_48h"] <= 0.05) & df["density_unk_as_nonaf_6h"].notna() & df["density_unk_as_nonaf_48h"].notna()].copy(), "48h", "density_unk_as_nonaf_6h", "burden_full_6h", "density_unk_as_nonaf_48h", "burden_full_48h", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"),
        ("Matched_48h_95pct_UnkAsAF_PtGroupedCV", df[(df["unk_frac_6h"] <= 0.05) & (df["unk_frac_48h"] <= 0.05) & df["density_unk_as_af_6h"].notna() & df["density_unk_as_af_48h"].notna()].copy(), "48h", "density_unk_as_af_6h", "burden_unk_as_af_6h", "density_unk_as_af_48h", "burden_unk_as_af_48h", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"),
        ("Matched_48h_95pct_AgreeBridge_PtGroupedCV", df[(df["unk_frac_6h"] <= 0.05) & (df["unk_frac_48h"] <= 0.05) & df["density_unk_agree_bridge_6h"].notna() & df["density_unk_agree_bridge_48h"].notna()].copy(), "48h", "density_unk_agree_bridge_6h", "burden_full_6h", "density_unk_agree_bridge_48h", "burden_full_48h", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"),
        ("Matched_48h_95pct_ZenodoOnly_PtGroupedCV", df[(df["cohort"] == "ZENODO") & (df["unk_frac_6h"] <= 0.05) & (df["unk_frac_48h"] <= 0.05) & df["density_unk_as_nonaf_6h"].notna() & df["density_unk_as_nonaf_48h"].notna()].copy(), "48h", "density_unk_as_nonaf_6h", "burden_full_6h", "density_unk_as_nonaf_48h", "burden_full_48h", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"),
        ("Matched_24h_100pct_LOCO", df[df["density_strict100_6h"].notna() & df["density_strict100_24h"].notna()].copy(), "24h", "density_strict100_6h", "burden_full_6h", "density_strict100_24h", "burden_full_24h", "LOCO"),
        ("Matched_72h_95pct_ZenodoInternalCV", df[(df["cohort"] == "ZENODO") & (df["unk_frac_6h"] <= 0.05) & (df["unk_frac_72h"] <= 0.05) & df["density_unk_as_nonaf_6h"].notna() & df["density_unk_as_nonaf_72h"].notna()].copy(), "72h", "density_unk_as_nonaf_6h", "burden_full_6h", "density_unk_as_nonaf_72h", "burden_full_72h", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL"),
        ("4Cohort_Strict6h_LOCO_MultiscaleAvail", df[df["is_strict_6h_manifest"]].copy(), "48h_avail", "d6h_fill", "burden_full_6h", "d48h_kc_fill", "b48h_fill", "LOCO"),
    ]

    rows = []
    for r_lbl, d_sub, w_tag, ds_c, bs_c, dl_c, bl_c, cv_mode in regimes:
        d_sub = d_sub.reset_index(drop=True)
        d_sub["delta_scale"] = d_sub[ds_c].to_numpy(float) - d_sub[dl_c].to_numpy(float)
        t_arr = np.maximum(d_sub["remaining_sec"].to_numpy(float), 1e-3)
        e_arr = d_sub["terminated"].to_numpy(int)
        pt_arr = d_sub["patient_id"].to_numpy()
        _, yc, wc = corrected_ipcw_B_numpy(t_arr, e_arr, HORIZON)

        # Harmonize conventional column names cleanly without altering w6h_zero
        d_sub["w6h_density_fill"] = d_sub[ds_c]
        d_sub["w6h_burden"] = d_sub[bs_c]
        conv_cols = LOCKED_ARMS["A3_ConvHistory"]
        pers_cols = LOCKED_ARMS["A5_ConvHistory_Pers"]
        avail_extra = ["avail_d48h", "b48h_zero"] if w_tag == "48h_avail" else []

        arm_specs = [
            ("A_Short6h_BurdenDensity", [bs_c, "w6h_zero", ds_c]),
            ("B_LongW_BurdenDensity", [bl_c, dl_c] + avail_extra),
            ("C_Joint_Short_Long", [bs_c, "w6h_zero", ds_c, bl_c, dl_c] + avail_extra),
            ("D_ConvHistory_A3", conv_cols),
            ("E_ConvPers_A5", pers_cols),
            ("F_E_plus_Short6h_Density", pers_cols + [ds_c]),
            ("G_E_plus_LongW_Density", pers_cols + [dl_c] + avail_extra),
            ("H_E_plus_Multiscale_Density", pers_cols + [ds_c, dl_c, "delta_scale"] + avail_extra),
        ]
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            preds_by_arm = {}
            for arm_lbl, cols in arm_specs:
                p_vec = eval_cv_predictions(d_sub, mname, cols, cv_mode)
                preds_by_arm[arm_lbl] = p_vec

            # Parsimonious PrevDur + Seq BetaBinom comparator
            if mname == "M03_RegDiscreteLogit":
                p_pb = eval_cv_predictions(d_sub, "M03_RegDiscreteLogit", ["log_exact_last_dur", "has_prior_af", "eb_prior_prob_60m"], cv_mode)
                au_pb, bs_pb, bn_pb, cal_pb, _ = score_preds(d_sub, t_arr, e_arr, yc, wc, p_pb, cv_mode)
                rows.append({
                    "regime": r_lbl, "cv_mode": cv_mode, "model": "PrevDur_SeqBetaBinom", "arm": "0_Parsimonious_PrevDur_BetaBinom",
                    "n_episodes": len(d_sub), "n_patients": int(d_sub["patient_id"].nunique()), "n_events_60m": int(((e_arr == 1) & (t_arr <= HORIZON)).sum()),
                    "auroc_corrected": au_pb, "brier_std_corrected": bs_pb, "brier_norm_corrected": bn_pb,
                    "cal_in_large": cal_pb["cal_in_large"], "cal_slope": cal_pb["cal_slope"],
                    "delta_vs_E_A5": np.nan, "delta_ci_lo": np.nan, "delta_ci_hi": np.nan, "boot_prop_gt0": np.nan, "n_valid_boot": 0, "n_invalid_boot": 0,
                })

            for arm_lbl, cols in arm_specs:
                p_vec = preds_by_arm[arm_lbl]
                au, bs, bn, cal, _ = score_preds(d_sub, t_arr, e_arr, yc, wc, p_vec, cv_mode)
                ref_p = preds_by_arm["A_Short6h_BurdenDensity"] if arm_lbl in ("B_LongW_BurdenDensity", "C_Joint_Short_Long") else (preds_by_arm["E_ConvPers_A5"] if arm_lbl in ("F_E_plus_Short6h_Density", "G_E_plus_LongW_Density", "H_E_plus_Multiscale_Density") else None)
                if ref_p is not None:
                    ref_au, _, _, _, _ = score_preds(d_sub, t_arr, e_arr, yc, wc, ref_p, cv_mode)
                    da = au - ref_au
                    c_lo, c_hi, pr0, nv, ninv = paired_boot_delta(t_arr, e_arr, pt_arr, p_vec, ref_p, n_rep=1000)
                else:
                    da = c_lo = c_hi = pr0 = np.nan; nv = ninv = 0
                rows.append({
                    "regime": r_lbl, "cv_mode": cv_mode, "model": mname, "arm": arm_lbl,
                    "n_episodes": len(d_sub), "n_patients": int(d_sub["patient_id"].nunique()), "n_events_60m": int(((e_arr == 1) & (t_arr <= HORIZON)).sum()),
                    "auroc_corrected": au, "brier_std_corrected": bs, "brier_norm_corrected": bn,
                    "cal_in_large": cal["cal_in_large"], "cal_slope": cal["cal_slope"],
                    "delta_vs_E_A5": da, "delta_ci_lo": c_lo, "delta_ci_hi": c_hi, "boot_prop_gt0": pr0, "n_valid_boot": nv, "n_invalid_boot": ninv,
                })
    pd.DataFrame(rows).to_csv(RES / "multiscale_prediction_benchmark.csv", index=False)


def run_segmentation_robustness(iv_four: pd.DataFrame):
    print("Multiday Step 3b: Segmentation & non-AF gap-merging robustness (0,5,10,30,60,120s)...", flush=True)
    # Collapse adjacent segments first, then apply confirmed non-AF gap merging via extract_episodes_from_intervals(bridge_gap_sec=g)
    rows = []
    # Pre-cache collapsed intervals
    rec_g = {k: collapse_adjacent_intervals(gr) for k, gr in iv_four.groupby(["cohort", "patient", "record"], sort=True)}

    for gap_s in [0, 5, 10, 30, 60, 120]:
        # Extract 6h strict (100%) and 48h relaxed (95% knownconcat) using bridged confirmed non-AF intervals
        # Build bridged intervals explicitly (never bridging unknown!)
        bridged_list = []
        for (coh, pt, rec), g in rec_g.items():
            if gap_s == 0:
                g_b = g.copy()
            else:
                g_b = g.copy()
                # Merge pattern [AF, nonAF (dur <= gap_s), AF] -> AF
                changed = True
                while changed and len(g_b) >= 3:
                    changed = False
                    new_rows = []
                    i = 0
                    while i < len(g_b):
                        if (
                            i + 2 < len(g_b)
                            and g_b.loc[i, "rhythm"] == "AF"
                            and g_b.loc[i + 1, "rhythm"] == "nonAF"
                            and g_b.loc[i + 2, "rhythm"] == "AF"
                            and g_b.loc[i + 1, "dur_sec"] <= gap_s + 1e-9
                        ):
                            new_rows.append({"start_sec": g_b.loc[i, "start_sec"], "end_sec": g_b.loc[i + 2, "end_sec"], "dur_sec": g_b.loc[i + 2, "end_sec"] - g_b.loc[i, "start_sec"], "rhythm": "AF"})
                            i += 3
                            changed = True
                        else:
                            new_rows.append(g_b.iloc[i].to_dict())
                            i += 1
                    g_b = collapse_adjacent_intervals(pd.DataFrame(new_rows))
            g_b["cohort"] = coh; g_b["patient"] = pt; g_b["record"] = rec
            bridged_list.append(g_b)
        iv_gap = pd.concat(bridged_list, ignore_index=True)

        # Evaluate 6h (100% strict) & 48h (95% chronological unk_as_nonaf)
        d6 = extract_episodes_from_intervals(iv_gap, lookback_sec=21600.0, landmark_sec=360.0, horizon_sec=3600.0, max_unk_frac=0.0, compute_denom_bounds=True)
        d48 = extract_episodes_from_intervals(iv_gap, lookback_sec=48.0 * 3600.0, landmark_sec=360.0, horizon_sec=3600.0, max_unk_frac=0.05, compute_denom_bounds=True)

        for wlbl, d_w, d_col in [("6h_100pct", d6, "w6h_density"), ("48h_95pct", d48, "w6h_density_unk_as_nonaf")]:
            d_def = d_w[d_w[d_col].notna()].copy()
            d_def["T"] = np.maximum(d_def["remaining_sec"].to_numpy(float), 1e-3)
            d_def["E"] = d_def["terminated"].to_numpy(int)
            d_def["d10"] = d_def[d_col].to_numpy(float) / 0.10
            d_def["b10"] = d_def["w6h_burden"].to_numpy(float) / 0.10
            sat = float(100.0 * ((d_def["w6h_runs"] == 1) & (d_def[d_col] >= 1.0 - 1e-6)).mean()) if len(d_def) else np.nan
            med_d = float(d_def[d_col].median()) if len(d_def) else np.nan
            res_c = fit_cox(d_def, ["d10", "b10"], strata_col="cohort")
            hr, lo, hi, _, p = ext_term(res_c[0], "d10") if res_c else (np.nan,) * 5
            pt_ev = d_def.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
            d_mp = d_def[d_def["patient_id"].isin(pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index)].copy()
            res_p = fit_cox(d_mp, ["d10", "b10"], strata_col="patient_id")
            hr_p, lo_p, hi_p, _, p_p = ext_term(res_p[0], "d10") if res_p else (np.nan,) * 5
            rows.append({
                "gap_merge_sec": gap_s, "window": wlbl, "n_eligible": len(d_w), "n_defined": len(d_def),
                "n_patients": int(d_def["patient_id"].nunique()), "pct_single_run_density_eq1": sat, "median_density": med_d,
                "cox_burden_adj_hr": hr, "ci_lo": lo, "ci_hi": hi, "p_cox": p,
                "patient_strat_hr": hr_p, "pt_ci_lo": lo_p, "pt_ci_hi": hi_p, "pt_p": p_p,
            })
    pd.DataFrame(rows).to_csv(RES / "segmentation_and_saturation_robustness.csv", index=False)


def run_patient_influence(df_raw: pd.DataFrame):
    print("Multiday Step 3c: Patient influence analysis (drop top 1, 2, 3 patients)...", flush=True)
    rows = []
    for w_lbl, d_mask, d_col, b_col in [
        ("24h_100pct", df_raw["density_strict100_6h"].notna() & df_raw["density_strict100_24h"].notna(), "density_strict100_24h", "burden_full_24h"),
        ("48h_95pct", (df_raw["unk_frac_6h"] <= 0.05) & (df_raw["unk_frac_48h"] <= 0.05) & df_raw["density_unk_as_nonaf_48h"].notna(), "density_unk_as_nonaf_48h", "burden_full_48h"),
    ]:
        base_d = df_raw.loc[d_mask].copy()
        base_d["T"] = np.maximum(base_d["remaining_sec"].to_numpy(float), 1e-3)
        base_d["E"] = base_d["terminated"].to_numpy(int)
        base_d["d10"] = base_d[d_col].to_numpy(float) / 0.10
        base_d["b10"] = base_d[b_col].to_numpy(float) / 0.10
        top_pts = list(base_d["patient_id"].value_counts().index)
        for k_drop in [0, 1, 2, 3]:
            drop_set = set(top_pts[:k_drop])
            sub = base_d[~base_d["patient_id"].isin(drop_set)].copy().reset_index(drop=True)
            res = fit_cox(sub, ["d10", "b10"], strata_col="cohort")
            hr, lo, hi, _, p = ext_term(res[0], "d10") if res else (np.nan,) * 5
            # Predictive delta A5+D_long vs A5
            sub["w6h_burden"] = sub[b_col]; sub["w6h_density_fill"] = sub[d_col]
            t_arr = sub["T"].to_numpy(float); e_arr = sub["E"].to_numpy(int)
            _, yc, wc = corrected_ipcw_B_numpy(t_arr, e_arr, HORIZON)
            p_a5 = eval_cv_predictions(sub, "M03_RegDiscreteLogit", LOCKED_ARMS["A5_ConvHistory_Pers"], "PGCV")
            p_g = eval_cv_predictions(sub, "M03_RegDiscreteLogit", LOCKED_ARMS["A5_ConvHistory_Pers"] + [d_col], "PGCV")
            au5, _, _ = fast_weighted_auroc_and_briers(yc, wc, p_a5)
            aug, _, _ = fast_weighted_auroc_and_briers(yc, wc, p_g)
            rows.append({
                "window": w_lbl, "dropped_top_k": k_drop, "dropped_patients": "|".join(sorted(drop_set)) if drop_set else "NONE",
                "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events": int(sub["E"].sum()),
                "hr_d10_burden_adj": hr, "ci_lo": lo, "ci_hi": hi, "p_cox": p,
                "m03_a5_auroc": au5, "m03_a5_plus_dlong_auroc": aug, "delta_auroc": aug - au5,
            })
    pd.DataFrame(rows).to_csv(RES / "patient_influence_multiday.csv", index=False)


def run_dynamic_and_frailty_check(df_raw: pd.DataFrame):
    print("Multiday Step 3d: Dynamic termination & frailty likelihood verification...", flush=True)
    rows = []
    df48 = df_raw[(df_raw["unk_frac_48h"] <= 0.05) & df_raw["density_unk_as_nonaf_48h"].notna() & df_raw["density_unk_as_nonaf_6h"].notna()].copy()
    for lm_m in [6, 15, 30, 60, 120]:
        lm_s = lm_m * 60.0
        sub = df48[df48["dur_sec"] > lm_s + 1e-6].copy()
        sub["T"] = np.maximum(sub["dur_sec"].to_numpy(float) - lm_s, 1e-3)
        sub["E"] = sub["terminated"].to_numpy(int)
        sub["d10_48h"] = sub["density_unk_as_nonaf_48h"] / 0.10
        sub["b10_48h"] = sub["burden_full_48h"] / 0.10
        sub["d10_6h"] = sub["density_unk_as_nonaf_6h"] / 0.10
        sub["b10_6h"] = sub["burden_full_6h"] / 0.10
        for h_hr in [1, 6, 24]:
            h_sec = h_hr * 3600.0
            nev_h = int(((sub["E"] == 1) & (sub["T"] <= h_sec)).sum())
            supported = (len(sub) >= 20) and (sub["patient_id"].nunique() >= 10) and (nev_h >= 5)
            if not supported:
                rows.append({"landmark_min": lm_m, "horizon_hr": h_hr, "support_status": "UNSUPPORTED_LOW_EVENTS_OR_PTS", "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events_horizon": nev_h, "hr_6h": np.nan, "p_6h": np.nan, "hr_48h": np.nan, "p_48h": np.nan, "auroc_6h": np.nan, "auroc_48h": np.nan, "frailty_k": np.nan, "frailty_theta": np.nan})
                continue
            r6 = fit_cox(sub, ["d10_6h", "b10_6h"], strata_col="cohort")
            r48 = fit_cox(sub, ["d10_48h", "b10_48h"], strata_col="cohort")
            hr6, _, _, _, p6 = ext_term(r6[0], "d10_6h") if r6 else (np.nan,) * 5
            hr48, _, _, _, p48 = ext_term(r48[0], "d10_48h") if r48 else (np.nan,) * 5
            # Predictive M03 CV over horizon h_sec
            sub_cv = sub.reset_index(drop=True)
            t_arr = sub_cv["T"].to_numpy(float); e_arr = sub_cv["E"].to_numpy(int)
            _, yc, wc = corrected_ipcw_B_numpy(t_arr, e_arr, h_sec)
            yb = ((e_arr == 1) & (t_arr <= h_sec)).astype(int)
            sgkf = StratifiedGroupKFold(n_splits=min(5, int(sub_cv["patient_id"].nunique())))
            p_p6 = np.full(len(sub_cv), np.nan); p_p48 = np.full(len(sub_cv), np.nan)
            for tr_i, te_i in sgkf.split(sub_cv, yb, sub_cv["patient_id"]):
                tr, te = sub_cv.iloc[tr_i].reset_index(drop=True), sub_cv.iloc[te_i].reset_index(drop=True)
                try:
                    s6 = fit_model_state("M03_RegDiscreteLogit", tr, ["density_unk_as_nonaf_6h", "burden_full_6h"], seed=2026, device="cpu", horizon=h_sec)
                    s48 = fit_model_state("M03_RegDiscreteLogit", tr, ["density_unk_as_nonaf_48h", "burden_full_48h"], seed=2026, device="cpu", horizon=h_sec)
                    p_p6[te_i], _ = predict_model_state(s6, te)
                    p_p48[te_i], _ = predict_model_state(s48, te)
                except Exception:
                    continue
            valid_m = np.isfinite(p_p6) & np.isfinite(p_p48)
            if valid_m.sum() >= 15 and yc[valid_m].sum() >= 3 and yc[valid_m].sum() < valid_m.sum():
                au6, _, _ = fast_weighted_auroc_and_briers(yc[valid_m], wc[valid_m], p_p6[valid_m])
                au48, _, _ = fast_weighted_auroc_and_briers(yc[valid_m], wc[valid_m], p_p48[valid_m])
            else:
                au6, au48 = np.nan, np.nan
            _, pt_c = np.unique(sub_cv["patient_id"].to_numpy(), return_inverse=True)
            fr = fit_weibull_frailty_lt(sub_cv["dur_sec"].to_numpy(float) / 3600.0, e_arr, np.full(len(sub_cv), lm_s / 3600.0), pt_c)
            rows.append({
                "landmark_min": lm_m, "horizon_hr": h_hr, "support_status": "SUPPORTED",
                "n_episodes": len(sub_cv), "n_patients": int(sub_cv["patient_id"].nunique()), "n_events_horizon": nev_h,
                "hr_6h": hr6, "p_6h": p6, "hr_48h": hr48, "p_48h": p48,
                "auroc_6h": au6, "auroc_48h": au48, "frailty_k": fr["shape_k"], "frailty_theta": fr["theta_frailty"],
            })
    pd.DataFrame(rows).to_csv(RES / "multiday_dynamic_termination.csv", index=False)


def main():
    df_multi = pd.read_parquet(MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    iv_four = pd.concat([ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)

    run_multiscale_prediction(df_multi)
    run_segmentation_robustness(iv_four)
    run_patient_influence(df_multi)
    run_dynamic_and_frailty_check(df_multi)

    pb = pd.read_csv(RES / "multiscale_prediction_benchmark.csv")
    print("\n=== MULTISCALE PREDICTION BENCHMARK (M17_LogisticHazard) ===")
    print(pb[pb["model"] == "M17_LogisticHazard"][["regime", "arm", "n_episodes", "n_patients", "auroc_corrected", "delta_vs_E_A5", "delta_ci_lo", "delta_ci_hi"]].to_string(index=False))
    sg = pd.read_csv(RES / "segmentation_and_saturation_robustness.csv")
    print("\n=== SEGMENTATION ROBUSTNESS (6h vs 48h) ===")
    print(sg[["gap_merge_sec", "window", "n_defined", "pct_single_run_density_eq1", "cox_burden_adj_hr", "p_cox"]].to_string(index=False))


if __name__ == "__main__":
    main()
