#!/home/mithunmanivannan/.venv/bin/python3
"""
DENSITY-AF V2.2 Final Reporting Errata (Items 1, 2, 4, 5):
  1. Recovery uncertainty (2,000-rep patient-cluster bootstrap CIs), patient counts
     (eligible, determinate, indeterminate-only), all-eligible sensitivity bounds
     (Indeterminate -> Failure / Success), rename complete_6h_post -> complete_landmark_6h,
     export de-identified CSV manifest, verify immediate post-offset state, and run
     synthetic boundary-condition unit tests.
  2. Fixed-grid 128 defined-density cohort breakdown (IRIDIA, SHDB, LTAFDB, Macro vs Pooled)
     and 90-100% burden share of the carry-forward MAE advantage from frozen CSV.
  4. Export full model-based and lifelines sandwich covariance matrices (no bootstrap refit).
"""
import importlib.util
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
TD_DIR = ROOT / "experiments/density_af_transition_dynamics"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout"

SEED = 2027
N_BOOT = 2000

# Import eval_recovery_after_offset & prepare_common_ref_datasets cleanly
def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

mod03 = _load_mod("mod03", OUT_DIR / "03_v2_2_recovery_and_paired_opportunity.py")
mod01 = _load_mod("mod01", OUT_DIR / "01_v2_2_robust_cox_and_bootstrap.py")


def run_synthetic_unit_tests():
    eval_fn = mod03.eval_recovery_after_offset
    # 1. Exact 60-min boundary: AF starts at t_off + 3600.0 -> Failure
    st_na, _, t_re, ev = eval_fn(100.0, 5000.0, np.array([100.0, 3700.0]), [], None, 3600.0)
    assert st_na == "Failure" and ev == 1 and abs(t_re - 3600.0) < 1e-9, (st_na, t_re, ev)

    # 2. Just after 60-min boundary: AF starts at t_off + 3600.001 -> Success
    st_na, _, t_re, ev = eval_fn(100.0, 5000.0, np.array([100.0, 3700.001]), [], None, 3600.0)
    assert st_na == "Success" and ev == 1 and abs(t_re - 3600.001) < 1e-9, (st_na, t_re, ev)

    # 3. Unknown interval at 1800s before 60m -> Indeterminate
    st_na, st_sin, t_re, ev = eval_fn(100.0, 5000.0, np.array([100.0]), [(1900.0, 2000.0)], [], 3600.0)
    assert st_na == "Indeterminate" and st_sin == "Indeterminate" and ev == 0 and abs(t_re - 1800.0) < 1e-9

    # 4. Recording boundary at 2500s (< t_off + 3600) -> Indeterminate
    st_na, st_sin, t_re, ev = eval_fn(100.0, 2600.0, np.array([100.0]), [], [], 3600.0)
    assert st_na == "Indeterminate" and st_sin == "Indeterminate" and ev == 0 and abs(t_re - 2500.0) < 1e-9

    # 5. Non-sinus (e.g. AT/AFL) before 60m -> non-AF Success, confirmed sinus Failure
    st_na, st_sin, t_re, ev = eval_fn(100.0, 5000.0, np.array([100.0]), [], [(500.0, 600.0)], 3600.0)
    assert st_na == "Success" and st_sin == "Failure" and ev == 0

    # 6. Immediate AF reinitiation at t_off + 0.001 -> Failure
    st_na, _, t_re, ev = eval_fn(100.0, 5000.0, np.array([100.0, 100.001]), [], None, 3600.0)
    assert st_na == "Failure" and ev == 1 and abs(t_re - 0.001) < 1e-9

    print("Synthetic boundary-condition unit tests: ALL 6 PASSED")


def verify_immediate_post_offset_state(man: pd.DataFrame):
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    g0_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    n_exact_af_at_toff_raw = 0
    n_exact_af_at_toff_g0 = 0
    imm_states = []
    for _, r in man.iterrows():
        k = (r["cohort"], r["record"])
        t_off = float(r["offset_sec"])
        g = ri_by_rec[k]
        g0 = g0_by_rec.get(k, pd.DataFrame())
        if np.any(np.abs(g.loc[g["rhythm"] == "AF", "start_sec"].values - t_off) <= 1e-9):
            n_exact_af_at_toff_raw += 1
        if len(g0) and np.any(np.abs(g0["onset_sec"].values - t_off) <= 1e-9):
            n_exact_af_at_toff_g0 += 1
        after = g[g["end_sec"] > t_off + 1e-9]
        imm_states.append(str(after.iloc[0]["rhythm"]) if len(after) else "recording_end")
    vc = pd.Series(imm_states).value_counts().to_dict()
    print(f"Immediate post-offset verification (N={len(man)}): exact_af_at_toff_raw={n_exact_af_at_toff_raw}, exact_af_at_toff_g0={n_exact_af_at_toff_g0}, immediate_rhythm={vc}")


def compute_subset_metrics(sub: pd.DataFrame, pfx: str):
    st_col = f"{pfx}_nonaf_60m_status"
    sin_col = f"{pfx}_sinus_60m_status"
    t_col = f"{pfx}_time_to_reinit_min"
    e_col = f"{pfx}_reinit_event"

    sub = sub.copy()
    sub["w_elig"] = 1.0 / sub.groupby("patient")["run_id"].transform("count")

    # Non-AF complete case (excluding Indeterminate)
    det = sub[sub[st_col].isin(["Success", "Failure"])].copy()
    if len(det) > 0:
        det["w_det"] = 1.0 / det.groupby("patient")["run_id"].transform("count")
        p_nonaf_eqpt = float(np.average((det[st_col] == "Success").astype(float), weights=det["w_det"]))
        p_nonaf_ep = float((det[st_col] == "Success").mean())
    else:
        p_nonaf_eqpt, p_nonaf_ep = np.nan, np.nan

    # Non-AF all-eligible sensitivity bounds (preserving original all-eligible weights!)
    p_nonaf_fail_bound = float(np.average((sub[st_col] == "Success").astype(float), weights=sub["w_elig"]))
    p_nonaf_succ_bound = float(np.average(sub[st_col].isin(["Success", "Indeterminate"]).astype(float), weights=sub["w_elig"]))

    # Sinus (SHDB + LTAFDB)
    sin_elig = sub[sub[sin_col] != "NA_cohort"].copy()
    sin_det = sin_elig[sin_elig[sin_col].isin(["Success", "Failure"])].copy()
    if len(sin_det) > 0:
        sin_det["w_sdet"] = 1.0 / sin_det.groupby("patient")["run_id"].transform("count")
        p_sin_eqpt = float(np.average((sin_det[sin_col] == "Success").astype(float), weights=sin_det["w_sdet"]))
        p_sin_ep = float((sin_det[sin_col] == "Success").mean())
    else:
        p_sin_eqpt, p_sin_ep = np.nan, np.nan

    if len(sin_elig) > 0:
        sin_elig["w_selig"] = 1.0 / sin_elig.groupby("patient")["run_id"].transform("count")
        p_sin_fail_bound = float(np.average((sin_elig[sin_col] == "Success").astype(float), weights=sin_elig["w_selig"]))
        p_sin_succ_bound = float(np.average(sin_elig[sin_col].isin(["Success", "Indeterminate"]).astype(float), weights=sin_elig["w_selig"]))
    else:
        p_sin_fail_bound, p_sin_succ_bound = np.nan, np.nan

    kmf = KaplanMeierFitter()
    kmf.fit(sub[t_col].values, event_observed=sub[e_col].values, weights=sub["w_elig"].values)
    reinit_60 = float(1.0 - kmf.predict(60.0))
    free_60 = 1.0 - reinit_60
    return {
        "p_nonaf_eqpt": p_nonaf_eqpt,
        "p_nonaf_ep": p_nonaf_ep,
        "p_nonaf_fail_bound": p_nonaf_fail_bound,
        "p_nonaf_succ_bound": p_nonaf_succ_bound,
        "p_sin_eqpt": p_sin_eqpt,
        "p_sin_ep": p_sin_ep,
        "p_sin_fail_bound": p_sin_fail_bound,
        "p_sin_succ_bound": p_sin_succ_bound,
        "km_reinit_60": reinit_60,
        "km_free_60": free_60,
    }


def errata1_recovery_bootstrap():
    print("\n--- Errata 1: Recovery Bootstrap CIs, Patient Counts & Bounds ---")
    man = pd.read_parquet(OUT_DIR / "corrected_recovery_endpoint_manifest.parquet")
    if "complete_6h_post" in man.columns:
        man = man.rename(columns={"complete_6h_post": "complete_landmark_6h"})
        man.to_parquet(OUT_DIR / "corrected_recovery_endpoint_manifest.parquet", index=False)

    verify_immediate_post_offset_state(man)

    # De-identified repository-accessible CSV manifest
    pts_sorted = sorted(man["patient"].unique())
    pt_map = {p: f"PT_{i+1:03d}" for i, p in enumerate(pts_sorted)}
    deid = man.copy()
    deid["anon_patient_id"] = deid["patient"].map(pt_map)
    deid["episode_seq_in_patient"] = deid.groupby("patient")["onset_sec"].rank(method="first").astype(int)
    keep_cols = [
        "cohort", "anon_patient_id", "episode_seq_in_patient", "complete_landmark_6h",
        "future_af_min_6h", "harm_nonaf_60m_status", "harm_sinus_60m_status",
        "harm_time_to_reinit_min", "harm_reinit_event",
        "raw_nonaf_60m_status", "raw_sinus_60m_status",
        "raw_time_to_reinit_min", "raw_reinit_event",
    ]
    deid[keep_cols].to_csv(OUT_DIR / "corrected_recovery_endpoint_manifest_deidentified.csv", index=False)

    orig_sum = pd.read_csv(OUT_DIR / "corrected_recovery_endpoint_summary.csv")
    subsets = {
        "All_EarlyTerm_Harmonized": (man, "harm"),
        "All_EarlyTerm_Raw": (man, "raw"),
        "Complete6h_Only_Harmonized": (man[man["complete_landmark_6h"]].copy(), "harm"),
        "IRIDIA_EarlyTerm_Harmonized": (man[man["cohort"] == "IRIDIA"].copy(), "harm"),
        "SHDB_EarlyTerm_Harmonized": (man[man["cohort"] == "SHDB"].copy(), "harm"),
        "LTAFDB_EarlyTerm_Harmonized": (man[man["cohort"] == "LTAFDB"].copy(), "harm"),
    }

    rng = np.random.default_rng(SEED)
    new_cols = []
    for _, row in orig_sum.iterrows():
        lbl = row["subset"]
        sub, pfx = subsets[lbl]
        st_col = f"{pfx}_nonaf_60m_status"
        sin_col = f"{pfx}_sinus_60m_status"

        elig_pts = set(sub["patient"].unique())
        det_pts = set(sub.loc[sub[st_col].isin(["Success", "Failure"]), "patient"].unique())
        ind_only_pts = elig_pts - det_pts

        sin_elig_pts = set(sub.loc[sub[sin_col] != "NA_cohort", "patient"].unique())
        sin_det_pts = set(sub.loc[sub[sin_col].isin(["Success", "Failure"]), "patient"].unique())
        sin_ind_only_pts = sin_elig_pts - sin_det_pts

        pt_est = compute_subset_metrics(sub, pfx)

        cohs = sorted(sub["cohort"].unique())
        pts_by_c = {c: sub.loc[sub["cohort"] == c, "patient"].unique() for c in cohs}
        pt_idx = {p: np.where(sub["patient"].values == p)[0] for p in sub["patient"].unique()}

        boot_vals = {k: [] for k in ["p_nonaf_eqpt", "p_nonaf_fail_bound", "p_nonaf_succ_bound", "p_sin_eqpt", "km_reinit_60", "km_free_60"]}
        for _ in range(N_BOOT):
            bi, pids = [], []
            k_pt = 0
            for c in cohs:
                for pt_id in rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True):
                    ix = pt_idx[pt_id]
                    bi.extend(ix)
                    pids.extend([k_pt] * len(ix))
                    k_pt += 1
            db = sub.iloc[bi].copy().reset_index(drop=True)
            db["patient"] = pids
            m_b = compute_subset_metrics(db, pfx)
            for k in boot_vals:
                if np.isfinite(m_b[k]):
                    boot_vals[k].append(m_b[k])

        def ci(k):
            a = boot_vals[k]
            if len(a) == 0:
                return np.nan, np.nan
            return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

        na_lo, na_hi = ci("p_nonaf_eqpt")
        fb_lo, fb_hi = ci("p_nonaf_fail_bound")
        sb_lo, sb_hi = ci("p_nonaf_succ_bound")
        sin_lo, sin_hi = ci("p_sin_eqpt")
        kmr_lo, kmr_hi = ci("km_reinit_60")
        kmf_lo, kmf_hi = ci("km_free_60")

        new_cols.append({
            "n_eligible_patients": len(elig_pts),
            "n_determinate_patients": len(det_pts),
            "n_indeterminate_only_patients": len(ind_only_pts),
            "n_sinus_eligible_patients": len(sin_elig_pts),
            "n_sinus_determinate_patients": len(sin_det_pts),
            "n_sinus_indeterminate_only_patients": len(sin_ind_only_pts),
            "p_nonaf_60m_eqpt_ci95_lo": na_lo,
            "p_nonaf_60m_eqpt_ci95_hi": na_hi,
            "p_nonaf_60m_bound_ind_as_fail": pt_est["p_nonaf_fail_bound"],
            "p_nonaf_60m_bound_ind_as_fail_ci95_lo": fb_lo,
            "p_nonaf_60m_bound_ind_as_fail_ci95_hi": fb_hi,
            "p_nonaf_60m_bound_ind_as_succ": pt_est["p_nonaf_succ_bound"],
            "p_nonaf_60m_bound_ind_as_succ_ci95_lo": sb_lo,
            "p_nonaf_60m_bound_ind_as_succ_ci95_hi": sb_hi,
            "p_sinus_60m_eqpt_ci95_lo": sin_lo,
            "p_sinus_60m_eqpt_ci95_hi": sin_hi,
            "p_sinus_60m_bound_ind_as_fail": pt_est["p_sin_fail_bound"],
            "p_sinus_60m_bound_ind_as_succ": pt_est["p_sin_succ_bound"],
            "km_reinit_prob_60m_ci95_lo": kmr_lo,
            "km_reinit_prob_60m_ci95_hi": kmr_hi,
            "km_freedom_60m": pt_est["km_free_60"],
            "km_freedom_60m_ci95_lo": kmf_lo,
            "km_freedom_60m_ci95_hi": kmf_hi,
            "km_censoring_assumption": "dependent_on_independent_censoring",
        })

    merged_sum = pd.concat([orig_sum, pd.DataFrame(new_cols)], axis=1)
    merged_sum.to_csv(OUT_DIR / "corrected_recovery_endpoint_summary.csv", index=False)
    print(merged_sum[["subset", "n_eligible_patients", "n_determinate_patients", "n_indeterminate_only_patients", "p_durable_nonaf_60m_eqpt_excl_ind", "p_nonaf_60m_eqpt_ci95_lo", "p_nonaf_60m_eqpt_ci95_hi", "p_nonaf_60m_bound_ind_as_fail", "p_nonaf_60m_bound_ind_as_succ"]].to_string(index=False))


def errata2_fixed_grid_defined_density_cohorts():
    print("\n--- Errata 2: Fixed-Grid 128 Defined-Density Cohort Breakdown ---")
    fg = pd.read_csv(OUT_DIR / "fixed_grid_patient_predictions.csv")
    m_df = pd.read_csv(OUT_DIR / "fixed_grid_state_stratified_metrics.csv")
    # Remove any prior errata rows if re-run
    m_df = m_df[~m_df["stratum"].str.startswith("DefinedDensity_")].copy()

    def_fg = fg[fg["pre_density"].notna()].copy().reset_index(drop=True)
    y = def_fg["fut_af_min"].values
    models = ["1_Burden_CarryForward", "2_Burden_Plus_Indicators", "3_Conv_History", "4_Conv_Plus_Charitos", "5_Conv_Plus_Butkuviene"]

    rng = np.random.default_rng(SEED)
    new_rows = []
    for s_name, mask, is_macro in [
        ("DefinedDensity_MacroCohort", np.ones(len(def_fg), dtype=bool), True),
        ("DefinedDensity_Pooled", np.ones(len(def_fg), dtype=bool), False),
        ("DefinedDensity_IRIDIA", (def_fg["cohort"] == "IRIDIA").values, False),
        ("DefinedDensity_SHDB", (def_fg["cohort"] == "SHDB").values, False),
        ("DefinedDensity_LTAFDB", (def_fg["cohort"] == "LTAFDB").values, False),
    ]:
        idx = np.where(mask)[0]
        y_s = y[idx]
        c_s = def_fg.loc[idx, "cohort"].values
        base_err = np.abs(y_s - def_fg.loc[idx, "pred_3_Conv_History"].values)

        for mnm in models:
            p_s = def_fg.loc[idx, f"pred_{mnm}"].values
            err_s = np.abs(y_s - p_s)
            signed_s = p_s - y_s
            if is_macro:
                sub_c = sorted(np.unique(c_s))
                mae_v = float(np.mean([np.mean(err_s[c_s == c]) for c in sub_c]))
                rmse_v = float(np.mean([np.sqrt(mean_squared_error(y_s[c_s == c], p_s[c_s == c])) for c in sub_c]))
                sig_v = float(np.mean([np.mean(signed_s[c_s == c]) for c in sub_c]))
                b_mae = float(np.mean([np.mean(base_err[c_s == c]) for c in sub_c]))
                pts_c = {c: np.where(c_s == c)[0] for c in sub_c}
                boot_d = [float(np.mean([np.mean((err_s - base_err)[rng.choice(pts_c[c], size=len(pts_c[c]), replace=True)]) for c in sub_c])) for _ in range(N_BOOT)]
            else:
                mae_v = float(mean_absolute_error(y_s, p_s))
                rmse_v = float(np.sqrt(mean_squared_error(y_s, p_s)))
                sig_v = float(np.mean(signed_s))
                b_mae = float(np.mean(base_err))
                diff_v = err_s - base_err
                boot_d = [float(np.mean(diff_v[rng.integers(0, len(idx), size=len(idx))])) for _ in range(N_BOOT)]

            new_rows.append({
                "stratum": s_name,
                "n_patients": int(len(idx)),
                "mean_obs_fut_af_min": float(np.mean(y_s)),
                "model": mnm,
                "mae_min": mae_v,
                "rmse_min": rmse_v,
                "mean_signed_error_min": sig_v,
                "delta_mae_vs_conv_history": mae_v - b_mae,
                "ci95_delta_mae_lo": float(np.percentile(boot_d, 2.5)),
                "ci95_delta_mae_hi": float(np.percentile(boot_d, 97.5)),
            })

    out_m = pd.concat([m_df, pd.DataFrame(new_rows)], ignore_index=True)
    out_m.to_csv(OUT_DIR / "fixed_grid_state_stratified_metrics.csv", index=False)

    # Share of 128-patient carry-forward advantage from 19 patients with 90-100% burden
    b90 = def_fg[def_fg["pre_burden"] >= 0.90]
    adv_total = float(np.sum(np.abs(def_fg["fut_af_min"] - def_fg["pred_3_Conv_History"]) - np.abs(def_fg["fut_af_min"] - def_fg["pred_1_Burden_CarryForward"])))
    adv_90 = float(np.sum(np.abs(b90["fut_af_min"] - b90["pred_3_Conv_History"]) - np.abs(b90["fut_af_min"] - b90["pred_1_Burden_CarryForward"])))
    print(f"90-100% burden share (N={len(b90)}/{len(def_fg)}): {adv_90:.2f} / {adv_total:.2f} patient-min = {100.0 * adv_90 / adv_total:.1f}%")
    print(pd.DataFrame(new_rows)[pd.DataFrame(new_rows)["model"].isin(["1_Burden_CarryForward", "3_Conv_History", "4_Conv_Plus_Charitos"])][["stratum", "n_patients", "model", "mae_min"]].to_string(index=False))


def errata4_export_cox_covariances():
    print("\n--- Errata 4: Export Full Model-Based & Sandwich Covariance Matrices ---")
    m_df = pd.read_parquet(TD_DIR / "matched_transition_manifest.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")
    m_A, m_B, m_C = mod01.prepare_common_ref_datasets(m_df, exp_df)

    cov_export = {}
    for m_name, d_raw in [("ModelA_Full_CommonRef", m_A), ("ModelB_MatchedObs_CommonRef", m_B), ("ModelC_PastOnly_CommonRef", m_C)]:
        d = mod01.add_wb_cols(d_raw)
        d["strata_joint"] = d["cohort"] + "_" + d["transition_type"]
        is_T = (d["transition_type"] == "T_termination").astype(float)
        is_R = 1.0 - is_T
        for v in ["D_W", "D_B", "B_W", "B_B"]:
            d[f"{v}_T"] = d[v] * is_T
            d[f"{v}_R"] = d[v] * is_R
        for ec in mod01.CONV_COLS:
            d[f"{ec}_T"] = d[ec] * is_T
            d[f"{ec}_R"] = d[ec] * is_R

        for adj_name, use_conv in [("burden_adjusted", False), ("conv_history_adjusted", True)]:
            cols_j = ["D_W_T", "D_B_T", "B_W_T", "B_B_T", "D_W_R", "D_B_R", "B_W_R", "B_B_R"]
            if use_conv:
                for ec in mod01.CONV_COLS:
                    cols_j.extend([f"{ec}_T", f"{ec}_R"])
            cph_J, sand_J = mod01.fit_lifelines_robust_with_sandwich(d, cols_j, "strata_joint")
            cov_export[f"{m_name}__{adj_name}"] = {
                "columns": cols_j,
                "params": cph_J.params_[cols_j].to_dict(),
                "model_based_variance_matrix": cph_J.variance_matrix_.loc[cols_j, cols_j].values.tolist(),
                "lifelines_sandwich_covariance_matrix": sand_J.loc[cols_j, cols_j].values.tolist(),
            }

    (OUT_DIR / "cox_covariance_matrices.json").write_text(json.dumps(cov_export, indent=2))
    print(f"Exported cox_covariance_matrices.json ({len(cov_export)} models)")


def main():
    run_synthetic_unit_tests()
    errata1_recovery_bootstrap()
    errata2_fixed_grid_defined_density_cohorts()
    errata4_export_cox_covariances()


if __name__ == "__main__":
    main()
