#!/home/mithunmanivannan/.venv/bin/python3
"""
Spitaler-Aligned Extension — Step 4:
1) Continuous-time Recency-Weighted AF Exposure M_tau(t0) across tau in {15m,30m,1h,2h,4h,6h,12h},
   synthetic early-vs-recent benchmark (tau=2h -> 9.0% vs 66.5% at 33.3% burden, density=1.0),
   and nested-LOCO tau selection vs Burden, Density, PrevDur, Recency, and Prior Termination Outcomes
   using Audit V2 corrected untruncated IPCW + Level B bootstrap CIs.
2) Corrected predictable risk-set time-varying Cox (fixed risk-set entry log1p(start/3600)) and
   dynamic next-60m termination models across supported elapsed landmarks (6m, 15m, 30m, 60m, 120m).
Note: M_tau(t0) is an exploratory statistical exposure metric, NOT validated electrical remodelling.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD2 = ROOT / "experiments/af_termination_four_cohort_audit_v2"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
RES = SPIT / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
SPIT_LOCAL = ZDIR / "spitaler_aligned_local"

sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(AUD2 / "scripts"))
sys.path.insert(0, str(SPIT / "scripts"))
from common_survival import LOCKED_ARMS, HORIZON, add_eb_prior_column, fit_model_state, predict_model_state
_m01_a2 = __import__("01_ipcw_audit_and_reeval")
corrected_ipcw_B_numpy = _m01_a2.corrected_ipcw_B_numpy
fast_weighted_auroc_and_briers = _m01_a2.fast_weighted_auroc_and_briers
eval_cal = _m01_a2.eval_cal
_m02_ext = __import__("02_build_four_cohort_manifests")
build_holter_harmonized_intervals = _m02_ext.build_holter_harmonized_intervals
extract_episodes_from_intervals = _m02_ext.extract_episodes_from_intervals
_m01_sp = __import__("01_covariate_and_boundary_audit")
collapse_adjacent_intervals = _m01_sp.collapse_adjacent_intervals

TAU_GRID = [
    ("15m", 900.0),
    ("30m", 1800.0),
    ("1h", 3600.0),
    ("2h", 7200.0),
    ("4h", 14400.0),
    ("6h", 21600.0),
    ("12h", 43200.0),
]


def compute_m_tau(g: pd.DataFrame, t0: float, tau_sec: float, max_lookback: float) -> tuple[float, float]:
    """
    Exact continuous-time exponentially weighted AF exposure over [max(rec_start, t0 - max_lookback), t0):
      numerator = sum_{AF in [a,b]} tau * (exp(-(t0-b)/tau) - exp(-(t0-a)/tau))
      denom = sum_{known in [a,b]} tau * (exp(-(t0-b)/tau) - exp(-(t0-a)/tau))
    Returns (m_tau_known_norm, known_weight_fraction).
    """
    rec_start = float(g["start_sec"].min())
    w0 = max(rec_start, t0 - max_lookback)
    if t0 <= w0 + 1e-9:
        return np.nan, 0.0
    s = np.maximum(g["start_sec"].to_numpy(float), w0)
    e = np.minimum(g["end_sec"].to_numpy(float), t0)
    rhy = g["rhythm"].to_numpy()
    m = e > s + 1e-9
    if not np.any(m):
        return np.nan, 0.0
    s, e, rhy = s[m], e[m], rhy[m]
    wt = np.exp(-(t0 - e) / tau_sec) - np.exp(-(t0 - s) / tau_sec)
    num = float(np.sum(wt[rhy == "AF"]))
    den_known = float(np.sum(wt[rhy != "unknown"]))
    den_full = float(1.0 - np.exp(-(t0 - w0) / tau_sec))
    val = num / den_known if den_known > 1e-12 else np.nan
    cov = den_known / den_full if den_full > 1e-12 else 0.0
    return float(np.clip(val, 0.0, 1.0)) if np.isfinite(val) else np.nan, float(cov)


def verify_synthetic_m_tau():
    """Verify exact Section 7 synthetic early-vs-recent histories (6h window, 33.3% burden, density=1.0)."""
    g_early = pd.DataFrame([{"start_sec": 0.0, "end_sec": 7200.0, "rhythm": "AF"}, {"start_sec": 7200.0, "end_sec": 21600.0, "rhythm": "nonAF"}])
    g_rec = pd.DataFrame([{"start_sec": 0.0, "end_sec": 14400.0, "rhythm": "nonAF"}, {"start_sec": 14400.0, "end_sec": 21600.0, "rhythm": "AF"}])
    rows = []
    for tlbl, tsec in TAU_GRID:
        me, ce = compute_m_tau(g_early, 21600.0, tsec, 21600.0)
        mr, cr = compute_m_tau(g_rec, 21600.0, tsec, 21600.0)
        rows.append({"tau_label": tlbl, "tau_sec": tsec, "early_2h_af_val": me, "recent_2h_af_val": mr, "ratio_recent_to_early": mr / max(me, 1e-12)})
    df_s = pd.DataFrame(rows)
    df_s.to_csv(RES / "recency_exposure_synthetic_check.csv", index=False)
    r2 = df_s[df_s["tau_label"] == "2h"].iloc[0]
    assert abs(r2["early_2h_af_val"] - 0.090) < 0.002 and abs(r2["recent_2h_af_val"] - 0.665) < 0.002
    print(f"Synthetic M_tau check passed (tau=2h: early={r2['early_2h_af_val']:.4f}, recent={r2['recent_2h_af_val']:.4f}).", flush=True)


def run_recency_exposure_benchmark(enriched: pd.DataFrame, rec_cache: dict):
    print("Step 4a: Computing continuous-time M_tau(t0) & nested LOCO benchmark...", flush=True)
    df = enriched.copy()
    for tlbl, tsec in TAU_GRID:
        w_lim = max(21600.0, 4.0 * tsec)
        vals_6h, vals_ex = [], []
        for _, r in df.iterrows():
            g = rec_cache[(r["cohort"], r["record"])]
            t0 = float(r["onset_sec"])
            v6, _ = compute_m_tau(g, t0, tsec, 21600.0)
            vex, cov = compute_m_tau(g, t0, tsec, w_lim)
            vals_6h.append(v6)
            vals_ex.append(vex if cov >= 0.80 else np.nan)
        df[f"m_tau6h_{tlbl}"] = vals_6h
        df[f"m_tauExp_{tlbl}"] = vals_ex

    df["L_prev_any"] = np.log1p(df["prior_dur_any_sec"].fillna(0.0).to_numpy(float) / 60.0)
    df["R_rec_full"] = np.log1p(df["recency_confirmed_full_sec"].fillna(df["obs_hist_len_sec"]).to_numpy(float) / 60.0)
    df["has_conf_term"] = df["has_confirmed_prior_term"].astype(float)

    # Precompute IPCW per cohort
    coh_ipcw = {}
    for c in sorted(df["cohort"].unique()):
        sub = df[df["cohort"] == c]
        _, yc, wc = corrected_ipcw_B_numpy(np.maximum(sub["remaining_sec"].to_numpy(float), 1e-3), sub["terminated"].to_numpy(int), HORIZON)
        coh_ipcw[c] = (yc, wc)

    def eval_loco(df_use: pd.DataFrame, mname: str, cols: list[str], spec_name: str):
        cohs = sorted(df_use["cohort"].unique())
        all_p = np.full(len(df_use), np.nan)
        aucs, bstds, bnorms = [], [], []
        pt_vecs, y_vecs, w_vecs, p_vecs = [], [], [], []
        for c_te in cohs:
            tr = df_use[df_use["cohort"] != c_te].reset_index(drop=True)
            m_te = (df_use["cohort"] == c_te).to_numpy()
            te = df_use.loc[m_te].reset_index(drop=True)
            st = fit_model_state(mname, tr, cols, seed=2026, device="cpu", horizon=HORIZON)
            p_te, _ = predict_model_state(st, te)
            all_p[m_te] = p_te
            yc, wc = coh_ipcw[c_te]
            a, bs, bn = fast_weighted_auroc_and_briers(yc, wc, p_te)
            aucs.append(a); bstds.append(bs); bnorms.append(bn)
            pt_vecs.append(te["patient_id"].to_numpy()); y_vecs.append(yc); w_vecs.append(wc); p_vecs.append(p_te)
        # Level B 1000-rep bootstrap (precomputed cohorts, strict macro CI)
        rng = np.random.default_rng(2026)
        boot_mac = []
        coh_t = [np.maximum(df_use.loc[df_use["cohort"] == c, "remaining_sec"].to_numpy(float), 1e-3) for c in cohs]
        coh_e = [df_use.loc[df_use["cohort"] == c, "terminated"].to_numpy(int) for c in cohs]
        for _ in range(1000):
            ba = []
            for ci in range(len(cohs)):
                pts = np.unique(pt_vecs[ci])
                draw = rng.choice(pts, size=len(pts), replace=True)
                idx = np.concatenate([np.where(pt_vecs[ci] == u)[0] for u in draw])
                _, yb, wb = corrected_ipcw_B_numpy(coh_t[ci][idx], coh_e[ci][idx], HORIZON)
                ab, _, _ = fast_weighted_auroc_and_briers(yb, wb, p_vecs[ci][idx])
                ba.append(ab)
            if all(np.isfinite(ba)):
                boot_mac.append(float(np.mean(ba)))
        ci_lo, ci_hi = (float(np.percentile(boot_mac, 2.5)), float(np.percentile(boot_mac, 97.5))) if len(boot_mac) >= 500 else (np.nan, np.nan)
        return {
            "cohort_set": "4Cohort" if len(cohs) == 4 else "3Cohort_NoZenodo",
            "model": mname, "feature_spec": spec_name, "n_episodes": len(df_use),
            "macro_auroc_corrected": float(np.mean(aucs)),
            "levelB_ci_lo": ci_lo, "levelB_ci_hi": ci_hi,
            "macro_brier_std_corrected": float(np.mean(bstds)),
            "macro_brier_norm_corrected": float(np.mean(bnorms)),
            "selected_taus": "",
        }

    def eval_nested_tau_loco(df_use: pd.DataFrame, mname: str, base_cols: list[str], spec_name: str):
        cohs = sorted(df_use["cohort"].unique())
        aucs, bstds, bnorms = [], [], []
        sel_taus = []
        for c_out in cohs:
            rem = [c for c in cohs if c != c_out]
            tr_out = df_use[df_use["cohort"] != c_out].reset_index(drop=True)
            te_out = df_use[df_use["cohort"] == c_out].reset_index(drop=True)
            # Inner LOCO selection of tau exclusively inside tr_out
            best_tau, best_in_auc = None, -1.0
            for tlbl, _ in TAU_GRID:
                col_t = f"m_tau6h_{tlbl}"
                in_a = []
                for c_in in rem:
                    tr_in = tr_out[tr_out["cohort"] != c_in].reset_index(drop=True)
                    te_in = tr_out[tr_out["cohort"] == c_in].reset_index(drop=True)
                    st = fit_model_state(mname, tr_in, base_cols + [col_t], seed=2026, device="cpu", horizon=HORIZON)
                    p_in, _ = predict_model_state(st, te_in)
                    yi, wi = coh_ipcw[c_in]
                    a_i, _, _ = fast_weighted_auroc_and_briers(yi, wi, p_in)
                    if np.isfinite(a_i):
                        in_a.append(a_i)
                m_in = float(np.mean(in_a)) if in_a else -1.0
                if m_in > best_in_auc:
                    best_in_auc = m_in; best_tau = tlbl
            sel_taus.append(f"{c_out}:{best_tau}")
            st_o = fit_model_state(mname, tr_out, base_cols + [f"m_tau6h_{best_tau}"], seed=2026, device="cpu", horizon=HORIZON)
            p_o, _ = predict_model_state(st_o, te_out)
            yo, wo = coh_ipcw[c_out]
            ao, bso, bno = fast_weighted_auroc_and_briers(yo, wo, p_o)
            aucs.append(ao); bstds.append(bso); bnorms.append(bno)
        return {
            "cohort_set": "4Cohort" if len(cohs) == 4 else "3Cohort_NoZenodo",
            "model": mname, "feature_spec": spec_name, "n_episodes": len(df_use),
            "macro_auroc_corrected": float(np.mean(aucs)),
            "levelB_ci_lo": np.nan, "levelB_ci_hi": np.nan,
            "macro_brier_std_corrected": float(np.mean(bstds)),
            "macro_brier_norm_corrected": float(np.mean(bnorms)),
            "selected_taus": "|".join(sel_taus),
        }

    rows = []
    for df_u in [df, df[df["cohort"] != "ZENODO"].reset_index(drop=True)]:
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            rows.append(eval_loco(df_u, mname, ["w6h_burden", "w6h_zero"], "01_Burden"))
            rows.append(eval_loco(df_u, mname, ["w6h_density_fill", "w6h_zero"], "02_Density"))
            rows.append(eval_loco(df_u, mname, ["L_prev_any", "R_rec_full", "has_prior_af", "has_conf_term"], "03_PrevDur_Recovery"))
            for tlbl, _ in TAU_GRID:
                rows.append(eval_loco(df_u, mname, [f"m_tau6h_{tlbl}"], f"04_Mtau6h_{tlbl}_Alone"))
            rows.append(eval_nested_tau_loco(df_u, mname, [], "05_Mtau6h_NestedSelected_Alone"))
            rows.append(eval_nested_tau_loco(df_u, mname, ["w6h_burden", "w6h_zero"], "06_Burden_Plus_NestedMtau"))
            rows.append(eval_loco(df_u, mname, LOCKED_ARMS["A3_ConvHistory"], "07_ConvHistory_A3"))
            rows.append(eval_loco(df_u, mname, LOCKED_ARMS["A5_ConvHistory_Pers"], "08_ConvPers_A5"))
            rows.append(eval_nested_tau_loco(df_u, mname, LOCKED_ARMS["A5_ConvHistory_Pers"], "09_A5_Plus_NestedMtau"))
    pd.DataFrame(rows).to_csv(RES / "recency_weighted_exposure_benchmark.csv", index=False)


def run_corrected_riskset_tv_cox(enriched: pd.DataFrame):
    """Predictable fixed-grid risk-set time-varying Cox (uses risk-set start time, never stop/event time)."""
    print("Step 4b: Corrected predictable risk-set time-varying Cox...", flush=True)
    df = enriched[enriched["w6h_density"].notna()].copy()
    df["T"] = np.maximum(df["remaining_sec"].to_numpy(float), 1e-3)
    df["E"] = df["terminated"].to_numpy(int)
    df["d10"] = df["w6h_density"].to_numpy(float) / 0.10
    df["b10"] = df["w6h_burden"].to_numpy(float) / 0.10
    cuts = np.array([0.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0, 7200.0, 14400.0, 1e9])

    def build_riskset_df(sub_df: pd.DataFrame) -> pd.DataFrame:
        out = []
        for idx, r in sub_df.iterrows():
            ti, ei = float(r["T"]), int(r["E"])
            for k in range(len(cuts) - 1):
                a, b = cuts[k], cuts[k + 1]
                if ti <= a:
                    break
                stop_k = min(ti, b)
                ev_k = int((ei == 1) and (ti > a) and (ti <= b))
                out.append({
                    "cohort": r["cohort"], "patient_id": r["patient_id"],
                    "start": a, "stop": stop_k, "E": ev_k,
                    "d10": float(r["d10"]), "b10": float(r["b10"]),
                    "d10_x_logstart": float(r["d10"]) * float(np.log1p(a / 3600.0)),
                })
        return pd.DataFrame(out)

    tv_rows = []
    for slbl, sub_s in [("4Cohort", df), ("3Cohort_NoZenodo", df[df["cohort"] != "ZENODO"])]:
        rs_df = build_riskset_df(sub_s)
        cph_c = CoxPHFitter(penalizer=1e-4).fit(
            rs_df[["start", "stop", "E", "d10", "b10", "d10_x_logstart", "cohort", "patient_id"]],
            duration_col="stop", entry_col="start", event_col="E", strata="cohort", cluster_col="patient_id", robust=True
        )
        # Patient-stratified counterpart
        pt_ev = sub_s.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
        mp_pts = pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index
        rs_mp = build_riskset_df(sub_s[sub_s["patient_id"].isin(mp_pts)]).assign(_cluster_id=lambda d: d["patient_id"])
        cph_p = CoxPHFitter(penalizer=1e-4).fit(
            rs_mp[["start", "stop", "E", "d10", "b10", "d10_x_logstart", "patient_id", "_cluster_id"]],
            duration_col="stop", entry_col="start", event_col="E", strata="patient_id", cluster_col="_cluster_id", robust=True
        )
        for st_lbl, cph_u, n_ep, n_pt in [
            ("CohortStrat", cph_c, len(sub_s), int(sub_s["patient_id"].nunique())),
            ("PatientStrat", cph_p, int(sub_s["patient_id"].isin(mp_pts).sum()), len(mp_pts)),
        ]:
            b0, se0, p0 = float(cph_u.params_["d10"]), float(cph_u.summary.loc["d10", "se(coef)"]), float(cph_u.summary.loc["d10", "p"])
            bi, sei, pi = float(cph_u.params_["d10_x_logstart"]), float(cph_u.summary.loc["d10_x_logstart", "se(coef)"]), float(cph_u.summary.loc["d10_x_logstart", "p"])
            tv_rows.append({
                "cohort_set": slbl, "stratification": st_lbl, "n_episodes": n_ep, "n_patients": n_pt,
                "base_d10_hr": float(np.exp(b0)), "base_d10_ci_lo": float(np.exp(b0 - 1.96 * se0)), "base_d10_ci_hi": float(np.exp(b0 + 1.96 * se0)), "base_d10_p": p0,
                "tv_d10_x_logstart_hr": float(np.exp(bi)), "tv_ci_lo": float(np.exp(bi - 1.96 * sei)), "tv_ci_hi": float(np.exp(bi + 1.96 * sei)), "tv_p": pi,
            })
    pd.DataFrame(tv_rows).to_csv(RES / "corrected_riskset_tv_cox.csv", index=False)


def run_dynamic_landmark_models(iv_four: pd.DataFrame):
    print("Step 4c: Dynamic prediction across supported elapsed landmarks...", flush=True)
    temp_dir = EXT_LOCAL / "temp_audit"
    landmarks_min = [6, 15, 30, 60, 120]
    rows = []
    pooled_frames = []

    for lm_m in landmarks_min:
        f_cache = temp_dir / f"landmark_{lm_m}m.parquet"
        d_lm = pd.read_parquet(f_cache) if f_cache.exists() else extract_episodes_from_intervals(iv_four, lookback_sec=21600.0, landmark_sec=lm_m * 60.0, horizon_sec=3600.0, max_unk_frac=0.0)
        d_lm["elapsed_min"] = float(lm_m)
        d_lm["log_elapsed_min"] = float(np.log(lm_m))
        d_lm["recency_for_dyn"] = np.where(d_lm["w6h_recency_sec"].notna(), np.log1p(d_lm["w6h_recency_sec"] / 60.0), np.log1p(360.0))
        pooled_frames.append(d_lm)

        for coh_lbl, sub_d in [("4Cohort", d_lm), ("3Cohort_NoZenodo", d_lm[d_lm["cohort"] != "ZENODO"])]:
            cohs_ok = [c for c, g in sub_d.groupby("cohort") if len(g) >= 8 and g["event_60m"].sum() >= 2]
            sub_u = sub_d[sub_d["cohort"].isin(cohs_ok)].reset_index(drop=True)
            specs = [
                ("01_Elapsed_Baseline", "M00_KaplanMeier", []),
                ("02_Elapsed_Plus_Burden", "M03_RegDiscreteLogit", ["w6h_burden", "w6h_zero"]),
                ("03_Elapsed_Plus_Density", "M03_RegDiscreteLogit", ["w6h_density_fill", "w6h_zero"]),
                ("04_Elapsed_Plus_PrevDur_Rec", "M03_RegDiscreteLogit", ["log_exact_last_dur", "has_prior_af", "recency_for_dyn"]),
                ("05_Elapsed_Plus_PriorTerm", "M03_RegDiscreteLogit", ["f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m"]),
                ("06_Complete_A6", "M03_RegDiscreteLogit", LOCKED_ARMS["A6_Pers_Density"]),
            ]
            for mlbl, mtype, cols in specs:
                ca, cbs = [], []
                all_y, all_w, all_p = [], [], []
                for c_te in cohs_ok:
                    tr = sub_u[sub_u["cohort"] != c_te].reset_index(drop=True)
                    te = sub_u[sub_u["cohort"] == c_te].reset_index(drop=True)
                    st = fit_model_state(mtype, tr, cols, seed=2026, device="cpu", horizon=HORIZON)
                    p_te, _ = predict_model_state(st, te)
                    _, yc, wc = corrected_ipcw_B_numpy(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
                    a, bs, _ = fast_weighted_auroc_and_briers(yc, wc, p_te)
                    if np.isfinite(a):
                        ca.append(a); cbs.append(bs)
                    all_y.append(yc); all_w.append(wc); all_p.append(p_te)
                cal = eval_cal(np.concatenate(all_y), np.concatenate(all_w), np.concatenate(all_p)) if all_y else {}
                rows.append({
                    "cohort_set": coh_lbl, "landmark_min": lm_m, "model": mlbl,
                    "n_cohorts": len(cohs_ok), "cohorts_included": "|".join(sorted(cohs_ok)),
                    "n_episodes": len(sub_u), "n_patients": int(sub_u["patient_id"].nunique()), "n_events_60m": int(sub_u["event_60m"].sum()),
                    "macro_auroc_corrected": float(np.mean(ca)) if ca else np.nan,
                    "macro_brier_std_corrected": float(np.mean(cbs)) if cbs else np.nan,
                    "cal_in_large": cal.get("cal_in_large", np.nan), "cal_slope": cal.get("cal_slope", np.nan),
                })

    # Joint cross-landmark model that explicitly includes log(elapsed_min)
    pool_df = pd.concat(pooled_frames, ignore_index=True)
    for mlbl, cols in [
        ("JOINT_Elapsed_Only", ["log_elapsed_min"]),
        ("JOINT_Elapsed_Plus_Burden", ["log_elapsed_min", "w6h_burden", "w6h_zero"]),
        ("JOINT_Elapsed_Plus_PrevDur_Rec", ["log_elapsed_min", "log_exact_last_dur", "has_prior_af", "recency_for_dyn"]),
        ("JOINT_Elapsed_Plus_PriorTerm", ["log_elapsed_min", "eb_prior_prob_60m", "f4_n_prior_resolved_60m"]),
        ("JOINT_Elapsed_Plus_A5", ["log_elapsed_min"] + LOCKED_ARMS["A5_ConvHistory_Pers"]),
    ]:
        cohs = sorted(pool_df["cohort"].unique())
        ca, cbs = [], []
        for c_te in cohs:
            tr = pool_df[pool_df["cohort"] != c_te].reset_index(drop=True)
            te = pool_df[pool_df["cohort"] == c_te].reset_index(drop=True)
            st = fit_model_state("M03_RegDiscreteLogit", tr, cols, seed=2026, device="cpu", horizon=HORIZON)
            p_te, _ = predict_model_state(st, te)
            _, yc, wc = corrected_ipcw_B_numpy(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
            a, bs, _ = fast_weighted_auroc_and_briers(yc, wc, p_te)
            if np.isfinite(a):
                ca.append(a); cbs.append(bs)
        rows.append({
            "cohort_set": "4Cohort_JointMultiLandmark", "landmark_min": -1, "model": mlbl,
            "n_cohorts": len(cohs), "cohorts_included": "|".join(cohs),
            "n_episodes": len(pool_df), "n_patients": int(pool_df["patient_id"].nunique()), "n_events_60m": int(pool_df["event_60m"].sum()),
            "macro_auroc_corrected": float(np.mean(ca)), "macro_brier_std_corrected": float(np.mean(cbs)),
            "cal_in_large": np.nan, "cal_slope": np.nan,
        })

    pd.DataFrame(rows).to_csv(RES / "dynamic_prediction_landmarks.csv", index=False)


def main():
    verify_synthetic_m_tau()
    enriched = pd.read_parquet(SPIT_LOCAL / "spitaler_enriched_manifest.parquet")
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    iv_four = pd.concat([ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)

    rec_cache = {}
    for (coh, pt, rec), g_raw in iv_four.groupby(["cohort", "patient", "record"], sort=False):
        rec_cache[(coh, rec)] = collapse_adjacent_intervals(g_raw)

    run_recency_exposure_benchmark(enriched, rec_cache)
    run_corrected_riskset_tv_cox(enriched)
    run_dynamic_landmark_models(iv_four)

    print("\n=== RECENCY EXPOSURE BENCHMARK (4-COHORT M17) ===")
    rb = pd.read_csv(RES / "recency_weighted_exposure_benchmark.csv")
    print(rb[(rb["cohort_set"] == "4Cohort") & (rb["model"] == "M17_LogisticHazard")][["feature_spec", "macro_auroc_corrected", "levelB_ci_lo", "levelB_ci_hi", "macro_brier_std_corrected", "selected_taus"]].to_string(index=False))
    print("\n=== CORRECTED RISK-SET TIME-VARYING COX ===")
    print(pd.read_csv(RES / "corrected_riskset_tv_cox.csv").to_string(index=False))


if __name__ == "__main__":
    main()
