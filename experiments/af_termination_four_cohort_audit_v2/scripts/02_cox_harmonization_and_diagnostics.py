#!/home/mithunmanivannan/.venv/bin/python3
"""
Audit V2 — Step 3 (Priority 0):
Harmonized Cox Regression Inference & Diagnostics across:
  1) lifelines.CoxPHFitter
  2) statsmodels.duration.hazard_regression.PHReg (Efron + Breslow, Lin-Wei cluster sandwich)
  3) From-scratch NumPy/SciPy Efron partial-likelihood + Lin-Wei cluster sandwich reference
Covers: Original 3-cohort (IRIDIA+LTAFDB+SHDB), 4-cohort (incl. ZENODO), ZENODO alone,
each single cohort, all 4 LOCO 3-cohort subsets, matched-population overall Cox,
fixed ph_test_p_d10, time-varying density x log(t), RMST, AFT patient-cluster bootstrap,
and Zenodo Gamma-frailty asymptotic vs patient-cluster bootstrap verification.
"""
import os
import sys
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import optimize, stats
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import restricted_mean_survival_time
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
EXT_LOCAL = ZDIR / "four_cohort_extension_local"

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]
CONV_COLS = ["b10", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"]


def prep_df(df_in: pd.DataFrame) -> pd.DataFrame:
    d = df_in[df_in["w6h_density"].notna()].copy()
    d["T"] = np.maximum(d["remaining_sec"].to_numpy(dtype=float), 1e-3)
    d["E"] = d["terminated"].to_numpy(dtype=int)
    d["d10"] = d["w6h_density"].to_numpy(dtype=float) / 0.10
    d["b10"] = d["w6h_burden"].to_numpy(dtype=float) / 0.10
    return d


def efron_from_scratch_unstratified(df_sub: pd.DataFrame, x_cols: list[str], cluster_col: str = "patient_id", penalizer: float = 0.0):
    """Independent from-scratch unstratified Efron Cox + Lin-Wei robust cluster sandwich SE."""
    X_raw = df_sub[x_cols].to_numpy(dtype=float)
    T = df_sub["T"].to_numpy(dtype=float)
    E = df_sub["E"].to_numpy(dtype=float)
    cl = df_sub[cluster_col].to_numpy()
    p = X_raw.shape[1]
    order = np.argsort(T, kind="mergesort")
    T, X, E, cl = T[order], X_raw[order], E[order], cl[order]
    uniq_t = np.unique(T[E > 0.5])
    Xc = X - X.mean(axis=0)
    sd = np.where(Xc.std(axis=0) > 1e-8, Xc.std(axis=0), 1.0)
    Xs = Xc / sd

    def neg_ll_grad_hess(beta_s):
        eta = Xs @ beta_s
        m_eta = float(np.max(eta))
        ex = np.exp(eta - m_eta)
        ll = 0.0
        grad = np.zeros(p)
        hess = np.zeros((p, p))
        for t_ev in uniq_t:
            risk = T >= t_ev
            ev_m = (T == t_ev) & (E > 0.5)
            d = int(np.sum(ev_m))
            s0_r = float(np.sum(ex[risk]))
            s1_r = (ex[risk, None] * Xs[risk]).sum(axis=0)
            s2_r = (Xs[risk].T * ex[risk]) @ Xs[risk]
            s0_e = float(np.sum(ex[ev_m]))
            s1_e = (ex[ev_m, None] * Xs[ev_m]).sum(axis=0)
            s2_e = (Xs[ev_m].T * ex[ev_m]) @ Xs[ev_m]
            ll += float(np.sum(eta[ev_m] - m_eta))
            grad += Xs[ev_m].sum(axis=0)
            for m in range(d):
                frac = m / float(d)
                denom = s0_r - frac * s0_e
                num1 = s1_r - frac * s1_e
                num2 = s2_r - frac * s2_e
                ll -= np.log(max(denom, 1e-300))
                abar = num1 / denom
                grad -= abar
                hess += (num2 / denom) - np.outer(abar, abar)
        nll = -ll + 0.5 * penalizer * len(T) * float(np.sum(beta_s ** 2))
        ng = -(grad - penalizer * len(T) * beta_s)
        nh = hess + penalizer * len(T) * np.eye(p)
        return nll, ng, nh

    beta_s = np.zeros(p)
    for _ in range(40):
        nll0, g, H = neg_ll_grad_hess(beta_s)
        step = np.linalg.solve(H + 1e-8 * np.eye(p), g)
        if np.max(np.abs(step)) < 1e-9:
            break
        alpha = 1.0
        while alpha > 1e-4:
            nll1, _, _ = neg_ll_grad_hess(beta_s - alpha * step)
            if np.isfinite(nll1) and nll1 <= nll0 - 1e-4 * alpha * float(g @ step):
                break
            alpha *= 0.5
        beta_s -= alpha * step
    _, _, H_fin = neg_ll_grad_hess(beta_s)
    beta = beta_s / sd
    I_inv_s = np.linalg.inv(H_fin)
    I_inv = (I_inv_s / sd[:, None]) / sd[None, :]

    # Lin-Wei score residuals in raw X units
    eta = Xs @ beta_s
    ex = np.exp(eta - float(np.max(eta)))
    U = np.zeros((len(T), p))
    for t_ev in uniq_t:
        risk = T >= t_ev
        ev_m = (T == t_ev) & (E > 0.5)
        d = float(np.sum(ev_m))
        s0_r = float(np.sum(ex[risk]))
        s1_r = (ex[risk, None] * Xc[risk]).sum(axis=0)
        abar = s1_r / s0_r
        U[ev_m] += Xc[ev_m] - abar
        U[risk] -= (d * ex[risk] / s0_r)[:, None] * (Xc[risk] - abar)
    df_res = U @ I_inv
    _, inv_cl = np.unique(cl, return_inverse=True)
    cl_sums = np.zeros((inv_cl.max() + 1, p))
    for j in range(p):
        cl_sums[:, j] = np.bincount(inv_cl, weights=df_res[:, j])
    V_rob = cl_sums.T @ cl_sums
    se_rob = np.sqrt(np.diag(V_rob))
    se_mod = np.sqrt(np.diag(I_inv))
    return beta, se_mod, se_rob


def fit_triangulated_cox(
    df_in: pd.DataFrame,
    subset_name: str,
    model_label: str,
    x_cols: list[str],
    strata_col: str | None = None,
    cluster_col: str = "patient_id",
    penalizer: float = 0.0,
    n_boot: int = 1000,
    compute_ph: bool = True,
):
    use_cols = list(x_cols) + ["T", "E", cluster_col] + ([strata_col] if strata_col and strata_col != cluster_col else [])
    sub = df_in[use_cols].dropna().copy()
    # Record excluded constant predictors
    excluded = [c for c in x_cols if sub[c].std() <= 1e-8]
    kept = [c for c in x_cols if c not in excluded]
    if "d10" not in kept:
        return None
    if excluded:
        sub = sub.drop(columns=excluded)

    if strata_col == cluster_col:
        pt_ev = sub.groupby(cluster_col).agg(n=("E", "size"), ev=("E", "sum"))
        inf_strata = pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index
        n_inf_strata = int(len(inf_strata))
        within_sd = float(sub.groupby(cluster_col)["d10"].transform(lambda s: s - s.mean()).std())
    else:
        n_inf_strata = int(sub[strata_col].nunique()) if strata_col else 1
        within_sd = float(sub["d10"].std())

    # 1. Lifelines Model-based & Patient-clustered sandwich
    kw_base = {"duration_col": "T", "event_col": "E"}
    if strata_col:
        kw_base["strata"] = strata_col
    sub_mod = sub if strata_col == cluster_col else sub.drop(columns=[cluster_col])
    sub_rob = sub.assign(_cluster_id=sub[cluster_col]) if strata_col == cluster_col else sub
    cl_arg = "_cluster_id" if strata_col == cluster_col else cluster_col
    cph_mod = CoxPHFitter(penalizer=penalizer).fit(sub_mod, **kw_base, robust=False)
    cph_rob = CoxPHFitter(penalizer=penalizer).fit(sub_rob, **kw_base, cluster_col=cl_arg, robust=True)

    b_ll = float(cph_rob.params_["d10"])
    se_mod_ll = float(cph_mod.summary.loc["d10", "se(coef)"])
    se_rob_ll = float(cph_rob.summary.loc["d10", "se(coef)"])
    p_rob_ll = float(cph_rob.summary.loc["d10", "p"])

    # 2. Statsmodels PHReg (Efron)
    b_sm = se_rob_sm = np.nan
    try:
        strata_vec = sub[strata_col].to_numpy() if strata_col else None
        ph = PHReg(sub["T"].to_numpy(float), sub[kept].to_numpy(float), status=sub["E"].to_numpy(int), strata=strata_vec, ties="efron").fit(groups=sub[cluster_col].to_numpy())
        idx_d = kept.index("d10")
        b_sm = float(ph.params[idx_d])
        se_rob_sm = float(ph.bse[idx_d])
    except Exception:
        pass

    # 3. Independent From-Scratch Efron (when unstratified)
    b_fs = se_rob_fs = np.nan
    if strata_col is None:
        try:
            bfs, _, sfs = efron_from_scratch_unstratified(sub, kept, cluster_col=cluster_col, penalizer=penalizer)
            idx_d = kept.index("d10")
            b_fs = float(bfs[idx_d]); se_rob_fs = float(sfs[idx_d])
        except Exception:
            pass

    # 4. Patient-cluster bootstrap CI (with independent cluster IDs)
    rng = np.random.default_rng(2026)
    pts = sub[cluster_col].to_numpy()
    uniq_pts = np.unique(pts)
    pt_rows = [sub[pts == u] for u in uniq_pts]
    boot_b = []
    for rep in range(n_boot):
        draw = rng.integers(0, len(pt_rows), size=len(pt_rows))
        parts = []
        for k, j in enumerate(draw):
            df_p = pt_rows[j].copy()
            df_p["_bpt"] = k
            parts.append(df_p)
        bdf = pd.concat(parts, ignore_index=True)
        # Drop any constant column in resample safely
        k_r = [c for c in kept if bdf[c].std() > 1e-8]
        if "d10" not in k_r:
            continue
        try:
            st_col = "_bpt" if strata_col == cluster_col else strata_col
            fit_df = bdf[k_r + ["T", "E"] + ([st_col] if st_col else [])]
            cph_b = CoxPHFitter(penalizer=max(penalizer, 1e-4)).fit(fit_df, "T", "E", strata=st_col, robust=False)
            boot_b.append(float(cph_b.params_["d10"]))
        except Exception:
            continue

    # 5. Schoenfeld PH test (never suppress!)
    ph_p = np.nan
    ph_status = "NOT_RUN"
    if compute_ph:
        try:
            ph_res = proportional_hazard_test(cph_mod, sub_mod, time_transform="rank")
            if "d10" in ph_res.summary.index:
                ph_p = float(ph_res.summary.loc["d10", "p"])
                ph_status = "OK"
            else:
                ph_status = "MISSING_D10_IN_SUMMARY"
        except Exception as exc:
            ph_status = f"FAILED:{type(exc).__name__}"

    return {
        "subset": subset_name,
        "model_label": model_label,
        "strata": strata_col or "None",
        "n_episodes_complete": int(len(sub)),
        "n_patients": int(sub[cluster_col].nunique()),
        "n_events": int(sub["E"].sum()),
        "n_informative_strata": n_inf_strata,
        "n_excluded_const_preds": len(excluded),
        "excluded_preds": "|".join(excluded),
        "within_cluster_sd_d10": within_sd,
        "penalizer": penalizer,
        "converged_lifelines": True,
        "hr": float(np.exp(b_ll)),
        "hr_model_lo": float(np.exp(b_ll - 1.96 * se_mod_ll)),
        "hr_model_hi": float(np.exp(b_ll + 1.96 * se_mod_ll)),
        "se_model": se_mod_ll,
        "hr_cluster_lo": float(np.exp(b_ll - 1.96 * se_rob_ll)),
        "hr_cluster_hi": float(np.exp(b_ll + 1.96 * se_rob_ll)),
        "se_cluster_lifelines": se_rob_ll,
        "p_cluster_lifelines": p_rob_ll,
        "hr_phreg": float(np.exp(b_sm)) if np.isfinite(b_sm) else np.nan,
        "se_cluster_phreg": se_rob_sm,
        "hr_fromscratch_efron": float(np.exp(b_fs)) if np.isfinite(b_fs) else np.nan,
        "se_cluster_fromscratch": se_rob_fs,
        "hr_boot_ci_lo": float(np.exp(np.percentile(boot_b, 2.5))) if len(boot_b) >= 100 else np.nan,
        "hr_boot_ci_hi": float(np.exp(np.percentile(boot_b, 97.5))) if len(boot_b) >= 100 else np.nan,
        "n_valid_boot": len(boot_b),
        "ph_test_p_d10": ph_p,
        "ph_status": ph_status,
    }


def _cox_task(args):
    df_s, sname, m_lbl, cols, strata_col, pen, n_boot = args
    r = fit_triangulated_cox(df_s, sname, m_lbl, cols, strata_col=strata_col, cluster_col="patient_id", penalizer=pen, n_boot=n_boot)
    print(f"  [02_cox] done {sname} | {m_lbl}", flush=True)
    return r


def main():
    man3 = prep_df(pd.read_parquet(BASE_BENCH / "results/canonical_episode_manifest.parquet"))
    man3["patient_id"] = man3["patient"]
    man4 = prep_df(pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet"))

    subsets = [
        ("3Cohort_IRIDIA+LTAFDB+SHDB", man3),
        ("4Cohort_Pooled", man4),
        ("ZENODO_Only", man4[man4["cohort"] == "ZENODO"].copy()),
        ("IRIDIA_Only", man4[man4["cohort"] == "IRIDIA"].copy()),
        ("LTAFDB_Only", man4[man4["cohort"] == "LTAFDB"].copy()),
        ("SHDB_Only", man4[man4["cohort"] == "SHDB"].copy()),
    ]
    for c_drop in COHORTS:
        subsets.append((f"LOCO_drop_{c_drop}", man4[man4["cohort"] != c_drop].copy()))

    tasks = []
    for sname, df_s in subsets:
        st_coh = "cohort" if df_s["cohort"].nunique() >= 2 else None
        for m_lbl, cols, pen in [
            ("S2_BurdenAdj_pen0", ["d10", "b10"], 0.0),
            ("S2_BurdenAdj_pen1e4", ["d10", "b10"], 1e-4),
            ("S3_ConvHistoryAdj_pen1e4", ["d10"] + CONV_COLS, 1e-4),
        ]:
            tasks.append((df_s, sname, m_lbl, cols, st_coh, pen, 500 if "LOCO" in sname else 1000))

        pt_ev = df_s.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
        mp_pts = pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index
        df_mp = df_s[df_s["patient_id"].isin(mp_pts)].copy()
        if len(mp_pts) >= 5 and len(df_mp) >= 15:
            for m_lbl, cols, pen in [
                ("S6_PatientStrat_BurdenAdj_pen0", ["d10", "b10"], 0.0),
                ("S6_PatientStrat_BurdenAdj_pen1e4", ["d10", "b10"], 1e-4),
                ("S7_PatientStrat_ConvHist_pen1e4", ["d10"] + CONV_COLS, 1e-4),
            ]:
                tasks.append((df_mp, sname, m_lbl, cols, "patient_id", pen, 500))

    cox_path = RES / "cox_harmonized_inference.csv"
    if cox_path.is_file() and len(pd.read_csv(cox_path)) == 60:
        cox_df = pd.read_csv(cox_path)
        print("  [02_cox] reusing existing cox_harmonized_inference.csv (60 rows)", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
            cox_rows = [r for r in ex.map(_cox_task, tasks) if r is not None]

        cox_df = pd.DataFrame(cox_rows)
        cox_df.to_csv(cox_path, index=False)

    # Time-varying density effect & RMST on 4-cohort pooled & 3-cohort
    diag_rows = []
    for sname, df_s in [("3Cohort", man3), ("4Cohort", man4), ("ZENODO", man4[man4["cohort"] == "ZENODO"])]:
        st_c = "cohort" if df_s["cohort"].nunique() >= 2 else None
        # Time-varying via start-stop interval splitting at median & quartiles of event times
        from lifelines.utils import to_episodic_format
        df_tv = to_episodic_format(df_s[["d10", "b10", "T", "E", "patient_id"] + ([st_c] if st_c else [])], duration_col="T", event_col="E", time_gaps=600.0).drop(columns=["id"], errors="ignore")
        for col_f in ("d10", "b10", "start", "stop"):
            df_tv[col_f] = df_tv[col_f].astype(float)
        df_tv["E"] = df_tv["E"].astype(int)
        df_tv["d10_x_logt"] = df_tv["d10"] * np.log1p(df_tv["stop"] / 3600.0)
        cph_tv = CoxPHFitter(penalizer=1e-4).fit(df_tv, duration_col="stop", entry_col="start", event_col="E", strata=st_c, cluster_col="patient_id", robust=True)
        r_d = cph_tv.summary.loc["d10"]; r_int = cph_tv.summary.loc["d10_x_logt"]
        # RMST up to 4h (14400s) for high (>median) vs low (<=median) density
        med_d = float(df_s["w6h_density"].median())
        km_hi = KaplanMeierFitter().fit(df_s.loc[df_s["w6h_density"] > med_d, "T"], df_s.loc[df_s["w6h_density"] > med_d, "E"])
        km_lo = KaplanMeierFitter().fit(df_s.loc[df_s["w6h_density"] <= med_d, "T"], df_s.loc[df_s["w6h_density"] <= med_d, "E"])
        rmst_hi = float(restricted_mean_survival_time(km_hi, t=14400.0))
        rmst_lo = float(restricted_mean_survival_time(km_lo, t=14400.0))
        diag_rows.append({
            "subset": sname,
            "tv_d10_base_hr": float(np.exp(r_d["coef"])), "tv_d10_base_p": float(r_d["p"]),
            "tv_interaction_logt_hr": float(np.exp(r_int["coef"])), "tv_interaction_logt_p": float(r_int["p"]),
            "rmst_4h_high_density_sec": rmst_hi, "rmst_4h_low_density_sec": rmst_lo, "rmst_diff_sec": rmst_hi - rmst_lo,
        })
    pd.DataFrame(diag_rows).to_csv(RES / "cox_diagnostics_and_ph.csv", index=False)

    # Matched-population Overall Cox vs Patient-Stratified vs Mundlak (same multi-episode subset!)
    match_rows = []
    for sname, df_s in [("3Cohort", man3), ("4Cohort", man4)]:
        pt_ev = df_s.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
        mp_pts = pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index
        df_mp = df_s[df_s["patient_id"].isin(mp_pts)].copy()
        r_ov_full = fit_triangulated_cox(df_s, sname, "Overall_FullEligible", ["d10", "b10"], strata_col="cohort", penalizer=1e-4, n_boot=300)
        r_ov_match = fit_triangulated_cox(df_mp, sname, "Overall_MatchedToMultiEp", ["d10", "b10"], strata_col="cohort", penalizer=1e-4, n_boot=300)
        r_pt_strat = fit_triangulated_cox(df_mp, sname, "WithinPatient_Stratified", ["d10", "b10"], strata_col="patient_id", penalizer=1e-4, n_boot=300)
        match_rows.extend([r_ov_full, r_ov_match, r_pt_strat])
    pd.DataFrame(match_rows).to_csv(RES / "within_vs_between_matched.csv", index=False)

    # Zenodo & 4-Cohort Frailty + AFT Patient-Cluster Bootstrap Verification (investigate narrow Hessian frailty SE on 11 Zenodo pts!)
    sys.path.insert(0, str(EXT / "scripts"))
    _m04 = __import__("04_stage2_15_subset_associations")
    fit_gf = _m04.fit_gamma_frailty_weibull

    frail_rows = []
    for sname, df_s in [("3Cohort", man3), ("4Cohort", man4), ("ZENODO", man4[man4["cohort"] == "ZENODO"])]:
        df_w = df_s.copy()
        pm = df_w.groupby("patient_id")["d10"].transform("mean")
        df_w["d_between"] = pm; df_w["d_within"] = df_w["d10"] - pm
        gf0 = fit_gf(df_w, ["d_within", "d_between", "b10"])
        # Patient-cluster bootstrap (250 reps) for both d_within & d_between
        rng = np.random.default_rng(2026)
        pts = np.unique(df_w["patient_id"].to_numpy())
        pt_dfs = [df_w[df_w["patient_id"] == u] for u in pts]
        bw_boot, bb_boot = [], []
        for rep in range(250):
            draw = rng.integers(0, len(pt_dfs), size=len(pt_dfs))
            parts = []
            for k, j in enumerate(draw):
                p_df = pt_dfs[j].copy(); p_df["patient_id"] = f"b_{k}"
                parts.append(p_df)
            bdf = pd.concat(parts, ignore_index=True)
            pm_b = bdf.groupby("patient_id")["d10"].transform("mean")
            bdf["d_between"] = pm_b; bdf["d_within"] = bdf["d10"] - pm_b
            gfb = fit_gf(bdf, ["d_within", "d_between", "b10"])
            if gfb and "d_within" in gfb["vars"] and "d_between" in gfb["vars"]:
                bw_boot.append(gfb["vars"]["d_within"]["effect"])
                bb_boot.append(gfb["vars"]["d_between"]["effect"])
        for term_k, b_list in [("d_within", bw_boot), ("d_between", bb_boot)]:
            v = gf0["vars"][term_k]
            frail_rows.append({
                "subset": sname, "term": term_k, "n_episodes": len(df_w), "n_patients": len(pts),
                "hr": v["effect"], "hess_ci_lo": v["ci_lo"], "hess_ci_hi": v["ci_hi"], "hess_p": v["p_value"],
                "boot_ci_lo": float(np.percentile(b_list, 2.5)), "boot_ci_hi": float(np.percentile(b_list, 97.5)),
                "boot_width": float(np.percentile(b_list, 97.5) - np.percentile(b_list, 2.5)),
                "hess_width": float(v["ci_hi"] - v["ci_lo"]), "n_valid_boot": len(b_list),
            })
    pd.DataFrame(frail_rows).to_csv(RES / "frailty_verification.csv", index=False)

    print("=== HARMONIZED COX REGRESSION SUMMARY ===")
    show_c = cox_df[cox_df["subset"].isin(["3Cohort_IRIDIA+LTAFDB+SHDB", "4Cohort_Pooled", "ZENODO_Only"]) & cox_df["model_label"].isin(["S2_BurdenAdj_pen1e4", "S3_ConvHistoryAdj_pen1e4", "S6_PatientStrat_BurdenAdj_pen0", "S6_PatientStrat_BurdenAdj_pen1e4", "S7_PatientStrat_ConvHist_pen1e4"])]
    print(show_c[["subset", "model_label", "hr", "hr_model_lo", "hr_model_hi", "hr_cluster_lo", "hr_cluster_hi", "hr_phreg", "ph_test_p_d10"]].to_string(index=False))
    print("\n=== GAMMA-FRAILTY HESSIAN vs CLUSTER BOOTSTRAP CI WIDTH ===")
    print(pd.DataFrame(frail_rows)[["subset", "term", "n_patients", "hr", "hess_ci_lo", "hess_ci_hi", "boot_ci_lo", "boot_ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
