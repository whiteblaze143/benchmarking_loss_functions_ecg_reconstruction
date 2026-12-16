#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 4 (Stage II):
Complete 15-Cohort-Subset Association Hierarchy (S0-S17) across all nonempty subsets
of {IRIDIA, LTAFDB, SHDB, ZENODO} on strict gap=10s (and tol5% sensitivity).
Outputs:
  - cohort_subset_associations.csv
  - patient_stratified_associations.csv
  - mundlak_associations.csv
  - past_only_reference_associations.csv
  - cohort_interaction_results.csv
"""
import itertools
import os
import sys
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy import optimize, stats
from lifelines import CoxPHFitter, WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter
from lifelines.statistics import proportional_hazard_test
from statsmodels.stats.outliers_influence import variance_inflation_factor
import patsy

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_SUB = RES / "pooled_associations"
RES_SUB.mkdir(parents=True, exist_ok=True)
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]
CONV_COLS = ["b10", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"]


def all_15_subsets():
    out = []
    for k in range(1, len(COHORTS) + 1):
        for comb in itertools.combinations(COHORTS, k):
            out.append(tuple(comb))
    return out


def safe_cph(df_in: pd.DataFrame, cols: list[str], strata: str | None = None, weights_col: str | None = None, cluster_col: str | None = None, penalizer: float = 1e-4):
    use_cols = list(cols) + ["T", "E"]
    if strata and strata not in use_cols:
        use_cols.append(strata)
    if weights_col and weights_col not in use_cols:
        use_cols.append(weights_col)
    if cluster_col and cluster_col not in use_cols:
        use_cols.append(cluster_col)
    sub = df_in[use_cols].dropna().copy()
    # Drop zero-variance predictors inside subset cleanly
    kept = [c for c in cols if sub[c].std() > 1e-8]
    if "d10" in cols and "d10" not in kept and "d_within" not in kept:
        return None, kept
    drop_c = [c for c in cols if c not in kept]
    if drop_c:
        sub = sub.drop(columns=drop_c)
    cph = CoxPHFitter(penalizer=penalizer)
    kw = {"duration_col": "T", "event_col": "E", "robust": bool(cluster_col or weights_col)}
    if strata:
        kw["strata"] = strata
    if weights_col:
        kw["weights_col"] = weights_col
    if cluster_col:
        kw["cluster_col"] = cluster_col
    cph.fit(sub, **kw)
    return cph, kept


def extract_term(cph: CoxPHFitter, var: str, is_aft: bool = False):
    if cph is None:
        return {}
    try:
        smry = cph.summary
        if is_aft:
            idx = [i for i in smry.index if i[1] == var]
            if not idx:
                return {}
            row = smry.loc[idx[0]]
        else:
            if var not in smry.index:
                return {}
            row = smry.loc[var]
        coef = float(row["coef"])
        se = float(row["se(coef)"])
        p = float(row["p"])
        est = float(np.exp(coef))
        lo = float(np.exp(coef - 1.96 * se))
        hi = float(np.exp(coef + 1.96 * se))
        return {"coef": coef, "se": se, "effect": est, "ci_lo": lo, "ci_hi": hi, "p_value": p}
    except Exception:
        return {}


def fit_gamma_frailty_weibull(df_in: pd.DataFrame, x_cols: list[str]):
    """Exact marginal likelihood Gamma-frailty Weibull regression (integrated over patient random frailty Z ~ Gamma(1/theta, 1/theta))."""
    sub = df_in[x_cols + ["T", "E", "patient_id"]].dropna().copy()
    kept = [c for c in x_cols if sub[c].std() > 1e-8]
    if not kept:
        return None
    X = sub[kept].to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    # Keep unscaled d_within/d_between/d10? Better keep original scale so coef matches HR per 0.10!
    X = sub[kept].to_numpy(dtype=float)
    T = np.maximum(sub["T"].to_numpy(dtype=float) / 3600.0, 1e-4)  # hours for numeric stability
    E = sub["E"].to_numpy(dtype=float)
    pts = sub["patient_id"].to_numpy()
    _, pt_inv = np.unique(pts, return_inverse=True)
    n_pt = int(pt_inv.max()) + 1
    p = X.shape[1]

    def nll(params):
        beta = params[:p]
        log_k = np.clip(params[p], -2.0, 2.0)
        log_lam = np.clip(params[p + 1], -6.0, 4.0)
        log_theta = np.clip(params[p + 2], -6.0, 3.0)
        k = np.exp(log_k)
        lam = np.exp(log_lam)
        theta = np.exp(log_theta)
        eta = np.clip(X @ beta, -10.0, 10.0)
        H_i = lam * (T ** k) * np.exp(eta)
        log_h_i = np.where(E > 0.5, log_lam + log_k + (k - 1.0) * np.log(T) + eta, 0.0)
        # Aggregate per patient
        H_g = np.bincount(pt_inv, weights=H_i, minlength=n_pt)
        D_g = np.bincount(pt_inv, weights=E, minlength=n_pt)
        ll_pat = -(1.0 / theta + D_g) * np.log1p(theta * H_g)
        from scipy.special import gammaln
        ll_pat += gammaln(1.0 / theta + D_g) - gammaln(1.0 / theta) + D_g * log_theta
        ll_ep = np.sum(log_h_i)
        pen = 1e-4 * float(np.sum(beta ** 2))
        return -(float(np.sum(ll_pat)) + float(ll_ep)) + pen

    init = np.zeros(p + 3, dtype=float)
    init[p] = 0.0
    init[p + 1] = np.log(max(1e-3, float(E.sum() / np.sum(T))))
    init[p + 2] = -0.5
    opt = optimize.minimize(nll, init, method="BFGS", options={"maxiter": 250})
    beta = opt.x[:p]
    theta = float(np.exp(np.clip(opt.x[p + 2], -6.0, 3.0)))
    try:
        se_all = np.sqrt(np.maximum(np.diag(opt.hess_inv), 1e-12))
    except Exception:
        se_all = np.full(len(opt.x), np.nan)
    out = {"converged": bool(opt.success), "theta": theta, "loglik": float(-opt.fun), "vars": {}}
    for j, col in enumerate(kept):
        b = float(beta[j]); s = float(se_all[j])
        z = b / s if s > 0 else np.nan
        pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z)))) if np.isfinite(z) else np.nan
        out["vars"][col] = {"coef": b, "se": s, "effect": float(np.exp(b)), "ci_lo": float(np.exp(b - 1.96 * s)), "ci_hi": float(np.exp(b + 1.96 * s)), "p_value": pval}
    return out


def analyze_one_subset(args):
    subset, regime, df_raw = args
    sub_name = "+".join(subset)
    sub = df_raw[df_raw["cohort"].isin(subset)].copy()
    sub = sub[sub["w6h_density"].notna()].copy()
    sub["T"] = np.maximum(sub["remaining_sec"].to_numpy(dtype=float), 1e-3)
    sub["E"] = sub["terminated"].to_numpy(dtype=int)
    sub["d10"] = sub["w6h_density"].to_numpy(dtype=float) / 0.10
    sub["b10"] = sub["w6h_burden"].to_numpy(dtype=float) / 0.10

    n_ep = int(len(sub))
    n_pt = int(sub["patient_id"].nunique())
    n_ev = int(sub["E"].sum())
    multi_cohort = len(subset) >= 2
    strata_coh = "cohort" if multi_cohort else None

    # Identifiability gating
    if n_pt < 10 or n_ev < 15:
        return {
            "assoc": [{"subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": "ALL", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": False, "status_note": f"SKIPPED_SMALL_SAMPLE(pts={n_pt},ev={n_ev})"}],
            "strat": [], "mundlak": [], "past_only": [], "inter": [],
        }

    assoc_rows, strat_rows, mund_rows, past_rows, inter_rows = [], [], [], [], []
    pt_counts = sub.groupby("patient_id").size()
    sub["w_pt"] = 1.0 / sub["patient_id"].map(pt_counts).to_numpy(dtype=float)

    def push_assoc(mid, cph_res, var="d10", is_aft=False, note="OK"):
        cph, kept = cph_res
        t = extract_term(cph, var, is_aft=is_aft)
        assoc_rows.append({
            "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": mid,
            "variable": var, "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev,
            "identifiable": bool(t), "effect_type": "TR" if is_aft else "HR",
            "effect_per_0p10": t.get("effect", np.nan), "ci_lo": t.get("ci_lo", np.nan), "ci_hi": t.get("ci_hi", np.nan),
            "coef": t.get("coef", np.nan), "se": t.get("se", np.nan), "p_value": t.get("p_value", np.nan),
            "concordance": float(cph.concordance_index_) if (cph is not None and hasattr(cph, "concordance_index_")) else np.nan,
            "status_note": note if t else "FIT_FAILED",
        })

    # S0-S5 Cox models
    cph0, _ = safe_cph(sub, ["d10"], cluster_col="patient_id")
    push_assoc("S0_Unadjusted_Cox", (cph0, ["d10"]))

    if multi_cohort:
        cph1, _ = safe_cph(sub, ["d10"], strata="cohort", cluster_col="patient_id")
        push_assoc("S1_CohortStratified_Unadj", (cph1, ["d10"]))
    else:
        assoc_rows.append({"subset": sub_name, "n_cohorts": 1, "regime": regime, "model_id": "S1_CohortStratified_Unadj", "variable": "d10", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": False, "status_note": "SINGLE_COHORT_NA"})

    cph2, _ = safe_cph(sub, ["d10", "b10"], strata=strata_coh, cluster_col="patient_id")
    push_assoc("S2_BurdenAdj_Cox", (cph2, ["d10", "b10"]))

    cph3, kept3 = safe_cph(sub, ["d10"] + CONV_COLS, strata=strata_coh, cluster_col="patient_id")
    push_assoc("S3_ConvHistoryAdj_Cox", (cph3, kept3))

    # Schoenfeld PH test & VIF on S3
    ph_p, max_vif, d_vif, nl_p = np.nan, np.nan, np.nan, np.nan
    if cph3 is not None and "d10" in kept3:
        try:
            ph_res = proportional_hazard_test(cph3, sub[kept3 + ["T", "E"] + ([strata_coh] if strata_coh else [])].dropna(), time_transform="rank")
            if "d10" in ph_res.summary.index:
                ph_p = float(ph_res.summary.loc["d10", "p"])
        except Exception:
            pass
        try:
            Xv = sub[kept3].dropna().to_numpy(dtype=float)
            Xv_c = np.column_stack([np.ones(len(Xv)), Xv])
            vifs = [variance_inflation_factor(Xv_c, j + 1) for j in range(len(kept3))]
            d_vif = float(vifs[kept3.index("d10")])
            max_vif = float(np.max(vifs))
        except Exception:
            pass
        try:
            # Restricted cubic spline nonlinearity LRT on d10 adjusted for kept3
            b_cols = [c for c in kept3 if c != "d10"]
            sp = np.asarray(patsy.dmatrix("cr(d10, df=3) - 1", {"d10": sub["d10"].values}), dtype=float)
            sp_df = sub[b_cols + ["T", "E"] + ([strata_coh] if strata_coh else [])].copy()
            for j in range(sp.shape[1]):
                sp_df[f"sp_{j}"] = sp[:, j]
            cph_lin = CoxPHFitter(penalizer=1e-4).fit(sub[["d10"] + b_cols + ["T", "E"] + ([strata_coh] if strata_coh else [])].dropna(), "T", "E", strata=strata_coh)
            cph_sp = CoxPHFitter(penalizer=1e-4).fit(sp_df.dropna(), "T", "E", strata=strata_coh)
            lr_stat = max(0.0, 2.0 * (cph_sp.log_likelihood_ - cph_lin.log_likelihood_))
            nl_p = float(1.0 - stats.chi2.cdf(lr_stat, df=max(1, sp.shape[1] - 1)))
        except Exception:
            pass
    assoc_rows.append({
        "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": "S3_Diagnostics",
        "variable": "d10", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev,
        "identifiable": True, "effect_type": "DIAG", "p_value": nl_p,
        "ph_test_p_d10": ph_p, "vif_d10": d_vif, "max_vif": max_vif, "spline_nonlinearity_p": nl_p, "status_note": "OK",
    })

    cph4, _ = safe_cph(sub, ["d10", "b10"], strata=strata_coh, weights_col="w_pt", cluster_col="patient_id")
    push_assoc("S4_PatientWeighted_BurdenAdj", (cph4, ["d10", "b10"]))
    cph5, k5 = safe_cph(sub, ["d10"] + CONV_COLS, strata=strata_coh, weights_col="w_pt", cluster_col="patient_id")
    push_assoc("S5_PatientWeighted_ConvHistAdj", (cph5, k5))

    # S6-S7 Patient-Stratified Within-Patient Cox
    pt_ev = sub.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
    multi_pts = pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index
    sub_mp = sub[sub["patient_id"].isin(multi_pts)].copy()
    if len(multi_pts) >= 5 and len(sub_mp) >= 15:
        for mid, cols in [("S6_PatientStratified_BurdenAdj", ["d10", "b10"]), ("S7_PatientStratified_ConvHistAdj", ["d10"] + CONV_COLS)]:
            cph_s, _ = safe_cph(sub_mp, cols, strata="patient_id")
            t = extract_term(cph_s, "d10")
            strat_rows.append({
                "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": mid,
                "n_episodes": len(sub_mp), "n_patients": len(multi_pts), "n_events": int(sub_mp["E"].sum()),
                "identifiable": bool(t), "hr_within": t.get("effect", np.nan), "ci_lo": t.get("ci_lo", np.nan), "ci_hi": t.get("ci_hi", np.nan), "p_value": t.get("p_value", np.nan),
            })
    else:
        strat_rows.append({"subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": "S6_PatientStratified", "n_episodes": len(sub_mp), "n_patients": len(multi_pts), "n_events": int(sub_mp["E"].sum()) if len(sub_mp) else 0, "identifiable": False})

    # S8-S9 Mundlak Contextual Cox (+ Patient-Clustered Robust SE & Wald test of within != between)
    pt_mean_d = sub.groupby("patient_id")["d10"].transform("mean")
    sub["d_between"] = pt_mean_d
    sub["d_within"] = sub["d10"] - pt_mean_d
    if (sub["d_within"].std() > 1e-8) and (sub["d_between"].std() > 1e-8):
        for mid, extra in [("S8_Mundlak_BurdenAdj", ["b10"]), ("S9_Mundlak_ConvHistAdj", CONV_COLS)]:
            cph_m, km = safe_cph(sub, ["d_within", "d_between"] + extra, strata=strata_coh, cluster_col="patient_id")
            tw = extract_term(cph_m, "d_within")
            tb = extract_term(cph_m, "d_between")
            p_diff = np.nan
            diff_coef = np.nan
            if cph_m is not None and tw and tb:
                try:
                    V = cph_m.variance_matrix_
                    diff_coef = tw["coef"] - tb["coef"]
                    var_diff = float(V.loc["d_within", "d_within"] + V.loc["d_between", "d_between"] - 2.0 * V.loc["d_within", "d_between"])
                    if var_diff > 1e-12:
                        z_d = diff_coef / np.sqrt(var_diff)
                        p_diff = float(2.0 * (1.0 - stats.norm.cdf(abs(z_d))))
                except Exception:
                    pass
            mund_rows.append({
                "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": mid,
                "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": bool(tw and tb),
                "hr_within": tw.get("effect", np.nan), "hr_within_lo": tw.get("ci_lo", np.nan), "hr_within_hi": tw.get("ci_hi", np.nan), "p_within": tw.get("p_value", np.nan),
                "hr_between": tb.get("effect", np.nan), "hr_between_lo": tb.get("ci_lo", np.nan), "hr_between_hi": tb.get("ci_hi", np.nan), "p_between": tb.get("p_value", np.nan),
                "log_hr_within_minus_between": diff_coef, "p_within_vs_between": p_diff,
            })

    # S10-S11 Past-Only Causal Reference Mundlak
    sub_po = sub[sub["f5_running_mean_w6h_density"].notna()].copy()
    if len(sub_po) >= 20 and sub_po["patient_id"].nunique() >= 8 and sub_po["E"].sum() >= 10:
        sub_po["d_between_past"] = sub_po["f5_running_mean_w6h_density"].to_numpy(dtype=float) / 0.10
        sub_po["d_within_past"] = (sub_po["w6h_density"].to_numpy(dtype=float) - sub_po["f5_running_mean_w6h_density"].to_numpy(dtype=float)) / 0.10
        for mid, extra in [("S10_PastOnlyRef_Mundlak_Burden", ["b10"]), ("S11_PastOnlyRef_Mundlak_ConvHist", CONV_COLS)]:
            cph_po, _ = safe_cph(sub_po, ["d_within_past", "d_between_past"] + extra, strata=strata_coh, cluster_col="patient_id")
            tw = extract_term(cph_po, "d_within_past")
            tb = extract_term(cph_po, "d_between_past")
            past_rows.append({
                "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": mid,
                "n_episodes": len(sub_po), "n_patients": int(sub_po["patient_id"].nunique()), "n_events": int(sub_po["E"].sum()),
                "identifiable": bool(tw and tb),
                "hr_within_past": tw.get("effect", np.nan), "p_within_past": tw.get("p_value", np.nan),
                "hr_between_past": tb.get("effect", np.nan), "p_between_past": tb.get("p_value", np.nan),
            })

    # S12-S13 PWP Gap-Time & Total-Time Cox
    sub["pwp_stratum"] = np.minimum(sub.groupby("patient_id").cumcount() + 1, 4)
    cph12, _ = safe_cph(sub, ["d10"] + CONV_COLS, strata="pwp_stratum", cluster_col="patient_id")
    push_assoc("S12_PWP_GapTime_ConvHist", (cph12, ["d10"] + CONV_COLS))

    sub_tt = sub.copy()
    sub_tt["T_enter"] = np.maximum(sub_tt["landmark_sec"].to_numpy(dtype=float), 1.0)
    sub_tt["T_exit"] = sub_tt["T_enter"] + sub_tt["T"]
    try:
        cols_tt = ["d10"] + [c for c in CONV_COLS if sub_tt[c].std() > 1e-8]
        cph_tt = CoxPHFitter(penalizer=1e-4).fit(
            sub_tt[cols_tt + ["T_enter", "T_exit", "E", "pwp_stratum", "patient_id"]].dropna(),
            duration_col="T_exit", entry_col="T_enter", event_col="E", strata="pwp_stratum", cluster_col="patient_id", robust=True,
        )
        push_assoc("S13_PWP_TotalTime_ConvHist", (cph_tt, cols_tt))
    except Exception:
        assoc_rows.append({"subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": "S13_PWP_TotalTime_ConvHist", "variable": "d10", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": False, "status_note": "FIT_FAILED"})

    # S14-S16 Parametric AFT (Weibull, LogNormal, LogLogistic) -> Time Ratio TR = exp(beta)
    for mid, cls in [("S14_Weibull_AFT", WeibullAFTFitter), ("S15_LogNormal_AFT", LogNormalAFTFitter), ("S16_LogLogistic_AFT", LogLogisticAFTFitter)]:
        try:
            cols_aft = ["d10"] + [c for c in CONV_COLS if sub[c].std() > 1e-8]
            if multi_cohort:
                dummies = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
                df_a = pd.concat([sub[cols_aft + ["T", "E"]], dummies], axis=1).dropna()
            else:
                df_a = sub[cols_aft + ["T", "E"]].dropna()
            aft = cls(penalizer=1e-3).fit(df_a, "T", "E")
            push_assoc(mid, (aft, cols_aft), is_aft=True)
        except Exception:
            assoc_rows.append({"subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": mid, "variable": "d10", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": False, "effect_type": "TR", "status_note": "FIT_FAILED"})

    # S17 Shared Gamma-Frailty Weibull (with d_within, d_between, b10)
    if sub["d_within"].std() > 1e-8 and sub["d_between"].std() > 1e-8:
        gf = fit_gamma_frailty_weibull(sub, ["d_within", "d_between", "b10"])
        if gf and "d_within" in gf["vars"] and "d_between" in gf["vars"]:
            vw, vb = gf["vars"]["d_within"], gf["vars"]["d_between"]
            assoc_rows.append({
                "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": "S17_GammaFrailty_Within",
                "variable": "d_within", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": True,
                "effect_type": "HR", "effect_per_0p10": vw["effect"], "ci_lo": vw["ci_lo"], "ci_hi": vw["ci_hi"], "coef": vw["coef"], "se": vw["se"], "p_value": vw["p_value"],
                "frailty_theta": gf["theta"], "status_note": "OK",
            })
            assoc_rows.append({
                "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "model_id": "S17_GammaFrailty_Between",
                "variable": "d_between", "n_episodes": n_ep, "n_patients": n_pt, "n_events": n_ev, "identifiable": True,
                "effect_type": "HR", "effect_per_0p10": vb["effect"], "ci_lo": vb["ci_lo"], "ci_hi": vb["ci_hi"], "coef": vb["coef"], "se": vb["se"], "p_value": vb["p_value"],
                "frailty_theta": gf["theta"], "status_note": "OK",
            })

    # Cohort x Density interaction LRT & Wald tests (when >= 2 cohorts)
    if multi_cohort:
        ref_coh = sorted(subset)[0]
        others = [c for c in sorted(subset) if c != ref_coh]
        for adj_lbl, base_cols in [("BurdenAdj", ["d10", "b10"]), ("ConvHistAdj", ["d10"] + CONV_COLS)]:
            k_cols = [c for c in base_cols if sub[c].std() > 1e-8]
            df_i = sub[k_cols + ["T", "E", "cohort", "patient_id"]].dropna().copy()
            inter_cols = []
            for c_other in others:
                cname = f"d10_x_{c_other}"
                df_i[cname] = df_i["d10"].to_numpy(dtype=float) * (df_i["cohort"] == c_other).to_numpy(dtype=float)
                if df_i[cname].std() > 1e-8:
                    inter_cols.append(cname)
            try:
                cph_null = CoxPHFitter(penalizer=1e-4).fit(df_i[k_cols + ["T", "E", "cohort"]], "T", "E", strata="cohort")
                cph_alt = CoxPHFitter(penalizer=1e-4).fit(df_i[k_cols + inter_cols + ["T", "E", "cohort"]], "T", "E", strata="cohort")
                lr = max(0.0, 2.0 * (cph_alt.log_likelihood_ - cph_null.log_likelihood_))
                p_lrt = float(1.0 - stats.chi2.cdf(lr, df=max(1, len(inter_cols))))
                cph_rob = CoxPHFitter(penalizer=1e-4).fit(df_i[k_cols + inter_cols + ["T", "E", "cohort", "patient_id"]], "T", "E", strata="cohort", cluster_col="patient_id", robust=True)
                beta_i = cph_rob.params_[inter_cols].to_numpy(dtype=float)
                V_i = cph_rob.variance_matrix_.loc[inter_cols, inter_cols].to_numpy(dtype=float)
                wald_stat = float(beta_i @ np.linalg.pinv(V_i) @ beta_i)
                p_wald = float(1.0 - stats.chi2.cdf(max(0.0, wald_stat), df=len(inter_cols)))
                inter_rows.append({
                    "subset": sub_name, "n_cohorts": len(subset), "regime": regime, "adjustment": adj_lbl,
                    "ref_cohort": ref_coh, "df": len(inter_cols), "lrt_stat": lr, "p_lrt": p_lrt,
                    "robust_wald_stat": wald_stat, "p_robust_wald": p_wald,
                    "n_episodes": len(df_i), "n_patients": int(df_i["patient_id"].nunique()),
                })
            except Exception:
                pass

    return {"assoc": assoc_rows, "strat": strat_rows, "mundlak": mund_rows, "past_only": past_rows, "inter": inter_rows}


def main():
    df_strict = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet")
    df_tol5 = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_tol5pct_gap10s.parquet")

    jobs = []
    for sub in all_15_subsets():
        jobs.append((sub, "strict_gap10s", df_strict))
        if "ZENODO" in sub:
            jobs.append((sub, "tol5pct_gap10s", df_tol5))

    print(f"Running Stage II associations across {len(jobs)} subset-regime tasks on 8 workers...")
    all_a, all_s, all_m, all_p, all_i = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(analyze_one_subset, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            all_a.extend(r["assoc"]); all_s.extend(r["strat"]); all_m.extend(r["mundlak"]); all_p.extend(r["past_only"]); all_i.extend(r["inter"])

    dfs = {
        "cohort_subset_associations.csv": pd.DataFrame(all_a).sort_values(["n_cohorts", "subset", "regime", "model_id"]),
        "patient_stratified_associations.csv": pd.DataFrame(all_s).sort_values(["n_cohorts", "subset", "regime", "model_id"]),
        "mundlak_associations.csv": pd.DataFrame(all_m).sort_values(["n_cohorts", "subset", "regime", "model_id"]),
        "past_only_reference_associations.csv": pd.DataFrame(all_p).sort_values(["n_cohorts", "subset", "regime", "model_id"]),
        "cohort_interaction_results.csv": pd.DataFrame(all_i).sort_values(["n_cohorts", "subset", "regime", "adjustment"]),
    }
    for fn, d in dfs.items():
        d.to_csv(RES / fn, index=False)
        d.to_csv(RES_SUB / fn, index=False)

    a_df = dfs["cohort_subset_associations.csv"]
    print("\n=== STAGE II SUMMARY: STRICT 4-COHORT POOLED & ZENODO ALONE ===")
    sub_view = a_df[(a_df["regime"] == "strict_gap10s") & (a_df["subset"].isin(["IRIDIA+LTAFDB+SHDB", "IRIDIA+LTAFDB+SHDB+ZENODO", "ZENODO"])) & (a_df["model_id"].isin(["S2_BurdenAdj_Cox", "S3_ConvHistoryAdj_Cox", "S17_GammaFrailty_Within", "S17_GammaFrailty_Between"]))]
    print(sub_view[["subset", "model_id", "variable", "effect_per_0p10", "ci_lo", "ci_hi", "p_value"]].to_string(index=False))
    print("\n=== MUNDLAK WITHIN vs BETWEEN (STRICT) ===")
    m_df = dfs["mundlak_associations.csv"]
    print(m_df[(m_df["regime"] == "strict_gap10s") & (m_df["model_id"] == "S8_Mundlak_BurdenAdj") & (m_df["n_cohorts"] >= 3)][["subset", "hr_within", "p_within", "hr_between", "p_between", "p_within_vs_between"]].to_string(index=False))


if __name__ == "__main__":
    main()
