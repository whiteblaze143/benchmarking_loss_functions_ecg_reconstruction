#!/home/mithunmanivannan/.venv/bin/python3
"""
Spitaler-Aligned Extension — Step 3:
1) Nested Physiological Adjustment Hierarchy A-I (+ 3-df spline check) on matched populations
   (cohort-stratified & patient-stratified, with patient-clustered SEs), for 4-Cohort & 3-Cohort.
2) Exposure x Recovery Interaction (log1p(PrevDur) x log1p(Recency)) across complete-boundary,
   short-interruption exclusion (>=30s, >=60s), and pure-nonAF recovery sensitivities + 4x4 grid surface.
3) Extended 4-Variable Within-Between Mundlak Decomposition (Density, Burden, PrevDur, Recovery)
   vs Patient-Stratified Cox, Shared-Frailty, Past-Only Reference, and Matched Overall Cox
   (with/without LTAFDB & with/without Zenodo).
4) SHDB Clinical Metadata Sensitivity (Age, Sex, LAD, LVEF within identical SHDB complete populations).
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from patsy import dmatrix

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
RES = SPIT / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
SPIT_LOCAL = ZDIR / "spitaler_aligned_local"

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import add_eb_prior_column
_m04_ext = __import__("04_stage2_15_subset_associations")
fit_gamma_frailty_weibull = _m04_ext.fit_gamma_frailty_weibull


def fit_cox_cluster(df_in: pd.DataFrame, x_cols: list[str], strata_col: str | None, cluster_col: str = "patient_id", pen: float = 1e-4):
    """Fit CoxPHFitter with patient-clustered SEs cleanly handling strata == cluster_col."""
    use = list(x_cols) + ["T", "E", cluster_col] + ([strata_col] if strata_col and strata_col != cluster_col else [])
    sub = df_in[use].dropna().copy()
    kept = [c for c in x_cols if sub[c].std() > 1e-8]
    if not kept or len(sub) < 15 or sub["E"].sum() < 5:
        return None
    if len(kept) < len(x_cols):
        drop_c = [c for c in x_cols if c not in kept]
        sub = sub.drop(columns=drop_c)
    kw = {"duration_col": "T", "event_col": "E"}
    if strata_col:
        kw["strata"] = strata_col
    sub_rob = sub.assign(_cluster_id=sub[cluster_col]) if strata_col == cluster_col else sub
    cl_arg = "_cluster_id" if strata_col == cluster_col else cluster_col
    cph = CoxPHFitter(penalizer=pen).fit(sub_rob, **kw, cluster_col=cl_arg, robust=True)
    return cph, sub, kept


def extract_term(cph: CoxPHFitter, col: str) -> tuple[float, float, float, float, float, float]:
    if col not in cph.params_.index:
        return (np.nan,) * 6
    b = float(cph.params_[col])
    se = float(cph.summary.loc[col, "se(coef)"])
    p = float(cph.summary.loc[col, "p"])
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se)), b, se, p


def prepare_enriched(enriched: pd.DataFrame) -> pd.DataFrame:
    df = enriched.copy()
    df["T"] = np.maximum(df["remaining_sec"].to_numpy(float), 1e-3)
    df["E"] = df["terminated"].to_numpy(int)
    df["d10"] = df["w6h_density"].to_numpy(float) / 0.10
    df["b10"] = df["w6h_burden"].to_numpy(float) / 0.10
    df["L_prev_any"] = np.log1p(df["prior_dur_any_sec"].to_numpy(float) / 60.0)
    df["L_prev_comp"] = np.log1p(df["prior_dur_complete_sec"].to_numpy(float) / 60.0)
    df["R_rec_full"] = np.log1p(df["recency_confirmed_full_sec"].to_numpy(float) / 60.0)
    df_eb, _, _ = add_eb_prior_column(df)
    df["eb_prior_logit"] = np.log(df_eb["eb_prior_prob_60m"] / (1.0 - df_eb["eb_prior_prob_60m"]))
    return df


def run_hierarchy(df_all: pd.DataFrame):
    rows = []
    for coh_lbl, sub_raw in [("4Cohort", df_all), ("3Cohort_NoZenodo", df_all[df_all["cohort"] != "ZENODO"])]:
        # Matched complete population for A-I: defined density + complete prior boundary + confirmed recovery
        m_matched = (
            sub_raw["d10"].notna()
            & sub_raw["b10"].notna()
            & sub_raw["L_prev_comp"].notna()
            & sub_raw["R_rec_full"].notna()
            & sub_raw["w6h_log_runs"].notna()
            & sub_raw["w6h_longest_share_fill"].notna()
        )
        df_m = sub_raw.loc[m_matched].copy()
        df_m["L_star"] = df_m["L_prev_comp"] - df_m["L_prev_comp"].mean()
        df_m["R_star"] = df_m["R_rec_full"] - df_m["R_rec_full"].mean()
        df_m["LxR"] = df_m["L_star"] * df_m["R_star"]

        # 3-df splines for L and R sensitivity
        sp_L = np.asarray(dmatrix("cr(x, df=3) - 1", {"x": df_m["L_prev_comp"].to_numpy(float)}, return_type="dataframe"), dtype=float)
        sp_R = np.asarray(dmatrix("cr(x, df=3) - 1", {"x": df_m["R_rec_full"].to_numpy(float)}, return_type="dataframe"), dtype=float)
        sp_cols = []
        for k in range(sp_L.shape[1]):
            c1, c2 = f"spL_{k}", f"spR_{k}"
            df_m[c1] = sp_L[:, k]; df_m[c2] = sp_R[:, k]
            sp_cols.extend([c1, c2])

        # Multi-episode informative strata subset for patient-stratified models
        pt_ev = df_m.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
        mp_pts = pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index
        df_mp = df_m[df_m["patient_id"].isin(mp_pts)].copy()

        specs = [
            ("A_Density_Alone", ["d10"]),
            ("B_Density_Burden", ["d10", "b10"]),
            ("C_B_plus_PrevDur", ["d10", "b10", "L_star"]),
            ("D_B_plus_Recovery", ["d10", "b10", "R_star"]),
            ("E_B_plus_PrevDur_Recovery", ["d10", "b10", "L_star", "R_star"]),
            ("E_Spline3df_PrevDur_Recovery", ["d10", "b10"] + sp_cols),
            ("F_E_plus_Interaction", ["d10", "b10", "L_star", "R_star", "LxR"]),
            ("G_F_plus_EpCount", ["d10", "b10", "L_star", "R_star", "LxR", "w6h_log_runs"]),
            ("H_G_plus_LongShare", ["d10", "b10", "L_star", "R_star", "LxR", "w6h_log_runs", "w6h_longest_share_fill"]),
            ("I_H_plus_PriorTerm", ["d10", "b10", "L_star", "R_star", "LxR", "w6h_log_runs", "w6h_longest_share_fill", "eb_prior_logit"]),
        ]

        for strat_lbl, d_use, st_c in [
            ("CohortStrat_MatchedAll", df_m, "cohort"),
            ("CohortStrat_MatchedMultiEp", df_mp, "cohort"),
            ("PatientStrat_MatchedMultiEp", df_mp, "patient_id"),
        ]:
            for mlbl, xcols in specs:
                res = fit_cox_cluster(d_use, xcols, strata_col=st_c, cluster_col="patient_id", pen=1e-4)
                if res is None:
                    continue
                cph, sub, _ = res
                hr_d, lo_d, hi_d, b_d, se_d, p_d = extract_term(cph, "d10")
                hr_l, lo_l, hi_l, _, _, p_l = extract_term(cph, "L_star")
                hr_r, lo_r, hi_r, _, _, p_r = extract_term(cph, "R_star")
                hr_x, lo_x, hi_x, _, _, p_x = extract_term(cph, "LxR")
                rows.append({
                    "cohort_set": coh_lbl, "stratification": strat_lbl, "model": mlbl,
                    "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events": int(sub["E"].sum()),
                    "concordance": float(cph.concordance_index_), "log_lik_partial": float(cph.log_likelihood_),
                    "hr_d10": hr_d, "ci_lo_d10": lo_d, "ci_hi_d10": hi_d, "p_d10": p_d,
                    "hr_L_prev": hr_l, "ci_lo_L": lo_l, "ci_hi_L": hi_l, "p_L": p_l,
                    "hr_R_rec": hr_r, "ci_lo_R": lo_r, "ci_hi_R": hi_r, "p_R": p_r,
                    "hr_LxR": hr_x, "ci_lo_LxR": lo_x, "ci_hi_LxR": hi_x, "p_LxR": p_x,
                })
    pd.DataFrame(rows).to_csv(RES / "physiological_hierarchy_cox.csv", index=False)


def run_exposure_recovery_interaction(df_all: pd.DataFrame):
    int_rows = []
    sens_specs = [
        ("4Cohort_CompletePrior", df_all[(df_all["prior_dur_complete_flag"]) & (df_all["has_confirmed_prior_term"])].copy()),
        ("3Cohort_NoZenodo_CompletePrior", df_all[(df_all["cohort"] != "ZENODO") & (df_all["prior_dur_complete_flag"]) & (df_all["has_confirmed_prior_term"])].copy()),
        ("4Cohort_AllPriorAnyBoundary", df_all[(df_all["has_prior_af"] == 1) & (df_all["has_confirmed_prior_term"])].copy()),
        ("4Cohort_CompletePrior_RecGe30s", df_all[(df_all["prior_dur_complete_flag"]) & (df_all["recency_confirmed_full_sec"] >= 30.0)].copy()),
        ("4Cohort_CompletePrior_RecGe60s", df_all[(df_all["prior_dur_complete_flag"]) & (df_all["recency_confirmed_full_sec"] >= 60.0)].copy()),
        ("4Cohort_CompletePrior_PureNonAF", df_all[(df_all["prior_dur_complete_flag"]) & (df_all["intervening_pure_nonaf_flag"])].copy()),
    ]
    for slbl, df_s in sens_specs:
        df_s = df_s[df_s["L_prev_any"].notna() & df_s["R_rec_full"].notna() & df_s["b10"].notna()].copy()
        df_s["L_star"] = df_s["L_prev_any"] - df_s["L_prev_any"].mean()
        df_s["R_star"] = df_s["R_rec_full"] - df_s["R_rec_full"].mean()
        df_s["LxR"] = df_s["L_star"] * df_s["R_star"]
        for st_lbl, st_c in [("CohortStrat", "cohort"), ("PatientStrat", "patient_id")]:
            for adj_lbl, xcols in [("Adj_Burden", ["L_star", "R_star", "LxR", "b10"]), ("Adj_Burden_Density", ["L_star", "R_star", "LxR", "b10", "d10"])]:
                if "Density" in adj_lbl:
                    d_fit = df_s[df_s["d10"].notna()].copy()
                else:
                    d_fit = df_s
                if st_c == "patient_id":
                    pt_ev = d_fit.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
                    d_fit = d_fit[d_fit["patient_id"].isin(pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index)].copy()
                res = fit_cox_cluster(d_fit, xcols, strata_col=st_c, cluster_col="patient_id", pen=1e-4)
                if res is None:
                    continue
                cph, sub, _ = res
                hr_l, lo_l, hi_l, _, _, p_l = extract_term(cph, "L_star")
                hr_r, lo_r, hi_r, _, _, p_r = extract_term(cph, "R_star")
                hr_x, lo_x, hi_x, _, _, p_x = extract_term(cph, "LxR")
                int_rows.append({
                    "sensitivity": slbl, "stratification": st_lbl, "adjustment": adj_lbl,
                    "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events": int(sub["E"].sum()),
                    "hr_L_star": hr_l, "ci_lo_L": lo_l, "ci_hi_L": hi_l, "p_L": p_l,
                    "hr_R_star": hr_r, "ci_lo_R": lo_r, "ci_hi_R": hi_r, "p_R": p_r,
                    "hr_LxR": hr_x, "ci_lo_LxR": lo_x, "ci_hi_LxR": hi_x, "p_LxR": p_x,
                })
    pd.DataFrame(int_rows).to_csv(RES / "exposure_recovery_interaction.csv", index=False)

    # 4x4 Adjusted 60-minute termination probability surface on primary 4-cohort complete prior
    df_surf = df_all[(df_all["prior_dur_complete_flag"]) & (df_all["has_confirmed_prior_term"]) & (df_all["b10"].notna())].copy()
    L_m = df_surf["prior_dur_complete_sec"].to_numpy(float) / 60.0
    R_m = df_surf["recency_confirmed_full_sec"].to_numpy(float) / 60.0
    mu_L, mu_R = df_surf["L_prev_comp"].mean(), df_surf["R_rec_full"].mean()
    df_surf["L_star"] = df_surf["L_prev_comp"] - mu_L
    df_surf["R_star"] = df_surf["R_rec_full"] - mu_R
    df_surf["LxR"] = df_surf["L_star"] * df_surf["R_star"]
    cph_u, _, _ = fit_cox_cluster(df_surf, ["L_star", "R_star", "LxR", "b10"], strata_col=None, pen=1e-4)

    l_bins = [(0, 5, "<5m"), (5, 20, "5-20m"), (20, 60, "20-60m"), (60, 1e9, ">60m")]
    r_bins = [(0, 15, "<15m"), (15, 60, "15-60m"), (60, 180, "1-3h"), (180, 1e9, ">3h")]
    l_rep = {"<5m": 2.5, "5-20m": 12.0, "20-60m": 35.0, ">60m": 120.0}
    r_rep = {"<15m": 6.0, "15-60m": 35.0, "1-3h": 110.0, ">3h": 270.0}
    b_med = float(df_surf["b10"].median())

    surf_rows = []
    for la, lb, llbl in l_bins:
        for ra, rb, rlbl in r_bins:
            mask = (L_m >= la) & (L_m < lb) & (R_m >= ra) & (R_m < rb)
            n_ep = int(mask.sum())
            n_pt = int(df_surf.loc[mask, "patient_id"].nunique()) if n_ep > 0 else 0
            n_ev60 = int(df_surf.loc[mask, "event_60m"].sum()) if n_ep > 0 else 0
            supported = n_pt >= 5 and n_ep >= 10
            ls_v = np.log1p(l_rep[llbl]) - mu_L
            rs_v = np.log1p(r_rep[rlbl]) - mu_R
            row_x = pd.DataFrame([{"L_star": ls_v, "R_star": rs_v, "LxR": ls_v * rs_v, "b10": b_med}])
            s_3600 = float(cph_u.predict_survival_function(row_x, times=[3600.0]).iloc[0, 0])
            p_term_60m = 1.0 - s_3600
            surf_rows.append({
                "prev_dur_bin": llbl, "recovery_bin": rlbl,
                "n_episodes": n_ep, "n_patients": n_pt, "n_events_60m": n_ev60,
                "support_status": "SUPPORTED" if supported else "MASKED_LOW_SUPPORT",
                "adj_prob_term_60m": p_term_60m if supported else np.nan,
                "unmasked_model_prob_60m": p_term_60m,
            })
    pd.DataFrame(surf_rows).to_csv(RES / "exposure_recovery_surface.csv", index=False)


def run_extended_mundlak(df_all: pd.DataFrame):
    rows = []
    subsets = [
        ("4Cohort_All", df_all),
        ("4Cohort_NoLTAFDB", df_all[df_all["cohort"] != "LTAFDB"]),
        ("3Cohort_NoZenodo", df_all[df_all["cohort"] != "ZENODO"]),
        ("3Cohort_NoLTAFDB", df_all[(df_all["cohort"] != "ZENODO") & (df_all["cohort"] != "LTAFDB")]),
    ]
    for sname, d_raw in subsets:
        sub = d_raw[d_raw["d10"].notna() & d_raw["b10"].notna() & d_raw["L_prev_any"].notna() & d_raw["R_rec_full"].notna()].copy()
        for v in ["d10", "b10", "L_prev_any", "R_rec_full"]:
            pm = sub.groupby("patient_id")[v].transform("mean")
            sub[f"{v}_bw"] = pm
            sub[f"{v}_wi"] = sub[v] - pm

        # 1) Density-only Mundlak vs Full 4-variable Mundlak (Cohort-stratified)
        for mlbl, xcols in [
            ("Mundlak_DensityOnly_BurdenAdj", ["d10_wi", "d10_bw", "b10"]),
            ("Mundlak_4Var_FullDecomp", ["d10_wi", "d10_bw", "b10_wi", "b10_bw", "L_prev_any_wi", "L_prev_any_bw", "R_rec_full_wi", "R_rec_full_bw"]),
        ]:
            cph, s_fit, _ = fit_cox_cluster(sub, xcols, strata_col="cohort" if sub["cohort"].nunique() >= 2 else None, pen=1e-4)
            V = cph.variance_matrix_
            for base_v in (["d10"] if "DensityOnly" in mlbl else ["d10", "L_prev_any", "R_rec_full"]):
                wi_c, bw_c = f"{base_v}_wi", f"{base_v}_bw"
                b_wi, b_bw = float(cph.params_[wi_c]), float(cph.params_[bw_c])
                se_wi = float(np.sqrt(V.loc[wi_c, wi_c]))
                se_bw = float(np.sqrt(V.loc[bw_c, bw_c]))
                var_diff = float(V.loc[wi_c, wi_c] + V.loc[bw_c, bw_c] - 2.0 * V.loc[wi_c, bw_c])
                z_diff = (b_wi - b_bw) / np.sqrt(max(var_diff, 1e-12))
                p_diff = float(2.0 * (1.0 - stats.norm.cdf(abs(z_diff))))
                rows.append({
                    "subset": sname, "model": mlbl, "variable": base_v,
                    "n_episodes": len(s_fit), "n_patients": int(s_fit["patient_id"].nunique()), "n_events": int(s_fit["E"].sum()),
                    "within_hr": float(np.exp(b_wi)), "within_ci_lo": float(np.exp(b_wi - 1.96 * se_wi)), "within_ci_hi": float(np.exp(b_wi + 1.96 * se_wi)),
                    "between_hr": float(np.exp(b_bw)), "between_ci_lo": float(np.exp(b_bw - 1.96 * se_bw)), "between_ci_hi": float(np.exp(b_bw + 1.96 * se_bw)),
                    "p_within_vs_between": p_diff,
                })

        # 2) Comparator models on identical sample: Matched Overall Cox, Patient-Stratified Cox, Shared-Frailty, Past-Only Running Mean Reference
        cph_ov, _, _ = fit_cox_cluster(sub, ["d10", "b10", "L_prev_any", "R_rec_full"], strata_col="cohort" if sub["cohort"].nunique() >= 2 else None, pen=1e-4)
        hr_ov, lo_ov, hi_ov, _, _, _ = extract_term(cph_ov, "d10")
        rows.append({"subset": sname, "model": "Comparator_MatchedOverall_Cox", "variable": "d10", "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events": int(sub["E"].sum()), "within_hr": np.nan, "within_ci_lo": np.nan, "within_ci_hi": np.nan, "between_hr": hr_ov, "between_ci_lo": lo_ov, "between_ci_hi": hi_ov, "p_within_vs_between": np.nan})

        pt_ev = sub.groupby("patient_id").agg(n=("E", "size"), ev=("E", "sum"))
        sub_mp = sub[sub["patient_id"].isin(pt_ev[(pt_ev["n"] >= 2) & (pt_ev["ev"] >= 1)].index)].copy()
        if len(sub_mp) >= 20:
            cph_ps, _, _ = fit_cox_cluster(sub_mp, ["d10", "b10", "L_prev_any", "R_rec_full"], strata_col="patient_id", pen=1e-4)
            hr_ps, lo_ps, hi_ps, _, _, _ = extract_term(cph_ps, "d10")
            rows.append({"subset": sname, "model": "Comparator_PatientStratified_Cox", "variable": "d10", "n_episodes": len(sub_mp), "n_patients": int(sub_mp["patient_id"].nunique()), "n_events": int(sub_mp["E"].sum()), "within_hr": hr_ps, "within_ci_lo": lo_ps, "within_ci_hi": hi_ps, "between_hr": np.nan, "between_ci_lo": np.nan, "between_ci_hi": np.nan, "p_within_vs_between": np.nan})

        # Past-only causal patient mean decomposition using f5_running_mean_w6h_density (no future leakage)
        sub_p = sub[sub["f5_running_mean_w6h_density"].notna()].copy()
        if len(sub_p) >= 20:
            sub_p["d10_past_bw"] = sub_p["f5_running_mean_w6h_density"].to_numpy(float) / 0.10
            sub_p["d10_past_wi"] = sub_p["d10"] - sub_p["d10_past_bw"]
            cph_po, _, _ = fit_cox_cluster(sub_p, ["d10_past_wi", "d10_past_bw", "b10"], strata_col="cohort" if sub_p["cohort"].nunique() >= 2 else None, pen=1e-4)
            hr_pw, lo_pw, hi_pw, _, _, _ = extract_term(cph_po, "d10_past_wi")
            hr_pb, lo_pb, hi_pb, _, _, _ = extract_term(cph_po, "d10_past_bw")
            rows.append({"subset": sname, "model": "Comparator_PastOnly_RunningRef", "variable": "d10", "n_episodes": len(sub_p), "n_patients": int(sub_p["patient_id"].nunique()), "n_events": int(sub_p["E"].sum()), "within_hr": hr_pw, "within_ci_lo": lo_pw, "within_ci_hi": hi_pw, "between_hr": hr_pb, "between_ci_lo": lo_pb, "between_ci_hi": hi_pb, "p_within_vs_between": np.nan})

        # Shared Gamma frailty (Weibull) on d10_wi + d10_bw + b10
        gf = fit_gamma_frailty_weibull(sub, ["d10_wi", "d10_bw", "b10"])
        if gf and "d10_wi" in gf["vars"] and "d10_bw" in gf["vars"]:
            vw, vb = gf["vars"]["d10_wi"], gf["vars"]["d10_bw"]
            rows.append({"subset": sname, "model": "Comparator_SharedFrailty_Weibull", "variable": "d10", "n_episodes": len(sub), "n_patients": int(sub["patient_id"].nunique()), "n_events": int(sub["E"].sum()), "within_hr": vw["effect"], "within_ci_lo": vw["ci_lo"], "within_ci_hi": vw["ci_hi"], "between_hr": vb["effect"], "between_ci_lo": vb["ci_lo"], "between_ci_hi": vb["ci_hi"], "p_within_vs_between": np.nan})

    pd.DataFrame(rows).to_csv(RES / "extended_mundlak_decomposition.csv", index=False)


def run_shdb_clinical_sensitivity(df_all: pd.DataFrame):
    sh = df_all[df_all["cohort"] == "SHDB"].copy()
    sh["sex_male"] = (sh["f8_sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    sh["age10"] = sh["f8_age"].to_numpy(float) / 10.0
    sh["lad10"] = sh["f8_lad_mm"].to_numpy(float) / 10.0
    sh["lvef10"] = sh["f8_lvef_pct"].to_numpy(float) / 10.0
    clin_cols = ["age10", "sex_male", "lad10", "lvef10"]

    rows = []
    # Population 1: Density-defined SHDB complete cases
    sh_d = sh[sh["d10"].notna() & sh["b10"].notna() & sh["lad10"].notna()].copy()
    for mlbl, xcols in [
        ("SHDB_Density_Burden_Unadj", ["d10", "b10"]),
        ("SHDB_Density_Burden_Plus_LAD", ["d10", "b10", "lad10"]),
        ("SHDB_Density_Burden_Plus_AgeSex", ["d10", "b10", "age10", "sex_male"]),
        ("SHDB_Density_Burden_Plus_FullClin4", ["d10", "b10"] + clin_cols),
    ]:
        cph, s_fit, _ = fit_cox_cluster(sh_d, xcols, strata_col=None, pen=1e-4)
        hr_d, lo_d, hi_d, _, _, p_d = extract_term(cph, "d10")
        hr_lad, _, _, _, _, p_lad = extract_term(cph, "lad10")
        rows.append({"population": "SHDB_DensityDefined", "model": mlbl, "n_episodes": len(s_fit), "n_patients": int(s_fit["patient_id"].nunique()), "n_events": int(s_fit["E"].sum()), "target_term": "d10", "hr": hr_d, "ci_lo": lo_d, "ci_hi": hi_d, "p": p_d, "hr_lad10": hr_lad, "p_lad10": p_lad})

    # Population 2: SHDB Complete-Prior Exposure-Recovery complete cases
    sh_er = sh[sh["L_prev_comp"].notna() & sh["R_rec_full"].notna() & sh["b10"].notna() & sh["lad10"].notna()].copy()
    sh_er["L_star"] = sh_er["L_prev_comp"] - sh_er["L_prev_comp"].mean()
    sh_er["R_star"] = sh_er["R_rec_full"] - sh_er["R_rec_full"].mean()
    sh_er["LxR"] = sh_er["L_star"] * sh_er["R_star"]
    for mlbl, xcols in [
        ("SHDB_ExpRec_Unadj", ["L_star", "R_star", "LxR", "b10"]),
        ("SHDB_ExpRec_Plus_FullClin4", ["L_star", "R_star", "LxR", "b10"] + clin_cols),
    ]:
        cph, s_fit, _ = fit_cox_cluster(sh_er, xcols, strata_col=None, pen=1e-4)
        for t in ["L_star", "R_star", "LxR"]:
            hr_t, lo_t, hi_t, _, _, p_t = extract_term(cph, t)
            rows.append({"population": "SHDB_CompletePrior", "model": mlbl, "n_episodes": len(s_fit), "n_patients": int(s_fit["patient_id"].nunique()), "n_events": int(s_fit["E"].sum()), "target_term": t, "hr": hr_t, "ci_lo": lo_t, "ci_hi": hi_t, "p": p_t, "hr_lad10": extract_term(cph, "lad10")[0], "p_lad10": extract_term(cph, "lad10")[5]})

    pd.DataFrame(rows).to_csv(RES / "shdb_clinical_sensitivity.csv", index=False)


def main():
    print("Step 3: Physiological hierarchy A-I, Exposure-Recovery interaction, Extended Mundlak & SHDB clinical sensitivity...", flush=True)
    enriched = pd.read_parquet(SPIT_LOCAL / "spitaler_enriched_manifest.parquet")
    df_all = prepare_enriched(enriched)
    run_hierarchy(df_all)
    run_exposure_recovery_interaction(df_all)
    run_extended_mundlak(df_all)
    run_shdb_clinical_sensitivity(df_all)

    h = pd.read_csv(RES / "physiological_hierarchy_cox.csv")
    print("\n=== PHYSIOLOGICAL HIERARCHY A-I (4-COHORT, COHORT-STRAT MATCHED ALL) ===")
    print(h[(h["cohort_set"] == "4Cohort") & (h["stratification"] == "CohortStrat_MatchedAll")][["model", "n_episodes", "n_patients", "hr_d10", "ci_lo_d10", "ci_hi_d10", "p_d10"]].to_string(index=False))
    ir = pd.read_csv(RES / "exposure_recovery_interaction.csv")
    print("\n=== EXPOSURE x RECOVERY INTERACTION ===")
    print(ir[ir["adjustment"] == "Adj_Burden"][["sensitivity", "stratification", "n_episodes", "hr_L_star", "hr_R_star", "hr_LxR", "p_LxR"]].to_string(index=False))
    sh = pd.read_csv(RES / "shdb_clinical_sensitivity.csv")
    print("\n=== SHDB CLINICAL SENSITIVITY ===")
    print(sh[sh["target_term"] == "d10"].to_string(index=False))


if __name__ == "__main__":
    main()
