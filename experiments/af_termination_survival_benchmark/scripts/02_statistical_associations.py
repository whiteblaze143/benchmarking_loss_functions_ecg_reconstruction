#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 2:
Statistical Association Suite (S01-S08) and Historical Target Reconciliation.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter
from scipy.stats import norm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments/af_termination_survival_benchmark/results"
N_AFT_BOOT = 1000
SEED = 2026


def fit_cox_robust(df: pd.DataFrame, cols: list[str], strata_col: str = "cohort", dur_col: str = "remaining_sec", ev_col: str = "terminated"):
    cph = CoxPHFitter(penalizer=1e-6)
    fit_df = df.copy()
    if strata_col == "patient":
        fit_df["_strata_col"] = fit_df["patient"]
        strata_use = "_strata_col"
    else:
        strata_use = strata_col
    fit_df = fit_df[[dur_col, ev_col, "patient", strata_use] + cols].copy()
    fit_df[dur_col] = np.maximum(fit_df[dur_col].astype(float), 1e-3)
    fit_df[ev_col] = fit_df[ev_col].astype(int)
    cph.fit(fit_df, duration_col=dur_col, event_col=ev_col, strata=strata_use, cluster_col="patient", robust=True)
    X, T, E, W, _, _, _ = cph._preprocess_dataframe(fit_df)
    X_norm = (X - cph._norm_mean) / cph._norm_std
    S = pd.DataFrame(cph._compute_sandwich_estimator(X_norm, T, E, W), index=X.columns, columns=X.columns)
    return cph, S


def extract_cox_row(model_id: str, spec: str, df: pd.DataFrame, cph: CoxPHFitter, term: str):
    beta = float(cph.params_[term])
    se = float(cph.summary.loc[term, "se(coef)"])
    hr = float(np.exp(beta))
    lo = float(np.exp(beta - 1.96 * se))
    hi = float(np.exp(beta + 1.96 * se))
    p = float(cph.summary.loc[term, "p"])
    return {
        "model_id": model_id,
        "specification": spec,
        "term": term,
        "n_episodes": len(df),
        "n_patients": int(df["patient"].nunique()),
        "n_events": int(df["terminated"].sum()),
        "beta_or_log_tr": beta,
        "se_robust": se,
        "hr_or_tr": hr,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "p_value": p,
        "se_unclustered_model": np.nan,
        "inference_method": "cluster_robust_sandwich",
    }


def main():
    man = pd.read_parquet(RES / "canonical_episode_manifest.parquet")
    # Strict remaining duration post 6-min landmark (df['remaining_sec'] is time post landmark)
    def_df = man[man["w6h_density"].notna()].copy().reset_index(drop=True)
    def_df["D_10"] = def_df["w6h_density"] * 10.0
    def_df["B_10"] = def_df["w6h_burden"] * 10.0
    conv_cols = ["w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur"]

    # S01: Pooled Cox PH
    s01_specs = [
        ("S01_Density_Alone", ["D_10"], "D_10"),
        ("S01_Burden_Alone", ["B_10"], "B_10"),
        ("S01_Burden_Plus_Density", ["D_10", "B_10"], "D_10"),
        ("S01_Burden_Density_ConvHistory", ["D_10", "B_10"] + conv_cols, "D_10"),
    ]
    cox_rows = []
    for sp, cols, term in s01_specs:
        cph, _ = fit_cox_robust(def_df, cols)
        cox_rows.append(extract_cox_row("S01", sp, def_df, cph, term))

    # S06: AFT Models (Weibull, LogNormal, LogLogistic) with cohort fixed effects
    # and cohort-stratified patient-clustered bootstrap (N=1000) for cluster-robust inference
    def_df_coh = pd.get_dummies(def_df, columns=["cohort"], drop_first=True, dtype=float)
    coh_dums = sorted([c for c in def_df_coh.columns if c.startswith("cohort_")])
    aft_cols = ["D_10", "B_10"] + coh_dums

    # Pre-generate 1,000 cohort-stratified patient-clustered bootstrap index lists
    rng = np.random.default_rng(SEED)
    cohs = sorted(def_df["cohort"].unique())
    pts_by_c = {c: def_df.loc[def_df["cohort"] == c, "patient"].unique() for c in cohs}
    pt_idx = {p: np.where(def_df["patient"].values == p)[0] for p in def_df["patient"].unique()}
    boot_indices = []
    for _ in range(N_AFT_BOOT):
        bi = []
        for c in cohs:
            for pt in rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True):
                bi.extend(pt_idx[pt])
        boot_indices.append(np.asarray(bi, dtype=int))

    fdf_base = def_df_coh[["remaining_sec", "terminated"] + aft_cols].copy()
    fdf_base["remaining_sec"] = np.maximum(fdf_base["remaining_sec"].astype(float), 1e-3)
    fdf_base["terminated"] = fdf_base["terminated"].astype(int)

    for aft_nm, cls in [("S06_Weibull_AFT", WeibullAFTFitter), ("S06_LogNormal_AFT", LogNormalAFTFitter), ("S06_LogLogistic_AFT", LogLogisticAFTFitter)]:
        aft = cls(penalizer=1e-4)
        aft.fit(fdf_base, duration_col="remaining_sec", event_col="terminated")
        if ("lambda_", "D_10") in aft.params_.index:
            idx_k = ("lambda_", "D_10")
        elif ("mu_", "D_10") in aft.params_.index:
            idx_k = ("mu_", "D_10")
        else:
            idx_k = ("alpha_", "D_10")
        b = float(aft.params_.loc[idx_k])
        se_unclustered = float(aft.summary.loc[idx_k, "se(coef)"])

        boot_b = []
        for bi in boot_indices:
            try:
                aft_b = cls(penalizer=1e-4)
                aft_b.fit(fdf_base.iloc[bi].reset_index(drop=True), duration_col="remaining_sec", event_col="terminated")
                val = float(aft_b.params_.loc[idx_k])
                if np.isfinite(val):
                    boot_b.append(val)
            except Exception:
                continue
        boot_b_arr = np.asarray(boot_b, dtype=float)
        se_boot = float(np.std(boot_b_arr, ddof=1))
        ci_lo_b, ci_hi_b = np.percentile(boot_b_arr, [2.5, 97.5])
        p_boot = float(2.0 * norm.sf(abs(b / se_boot))) if se_boot > 0 else np.nan
        cox_rows.append({
            "model_id": "S06", "specification": aft_nm, "term": "D_10_TimeRatio",
            "n_episodes": len(def_df), "n_patients": int(def_df["patient"].nunique()),
            "n_events": int(def_df["terminated"].sum()), "beta_or_log_tr": b, "se_robust": se_boot,
            "hr_or_tr": float(np.exp(b)), "ci95_lo": float(np.exp(ci_lo_b)),
            "ci95_hi": float(np.exp(ci_hi_b)), "p_value": p_boot,
            "se_unclustered_model": se_unclustered,
            "inference_method": f"patient_clustered_bootstrap_{len(boot_b_arr)}",
        })

    # S07: Nonlinear density & interaction
    def_df["D_10_sq"] = (def_df["D_10"] - def_df["D_10"].mean()) ** 2
    def_df["D_x_B"] = (def_df["D_10"] - def_df["D_10"].mean()) * (def_df["B_10"] - def_df["B_10"].mean())
    cph_nl, _ = fit_cox_robust(def_df, ["D_10", "D_10_sq", "B_10"])
    cox_rows.append(extract_cox_row("S07", "S07_Quadratic_Density", def_df, cph_nl, "D_10_sq"))
    cph_int, _ = fit_cox_robust(def_df, ["D_10", "B_10", "D_x_B"])
    cox_rows.append(extract_cox_row("S07", "S07_Density_x_Burden", def_df, cph_int, "D_x_B"))

    # S08: Recurrent-event sensitivities (PWP gap-time & Patient-stratified Cox)
    def_df["ep_rank"] = def_df.groupby("patient")["onset_sec"].rank(method="first").astype(int).clip(upper=5)
    def_df["strata_pwp"] = def_df["cohort"] + "_ep" + def_df["ep_rank"].astype(str)
    cph_pwp, _ = fit_cox_robust(def_df, ["D_10", "B_10"], strata_col="strata_pwp")
    cox_rows.append(extract_cox_row("S08", "S08_PWP_GapTime", def_df, cph_pwp, "D_10"))

    multi_pt = def_df.groupby("patient").filter(lambda g: len(g) >= 2 and g["terminated"].sum() >= 1).copy()
    cph_ptstrat, _ = fit_cox_robust(multi_pt, ["D_10", "B_10"], strata_col="patient")
    cox_rows.append(extract_cox_row("S08", "S08_Patient_Stratified_Cox", multi_pt, cph_ptstrat, "D_10"))

    cox_df = pd.DataFrame(cox_rows)
    cox_df.to_csv(RES / "cox_association_results.csv", index=False)

    # S02: Contextual Mundlak Cox Model
    mund_rows = []
    for sub_lbl, sub_df, extra_cols in [
        ("Full_DefinedDensity_BurdenAdj", def_df.copy(), []),
        ("Full_DefinedDensity_ConvHistoryAdj", def_df.copy(), conv_cols),
        ("MultiEpisode_Ge2_BurdenAdj", def_df.groupby("patient").filter(lambda g: len(g) >= 2).copy(), []),
        ("Excl_LTAFDB_BurdenAdj", def_df[def_df["cohort"] != "LTAFDB"].copy(), []),
    ]:
        pt_m = sub_df.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
        sub_df["D_W"] = (sub_df["w6h_density"] - pt_m["w6h_density"]) * 10.0
        sub_df["D_B"] = pt_m["w6h_density"] * 10.0
        sub_df["B_W"] = (sub_df["w6h_burden"] - pt_m["w6h_burden"]) * 10.0
        sub_df["B_B"] = pt_m["w6h_burden"] * 10.0
        cols_m = ["D_W", "D_B", "B_W", "B_B"] + extra_cols
        cph_m, sand_m = fit_cox_robust(sub_df, cols_m)
        diff_wb = float(cph_m.params_["D_W"] - cph_m.params_["D_B"])
        se_diff = float(np.sqrt(max(0.0, sand_m.loc["D_W", "D_W"] + sand_m.loc["D_B", "D_B"] - 2.0 * sand_m.loc["D_W", "D_B"])))
        p_diff = float(2.0 * norm.sf(abs(diff_wb / se_diff))) if se_diff > 0 else np.nan
        n_var_pts = int((sub_df.groupby("patient")["w6h_density"].std().fillna(0.0) > 1e-6).sum())
        mund_rows.append({
            "specification": sub_lbl,
            "n_episodes": len(sub_df),
            "n_patients": int(sub_df["patient"].nunique()),
            "n_patients_with_within_var": n_var_pts,
            "hr_within": float(np.exp(cph_m.params_["D_W"])),
            "ci95_within_lo": float(np.exp(cph_m.params_["D_W"] - 1.96 * cph_m.summary.loc["D_W", "se(coef)"])),
            "ci95_within_hi": float(np.exp(cph_m.params_["D_W"] + 1.96 * cph_m.summary.loc["D_W", "se(coef)"])),
            "p_within": float(cph_m.summary.loc["D_W", "p"]),
            "hr_between": float(np.exp(cph_m.params_["D_B"])),
            "ci95_between_lo": float(np.exp(cph_m.params_["D_B"] - 1.96 * cph_m.summary.loc["D_B", "se(coef)"])),
            "ci95_between_hi": float(np.exp(cph_m.params_["D_B"] + 1.96 * cph_m.summary.loc["D_B", "se(coef)"])),
            "p_between": float(cph_m.summary.loc["D_B", "p"]),
            "diff_loghr_w_minus_b": diff_wb,
            "p_diff_wb_sandwich": p_diff,
        })
    mund_df = pd.DataFrame(mund_rows)
    mund_df.to_csv(RES / "mundlak_association_results.csv", index=False)

    # S03: Prospective Historical-Reference Cox Model
    prosp = def_df[def_df["f5_n_prior_def_density"] >= 1].copy().reset_index(drop=True)
    prosp["D_W_prosp"] = (prosp["w6h_density"] - prosp["f5_running_mean_w6h_density"]) * 10.0
    prosp["D_B_prosp"] = prosp["f5_running_mean_w6h_density"] * 10.0
    cph_pr, _ = fit_cox_robust(prosp, ["D_W_prosp", "D_B_prosp", "B_10"])
    pr_rows = [
        extract_cox_row("S03", "Prospective_PastOnly_Within", prosp, cph_pr, "D_W_prosp"),
        extract_cox_row("S03", "Prospective_PastOnly_BetweenRef", prosp, cph_pr, "D_B_prosp"),
    ]
    pd.DataFrame(pr_rows).to_csv(RES / "prospective_density_reference_results.csv", index=False)

    # Adjustment attenuation summary
    att = pd.DataFrame([
        {"model": "S01_Pooled_BurdenAdj", "hr_density": float(cox_df.loc[cox_df["specification"] == "S01_Burden_Plus_Density", "hr_or_tr"].iloc[0]), "p_value": float(cox_df.loc[cox_df["specification"] == "S01_Burden_Plus_Density", "p_value"].iloc[0])},
        {"model": "S01_Pooled_ConvHistAdj", "hr_density": float(cox_df.loc[cox_df["specification"] == "S01_Burden_Density_ConvHistory", "hr_or_tr"].iloc[0]), "p_value": float(cox_df.loc[cox_df["specification"] == "S01_Burden_Density_ConvHistory", "p_value"].iloc[0])},
        {"model": "S02_Between_BurdenAdj", "hr_density": float(mund_df.loc[mund_df["specification"] == "Full_DefinedDensity_BurdenAdj", "hr_between"].iloc[0]), "p_value": float(mund_df.loc[mund_df["specification"] == "Full_DefinedDensity_BurdenAdj", "p_between"].iloc[0])},
        {"model": "S02_Between_ConvHistAdj", "hr_density": float(mund_df.loc[mund_df["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "hr_between"].iloc[0]), "p_value": float(mund_df.loc[mund_df["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "p_between"].iloc[0])},
    ])
    att.to_csv(RES / "adjustment_attenuation_results.csv", index=False)

    print("=== S01 / S06 / S07 / S08 COX & AFT RESULTS ===")
    print(cox_df[["specification", "n_episodes", "n_patients", "hr_or_tr", "ci95_lo", "ci95_hi", "p_value"]].to_string(index=False))
    print("\n=== S02 MUNDLAK CONTEXTUAL RESULTS ===")
    print(mund_df[["specification", "n_episodes", "n_patients", "hr_within", "p_within", "hr_between", "p_between", "p_diff_wb_sandwich"]].to_string(index=False))
    print("\n=== S03 PROSPECTIVE PAST-ONLY RESULTS ===")
    print(pd.DataFrame(pr_rows)[["specification", "n_episodes", "n_patients", "hr_or_tr", "ci95_lo", "ci95_hi", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
