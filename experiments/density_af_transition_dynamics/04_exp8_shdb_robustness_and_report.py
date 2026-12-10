#!/home/mithunmanivannan/.venv/bin/python3
"""
Experiment 8 (SHDB Clinical Context), Sec 13 (Prediction on Corrected Support & P4),
Sec 14-15 (Holm Multiplicity, Robustness Matrix, Convergence Diagnostics).
Outputs in experiments/density_af_transition_dynamics/:
  - shdb_clinical_context_results.csv
  - prediction_corrected_support_metrics.csv
  - robustness_matrix.csv
  - multiplicity_adjusted_results.csv
  - model_convergence_diagnostics.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics"
SHDB_META = Path("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv")

CONV_COLS = [
    "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
    "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
]


def run_exp8_shdb(ri: pd.DataFrame, runs_g0: pd.DataFrame):
    print("--- Running Exp 8: SHDB Clinical Context Audit ---")
    sh = pd.read_csv(SHDB_META)
    sh = sh[sh["Annotated"].astype(bool)].copy()
    sh["record"] = sh["Data_ID"].astype(int).astype(str).str.zfill(3)

    # Recording-level transition rates in SHDB
    sh_ri = ri[ri["cohort"] == "SHDB"]
    sh_runs = runs_g0[runs_g0["cohort"] == "SHDB"]
    rec_rows = []
    for rec, g in sh_ri.groupby("record"):
        af_h = float(g.loc[g["rhythm"] == "AF", "dur_sec"].sum()) / 3600.0
        na_h = float(g.loc[g["rhythm"] == "nonAF", "dur_sec"].sum()) / 3600.0
        gr = sh_runs[sh_runs["record"] == rec]
        n_init = int((~gr["boundary_censored_start"]).sum())
        n_term = int((~gr["boundary_censored_end"]).sum())
        rec_rows.append({
            "record": rec, "af_h": af_h, "nonaf_h": na_h,
            "af_burden_pct": 100.0 * af_h / max(1e-6, af_h + na_h),
            "init_rate_per_h": (n_init / na_h) if na_h > 0.1 else np.nan,
            "term_rate_per_h": (n_term / af_h) if af_h > 0.1 else np.nan,
        })
    rec_df = pd.DataFrame(rec_rows)
    merged = sh.merge(rec_df, on="record", how="inner")
    # Deduplicate to 1 observation per patient (Subject_ID, earliest Date_Holter / Data_ID)
    merged_pt = merged.sort_values(["Subject_ID", "Data_ID"]).groupby("Subject_ID").first().reset_index()
    print(f"SHDB annotated records={len(merged)}, unique patients={len(merged_pt)}")

    # Audit availability of 12 clinical variables
    vars_12 = ["Age_at_Holter", "Sex", "BMI", "AF_Type", "Echo_LAD", "Echo_LVEF",
               "Previous_AF_Ablation", "Antiarrhythmic_Drug_BB", "Antiarrhythmic_Drug_nonBB",
               "HTN", "CHF", "Stroke"]
    out_rows = []
    for v in vars_12:
        n_avail = int(merged_pt[v].notna().sum())
        out_rows.append({
            "section": "availability_audit", "variable": v,
            "n_patients_total": len(merged_pt), "n_available": n_avail,
            "pct_available": 100.0 * n_avail / len(merged_pt),
            "estimate": np.nan, "p_value": np.nan,
            "notes": f"Unique patients={len(merged_pt)}; medication/ablation/stroke confounded & non-prospective",
        })

    # Prespecified structural & phenotype correlations (1 obs/patient)
    for x_col, y_col, desc in [
        ("Echo_LAD", "init_rate_per_h", "LAD vs AF initiation rate (per nonAF h)"),
        ("Echo_LAD", "term_rate_per_h", "LAD vs AF termination rate (per AF h)"),
        ("Echo_LVEF", "af_burden_pct", "LVEF vs AF burden (%)"),
    ]:
        sub = merged_pt[[x_col, y_col]].dropna()
        r_sp, p_sp = spearmanr(sub[x_col], sub[y_col]) if len(sub) >= 10 else (np.nan, np.nan)
        out_rows.append({
            "section": "structural_spearman", "variable": f"{x_col}_vs_{y_col}",
            "n_patients_total": len(merged_pt), "n_available": len(sub),
            "pct_available": 100.0 * len(sub) / len(merged_pt),
            "estimate": float(r_sp), "p_value": float(p_sp), "notes": desc,
        })

    # Parsimonious Age + Sex + Echo_LAD regression on log(1 + term_rate) and af_burden_pct
    sub_reg = merged_pt[["Age_at_Holter", "Sex", "Echo_LAD", "af_burden_pct", "term_rate_per_h"]].dropna().copy()
    sub_reg["male"] = (sub_reg["Sex"] == "M").astype(float)
    X_as = sm.add_constant(sub_reg[["Age_at_Holter", "male", "Echo_LAD"]].values)
    fit_b = sm.OLS(sub_reg["af_burden_pct"].values, X_as).fit(cov_type="HC3")
    out_rows.append({
        "section": "parsimonious_age_sex_lad", "variable": "Echo_LAD_on_af_burden_pct",
        "n_patients_total": len(merged_pt), "n_available": len(sub_reg),
        "pct_available": 100.0 * len(sub_reg) / len(merged_pt),
        "estimate": float(fit_b.params[3]), "p_value": float(fit_b.pvalues[3]),
        "notes": "Adjusted for Age_at_Holter + Sex (HC3 SE)",
    })
    pd.DataFrame(out_rows).to_csv(OUT_DIR / "shdb_clinical_context_results.csv", index=False)


def run_sec13_prediction(exp_df: pd.DataFrame):
    print("--- Running Sec 13: Prediction on Corrected Support (P2 & P4 Non-Overlapping) ---")
    p2 = exp_df[exp_df["active_af_at_landmark"] & exp_df["complete_6h"]].copy().reset_index(drop=True)
    keep_nonov = []
    for (_, _), g in p2.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        le = -1.0
        for idx, r in gs.iterrows():
            tL = float(r["onset_sec"]) + 360.0
            if tL >= le - 1e-6:
                keep_nonov.append(idx)
                le = tL + 21600.0
    p4 = p2.loc[keep_nonov].copy().reset_index(drop=True)

    rows = []
    for pop_nm, d in [("P2_all_435", p2), ("P4_nonoverlapping_225", p4)]:
        cohs = sorted(d["cohort"].unique())
        y = d["future_af_min_6h"].to_numpy(float)
        preds = {"P1_HistBurdenCarry": np.zeros(len(d)), "P2_ConvHistory_Ridge": np.zeros(len(d)), "P3_Conv_Plus_Density": np.zeros(len(d))}
        for c in cohs:
            tr, te = (d["cohort"] != c).values, (d["cohort"] == c).values
            preds["P1_HistBurdenCarry"][te] = d.loc[te, "w6h_burden"].values * 360.0
            for mnm, cols in [("P2_ConvHistory_Ridge", CONV_COLS), ("P3_Conv_Plus_Density", CONV_COLS + ["w6h_density_fill"])]:
                imp, sc = SimpleImputer(strategy="median"), StandardScaler()
                Xtr = sc.fit_transform(imp.fit_transform(d.loc[tr, cols]))
                Xte = sc.transform(imp.transform(d.loc[te, cols]))
                reg = Ridge(alpha=10.0).fit(Xtr, y[tr])
                preds[mnm][te] = np.clip(reg.predict(Xte), 0.0, 360.0)
        for mnm, p in preds.items():
            maes = [float(mean_absolute_error(y[d["cohort"] == c], p[d["cohort"] == c])) for c in cohs]
            rmses = [float(np.sqrt(mean_squared_error(y[d["cohort"] == c], p[d["cohort"] == c]))) for c in cohs]
            pw_maes = [float(pd.DataFrame({"pt": d.loc[d["cohort"] == c, "patient"].values, "e": np.abs(y[d["cohort"] == c] - p[d["cohort"] == c])}).groupby("pt")["e"].mean().mean()) for c in cohs]
            rows.append({
                "population": pop_nm, "model": mnm, "n_ep": len(d), "n_pt": int(d["patient"].nunique()),
                "loco_mae_ew": float(np.mean(maes)), "loco_rmse_ew": float(np.mean(rmses)), "loco_mae_pw": float(np.mean(pw_maes)),
            })
    pd.DataFrame(rows).to_csv(OUT_DIR / "prediction_corrected_support_metrics.csv", index=False)


def run_multiplicity_and_robustness():
    cox_df = pd.read_csv(OUT_DIR / "transition_specific_cox_models.csv")
    joint_df = pd.read_csv(OUT_DIR / "joint_transition_contrasts.csv")
    j_prim = joint_df[joint_df["spec"] == "primary_harmonized_full"].iloc[0]
    t_prim = cox_df[cox_df["model"] == "T_termination_full_eligible"].iloc[0]
    r_prim = cox_df[cox_df["model"] == "R_reinitiation_from_offset"].iloc[0]

    # 4-test primary inferential family (Holm step-down)
    # Note: if R_reinitiation PHReg robust SE was NaN, use joint_df or mark NaN cleanly
    fam = [
        ("1_Between_Density_Termination_T", float(t_prim["beta_B"]), float(t_prim["p_B"])),
        ("2_Between_Density_Reinitiation_R", float(r_prim["beta_B"]), float(r_prim["p_B"])),
        ("3_Joint_Contrast_H1B_T_minus_R", float(j_prim["diff_B_T_minus_R"]), float(j_prim["p_diff_B"])),
        ("4_Joint_Contrast_H1W_T_minus_R", float(j_prim["diff_W_T_minus_R"]), float(j_prim["p_diff_W"])),
    ]
    # Holm adjustment over non-NaN p-values
    valid_idx = [i for i, (_, _, p) in enumerate(fam) if np.isfinite(p)]
    sorted_idx = sorted(valid_idx, key=lambda i: fam[i][2])
    m = len(sorted_idx)
    holm_p = {i: np.nan for i in range(len(fam))}
    prev_max = 0.0
    for rank, idx in enumerate(sorted_idx):
        adj = min(1.0, (m - rank) * fam[idx][2])
        prev_max = max(prev_max, adj)
        holm_p[idx] = prev_max

    mult_rows = [{"test": nm, "estimate": est, "raw_p": p, "holm_adjusted_p": holm_p[i], "significant_at_005": bool(holm_p[i] < 0.05) if np.isfinite(holm_p[i]) else False}
                 for i, (nm, est, p) in enumerate(fam)]
    pd.DataFrame(mult_rows).to_csv(OUT_DIR / "multiplicity_adjusted_results.csv", index=False)

    # Robustness matrix summary
    rob_rows = []
    for _, r in joint_df.iterrows():
        rob_rows.append({"domain": "joint_transition_cox", "specification": r["spec"], "n_units": int(r["n_rows"]), "n_patients": int(r["n_pt"]),
                         "est_1": r["diff_B_T_minus_R"], "p_1": r["p_diff_B"], "est_2": r["diff_W_T_minus_R"], "p_2": r["p_diff_W"]})
    sens_ce = pd.read_csv(CE_DIR / "clinical_endpoint_cohort_sensitivity.csv")
    for _, r in sens_ce.iterrows():
        rob_rows.append({"domain": "future_6h_exposure", "specification": r["sensitivity"], "n_units": int(r["n_ep"]), "n_patients": int(r["n_pt"]),
                         "est_1": r["beta_b"], "p_1": r["p_b"], "est_2": r["beta_w"], "p_2": r["p_w"]})
    pd.DataFrame(rob_rows).to_csv(OUT_DIR / "robustness_matrix.csv", index=False)

    # Convergence diagnostics
    conv_rows = [
        {"model": r["model"], "n_ep": int(r["n_ep"]), "condition_number": float(r["cond_num"]), "robust_se_finite": bool(np.isfinite(r["p_B"]))}
        for _, r in cox_df.iterrows()
    ]
    conv_rows.append({"model": "joint_stacked_primary_boot2000", "n_ep": int(j_prim["n_rows"]),
                      "condition_number": np.nan, "robust_se_finite": bool(np.isfinite(j_prim["p_diff_B"]))})
    pd.DataFrame(conv_rows).to_csv(OUT_DIR / "model_convergence_diagnostics.csv", index=False)


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    run_exp8_shdb(ri, runs_g0)
    run_sec13_prediction(exp_df)
    run_multiplicity_and_robustness()
    print("Saved shdb_clinical_context_results.csv, prediction_corrected_support_metrics.csv, robustness_matrix.csv, multiplicity_adjusted_results.csv, model_convergence_diagnostics.csv.")


if __name__ == "__main__":
    main()
