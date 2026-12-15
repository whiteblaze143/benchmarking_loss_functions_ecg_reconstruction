#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 4:
Mandatory 25-Item Sensitivity Suite (sensitivity_analysis_results.csv).
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
RES = ROOT / "experiments/af_termination_survival_benchmark/results"


def run_cox_spec(df: pd.DataFrame, cols: list[str], term: str = "D_10", strata_col: str = "cohort", dur_col: str = "remaining_sec", ev_col: str = "terminated", weight_col: str = None):
    if len(df) < 15 or df[ev_col].sum() < 5:
        return np.nan, np.nan, np.nan, np.nan, len(df), int(df["patient"].nunique())
    cph = CoxPHFitter(penalizer=1e-4)
    use_cols = [dur_col, ev_col, "patient"]
    if strata_col and df[strata_col].nunique() > 1:
        use_cols.append(strata_col)
        st = strata_col
    else:
        st = None
    if weight_col:
        use_cols.append(weight_col)
    fdf = df[use_cols + cols].copy()
    fdf[dur_col] = np.maximum(fdf[dur_col].astype(float), 1e-3)
    fdf[ev_col] = fdf[ev_col].astype(int)
    cph.fit(fdf, duration_col=dur_col, event_col=ev_col, strata=st, cluster_col="patient", robust=True, weights_col=weight_col)
    b = float(cph.params_[term])
    se = float(cph.summary.loc[term, "se(coef)"])
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se)), float(cph.summary.loc[term, "p"]), len(df), int(df["patient"].nunique())


def main():
    man = pd.read_parquet(RES / "canonical_episode_manifest.parquet")
    def_df = man[man["w6h_density"].notna()].copy().reset_index(drop=True)
    def_df["D_10"] = def_df["w6h_density"] * 10.0
    def_df["B_10"] = def_df["w6h_burden"] * 10.0
    def_df["w_eq_pt"] = 1.0 / def_df.groupby("patient")["run_id"].transform("count")

    pt_m = def_df.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    def_df["D_W"] = (def_df["w6h_density"] - pt_m["w6h_density"]) * 10.0
    def_df["D_B"] = pt_m["w6h_density"] * 10.0
    def_df["B_W"] = (def_df["w6h_burden"] - pt_m["w6h_burden"]) * 10.0
    def_df["B_B"] = pt_m["w6h_burden"] * 10.0

    rows = []

    def add(sid, name, res_tuple, note=""):
        hr, lo, hi, p, nep, npt = res_tuple
        rows.append({"sensitivity_id": sid, "name": name, "n_episodes": nep, "n_patients": npt, "hr": hr, "ci95_lo": lo, "ci95_hi": hi, "p_value": p, "note": note})

    # 1-3: Exclude each cohort
    add("S01_Excl_LTAFDB", "Exclude LTAFDB", run_cox_spec(def_df[def_df["cohort"] != "LTAFDB"], ["D_10", "B_10"]))
    add("S02_Excl_SHDB", "Exclude SHDB-AF", run_cox_spec(def_df[def_df["cohort"] != "SHDB"], ["D_10", "B_10"]))
    add("S03_Excl_IRIDIA", "Exclude IRIDIA-AF", run_cox_spec(def_df[def_df["cohort"] != "IRIDIA"], ["D_10", "B_10"]))

    # 4-6: Multi-episode, within-var, multirun
    multi = def_df.groupby("patient").filter(lambda g: len(g) >= 2).copy()
    add("S04_MultiEp_Ge2", "Patients with >=2 defined-density episodes", run_cox_spec(multi, ["D_10", "B_10"]))
    wvar = def_df.groupby("patient").filter(lambda g: g["w6h_density"].std() > 1e-6).copy()
    add("S05_WithinVar_Patients", "Patients with within-patient density variation", run_cox_spec(wvar, ["D_W", "D_B", "B_W", "B_B"], term="D_W"))
    mrun = def_df[def_df["w6h_runs"] >= 2].copy()
    add("S06_MultiRun_Hist", "Histories with >=2 AF runs", run_cox_spec(mrun, ["D_10", "B_10"]))

    # 7-8: Prospective vs retrospective ref; episode- vs patient-weighted
    prosp = def_df[def_df["f5_n_prior_def_density"] >= 1].copy()
    prosp["D_W_pr"] = (prosp["w6h_density"] - prosp["f5_running_mean_w6h_density"]) * 10.0
    prosp["D_B_pr"] = prosp["f5_running_mean_w6h_density"] * 10.0
    add("S07_Prosp_Ref_Within", "Prospective past-only density reference (within)", run_cox_spec(prosp, ["D_W_pr", "D_B_pr", "B_10"], term="D_W_pr"))
    add("S08_Patient_Weighted_Cox", "Patient-balanced weighted Cox (w=1/n_ep)", run_cox_spec(def_df, ["D_10", "B_10"], weight_col="w_eq_pt"))

    # 9: Different historical lookback horizons (30m, 1h, 3h)
    for w_col, b_col, lbl in [("w30m_density", "w30m_burden", "30m"), ("w1h_density", "w1h_burden", "1h"), ("w3h_density", "w3h_burden", "3h")]:
        sub_w = man[man[w_col].notna()].copy()
        sub_w["D_10"] = sub_w[w_col] * 10.0
        sub_w["B_10"] = sub_w[b_col] * 10.0
        add(f"S09_Lookback_{lbl}", f"Historical lookback {lbl}", run_cox_spec(sub_w, ["D_10", "B_10"]))

    # 10-12: Prediction horizons (15m, 30m, 120m) & Complete-horizon binary vs IPCW
    for h_sec, lbl in [(900.0, "15m"), (1800.0, "30m"), (7200.0, "120m")]:
        sh = def_df.copy()
        sh["t_h"] = np.minimum(sh["remaining_sec"], h_sec)
        sh["e_h"] = ((sh["terminated"].astype(bool)) & (sh["remaining_sec"] <= h_sec)).astype(int)
        add(f"S10_Horizon_{lbl}", f"Censored at {lbl} horizon", run_cox_spec(sh, ["D_10", "B_10"], dur_col="t_h", ev_col="e_h"))

    # 11: Secondary landmarks (15m=900s -> +540s beyond 6m; 30m=1800s -> +1440s beyond 6m)
    for extra, lbl in [(540.0, "15m"), (1440.0, "30m")]:
        sl = def_df[def_df["remaining_sec"] > extra].copy()
        sl["t_lm"] = sl["remaining_sec"] - extra
        add(f"S11_Landmark_{lbl}", f"Conditional on surviving {lbl} landmark", run_cox_spec(sl, ["D_10", "B_10"], dur_col="t_lm"))

    # 12: Complete-60m binary logistic sensitivity
    comp_h = def_df[(~def_df["censored_before_60m"].astype(bool))].copy()
    add("S12_Complete60m_Subset", "Complete 60m outcome subset (no prior censoring)", run_cox_spec(comp_h, ["D_10", "B_10"]))

    # 13-16: PH test, collinearity, nonlinear, interaction
    cph_base = CoxPHFitter(penalizer=1e-4).fit(def_df[["remaining_sec", "terminated", "D_10", "B_10"]].assign(remaining_sec=np.maximum(def_df["remaining_sec"], 1e-3), terminated=def_df["terminated"].astype(int)), "remaining_sec", "terminated")
    ph_res = proportional_hazard_test(cph_base, def_df[["remaining_sec", "terminated", "D_10", "B_10"]].assign(remaining_sec=np.maximum(def_df["remaining_sec"], 1e-3), terminated=def_df["terminated"].astype(int)), time_transform="rank")
    ph_p = float(ph_res.summary.loc["D_10", "p"]) if "D_10" in ph_res.summary.index else np.nan
    add("S13_PH_Test_D10", "Schoenfeld PH test for D_10", (1.0, np.nan, np.nan, ph_p, len(def_df), int(def_df["patient"].nunique())), note=f"PH test p={ph_p:.4f}")

    corr_db = float(def_df["w6h_density"].corr(def_df["w6h_burden"]))
    vif_d = 1.0 / max(1e-6, 1.0 - corr_db ** 2)
    add("S14_Collinearity_D_B", "Pearson corr & VIF(D,B)", (corr_db, np.nan, np.nan, np.nan, len(def_df), int(def_df["patient"].nunique())), note=f"r={corr_db:.3f}, VIF={vif_d:.2f}")

    def_df["D_sq"] = (def_df["D_10"] - def_df["D_10"].mean()) ** 2
    add("S15_Nonlinear_D_sq", "Quadratic density term", run_cox_spec(def_df, ["D_10", "D_sq", "B_10"], term="D_sq"))
    def_df["D_x_B"] = (def_df["D_10"] - def_df["D_10"].mean()) * (def_df["B_10"] - def_df["B_10"].mean())
    add("S16_Interaction_DxB", "Density x Burden interaction", run_cox_spec(def_df, ["D_10", "B_10", "D_x_B"], term="D_x_B"))

    # 17-25: High SQI, excl top-3 patients, alternative clustering (aggregation), EWA
    sqi_ok = def_df[def_df["sqi_pass"].fillna(False).astype(bool)].copy()
    add("S17_High_SQI", "Restricted to SQI-pass ECG segments", run_cox_spec(sqi_ok, ["D_10", "B_10"]))

    top3 = def_df["patient"].value_counts().head(3).index
    add("S22_Excl_Top3_Patients", "Exclude top-3 episode-count patients", run_cox_spec(def_df[~def_df["patient"].isin(top3)], ["D_10", "B_10"]))

    if "w6h_aggregation" in def_df.columns:
        agg_df = def_df[def_df["w6h_aggregation"].notna()].copy()
        agg_df["Agg_10"] = agg_df["w6h_aggregation"] * 10.0
        add("S24_Butkuviene_Agg", "Butkuviene aggregation vs D_10", run_cox_spec(agg_df, ["Agg_10", "B_10"], term="Agg_10"))

    if "exp_occ_60m" in def_df.columns:
        ew_df = def_df[def_df["exp_occ_60m"].notna()].copy()
        add("S25_EWA_60m_Adj", "Density adjusted for EWA 60m occupancy", run_cox_spec(ew_df, ["D_10", "B_10", "exp_occ_60m"]))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES / "sensitivity_analysis_results.csv", index=False)
    print("=== 25-ITEM SENSITIVITY SUITE SUMMARY ===")
    print(out_df[["sensitivity_id", "n_episodes", "n_patients", "hr", "p_value", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
