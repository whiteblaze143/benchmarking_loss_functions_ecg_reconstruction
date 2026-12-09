#!/home/mithunmanivannan/.venv/bin/python3
"""
Stage B: Contextual Within-Between Associations & Decomposition on 6h Future AF Exposure,
Bounded-Outcome Fractional Logit Sensitivity, Butkuviene Aggregation Comparator,
and Cohort/Definition Sensitivities.
Outputs in experiments/density_af_clinical_endpoints/:
  - future_af_exposure_associations.csv
  - clinical_endpoint_cohort_sensitivity.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
OUT_DIR = ROOT / "experiments/density_af_clinical_endpoints"
sys.path.insert(0, str(ROOT / "experiments/density_af_measurement_audit_v1_1"))
butk_mod = import_module("02_exact_butkuviene_aggregation")

SEED = 2027
N_BOOT = 1000


def fit_contextual_ols_clustered(df: pd.DataFrame, y_col: str, dens_col: str = "w6h_density",
                                 burd_col: str = "w6h_burden", extra_cols: list[str] | None = None,
                                 do_boot: bool = False):
    req = [y_col, dens_col, burd_col, "patient", "cohort"] + (extra_cols or [])
    d = df.dropna(subset=req).copy().reset_index(drop=True)
    if len(d) < 30 or d["patient"].nunique() < 10:
        return {"n_ep": len(d), "n_pt": int(d["patient"].nunique()), "beta_w": np.nan, "se_w": np.nan, "p_w": np.nan,
                "beta_b": np.nan, "se_b": np.nan, "p_b": np.nan, "p_diff": np.nan, "r2": np.nan}

    pt = d.groupby("patient")[[dens_col, burd_col]].transform("mean")
    d["d_W"] = (d[dens_col] - pt[dens_col]) * 10.0
    d["d_B"] = pt[dens_col] * 10.0
    d["b_W"] = (d[burd_col] - pt[burd_col]) * 10.0
    d["b_B"] = pt[burd_col] * 10.0
    coh_d = pd.get_dummies(d["cohort"], drop_first=True, dtype=float)
    X_df = pd.concat([pd.Series(1.0, index=d.index, name="const"), d[["d_W", "d_B", "b_W", "b_B"]], coh_d], axis=1)
    if extra_cols:
        X_df = pd.concat([X_df, d[extra_cols].astype(float)], axis=1)

    res = sm.OLS(d[y_col].values, X_df.values).fit(cov_type="cluster", cov_kwds={"groups": d["patient"].values})
    bw, bb = float(res.params[1]), float(res.params[2])
    se_w, se_b = float(res.bse[1]), float(res.bse[2])
    cov = res.cov_params()
    vd = cov[1, 1] + cov[2, 2] - 2 * cov[1, 2]
    p_diff = float(2 * norm.sf(abs((bw - bb) / np.sqrt(vd)))) if vd > 0 else np.nan

    out = {
        "n_ep": len(d), "n_pt": int(d["patient"].nunique()),
        "beta_w": bw, "se_w": se_w, "ci_w_lo": bw - 1.96 * se_w, "ci_w_hi": bw + 1.96 * se_w,
        "p_w": float(res.pvalues[1]),
        "beta_b": bb, "se_b": se_b, "ci_b_lo": bb - 1.96 * se_b, "ci_b_hi": bb + 1.96 * se_b,
        "p_b": float(res.pvalues[2]),
        "p_diff": p_diff, "r2": float(res.rsquared),
    }
    if do_boot:
        pts = d["patient"].unique()
        pt_idx = {p: np.where(d["patient"].values == p)[0] for p in pts}
        rng = np.random.default_rng(SEED)
        bw_list, bb_list = [], []
        for _ in range(N_BOOT):
            b_pts = rng.choice(pts, size=len(pts), replace=True)
            bi = np.concatenate([pt_idx[p] for p in b_pts])
            pids = np.concatenate([np.full(len(pt_idx[p]), k) for k, p in enumerate(b_pts)])
            db = d.iloc[bi].copy()
            db["b_pt"] = pids
            pt_b = db.groupby("b_pt")[[dens_col, burd_col]].transform("mean")
            Xb = np.column_stack([
                np.ones(len(db)),
                (db[dens_col] - pt_b[dens_col]) * 10.0, pt_b[dens_col] * 10.0,
                (db[burd_col] - pt_b[burd_col]) * 10.0, pt_b[burd_col] * 10.0,
                pd.get_dummies(db["cohort"], drop_first=True, dtype=float).reindex(columns=coh_d.columns, fill_value=0.0).values,
            ])
            if extra_cols:
                Xb = np.hstack([Xb, db[extra_cols].astype(float).values])
            try:
                p_b = np.linalg.lstsq(Xb, db[y_col].values, rcond=None)[0]
                bw_list.append(p_b[1])
                bb_list.append(p_b[2])
            except Exception:
                pass
        out["boot_w_lo"] = float(np.percentile(bw_list, 2.5))
        out["boot_w_hi"] = float(np.percentile(bw_list, 97.5))
        out["boot_b_lo"] = float(np.percentile(bb_list, 2.5))
        out["boot_b_hi"] = float(np.percentile(bb_list, 97.5))
    return out


def main():
    exp_df = pd.read_parquet(OUT_DIR / "future_af_exposure_manifest.parquet")
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    # Primary active-AF + complete 6h follow-up population
    c6 = exp_df[exp_df["active_af_at_landmark"] & exp_df["complete_6h"]].copy().reset_index(drop=True)
    c6_def = c6[c6["w6h_density"].notna()].copy().reset_index(drop=True)

    # Compute Butkuviene continuous-time aggregation on c6_def for M4 comparator
    rec_af = {(c, r): list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
              for (c, r), g in ri.groupby(["cohort", "record"], sort=False)}
    butk_vals = []
    for _, r in c6_def.iterrows():
        ws, we = float(r["onset_sec"]) - 21600.0, float(r["onset_sec"])
        clips = [(max(a, ws) - ws, min(b, we) - ws) for a, b in rec_af[(r["cohort"], r["record"])] if b > ws and a < we]
        clips = [(a, b) for a, b in clips if b > a]
        butk_vals.append(butk_mod.butkuviene_time_aggregation(clips, 21600.0, n_grid=301))
    c6_def["butkuviene_agg"] = butk_vals

    # =========================================================================
    # 1. Model Ladder (M0-M4) & Decomposition (Index Rem vs Recurrent vs Total)
    # =========================================================================
    assoc_rows = []
    # M1-M3 on total, index_rem, recurrent
    for y_col in ["future_af_min_6h", "future_index_rem_min_6h", "future_recurrent_af_min_6h"]:
        r_m1 = fit_contextual_ols_clustered(c6_def, y_col, do_boot=(y_col == "future_af_min_6h"))
        assoc_rows.append({"model": "M1_Burden_Adjusted", "outcome": y_col, "exposure": "w6h_density", **r_m1})
        r_m3 = fit_contextual_ols_clustered(c6_def, y_col, extra_cols=["w6h_log_runs", "w6h_log_recency", "log_exact_last_dur"], do_boot=(y_col == "future_af_min_6h"))
        assoc_rows.append({"model": "M3_ConvHistory_Adjusted", "outcome": y_col, "exposure": "w6h_density", **r_m3})

    # M4: Butkuviene aggregation comparator
    r_m4 = fit_contextual_ols_clustered(c6_def, "future_af_min_6h", dens_col="butkuviene_agg",
                                        extra_cols=["w6h_log_runs", "w6h_log_recency", "log_exact_last_dur"])
    assoc_rows.append({"model": "M4_Butkuviene_Agg_ConvAdj", "outcome": "future_af_min_6h", "exposure": "butkuviene_agg", **r_m4})

    # Bounded-outcome Fractional Logit sensitivity on future_burden_lower_6h
    d_fl = c6_def.copy()
    pt = d_fl.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    X_fl = pd.concat([
        pd.Series(1.0, index=d_fl.index),
        (d_fl["w6h_density"] - pt["w6h_density"]) * 10.0, pt["w6h_density"] * 10.0,
        (d_fl["w6h_burden"] - pt["w6h_burden"]) * 10.0, pt["w6h_burden"] * 10.0,
        pd.get_dummies(d_fl["cohort"], drop_first=True, dtype=float),
    ], axis=1)
    fl_res = sm.GLM(d_fl["future_burden_lower_6h"].values, X_fl.values, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d_fl["patient"].values}
    )
    assoc_rows.append({
        "model": "Fractional_Logit_Sensitivity", "outcome": "future_burden_6h (log-odds)", "exposure": "w6h_density",
        "n_ep": len(d_fl), "n_pt": int(d_fl["patient"].nunique()),
        "beta_w": float(fl_res.params[1]), "se_w": float(fl_res.bse[1]), "p_w": float(fl_res.pvalues[1]),
        "beta_b": float(fl_res.params[2]), "se_b": float(fl_res.bse[2]), "p_b": float(fl_res.pvalues[2]),
    })

    assoc_df = pd.DataFrame(assoc_rows)
    assoc_df.to_csv(OUT_DIR / "future_af_exposure_associations.csv", index=False)
    print("=== FUTURE 6h AF EXPOSURE ASSOCIATIONS (delta minutes per +0.10 density) ===")
    print(assoc_df[["model", "outcome", "n_ep", "n_pt", "beta_w", "p_w", "beta_b", "p_b", "p_diff", "r2"]].to_string(index=False))

    # =========================================================================
    # 2. Cohort, Horizon, Non-Overlapping, and Secondary Outcome Sensitivities
    # =========================================================================
    sens_rows = []
    # Non-overlapping 6h windows
    nonov_idx = []
    for (_, _), g in c6_def.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        last_end = -1.0
        for i_r, rr in gs.iterrows():
            tL = float(rr["onset_sec"]) + 360.0
            if tL >= last_end - 1e-6:
                nonov_idx.append(i_r)
                last_end = tL + 21600.0

    act = exp_df[exp_df["active_af_at_landmark"]].copy()
    for s_name, df_s, y_c in [
        ("Primary_DefinedDens_6h", c6_def, "future_af_min_6h"),
        ("All_Complete6h_DensityFill", c6, "future_af_min_6h"),
        ("Multirun_ge2_6h", c6_def[c6_def["w6h_runs"] >= 2], "future_af_min_6h"),
        ("Harmonized_Runs_6h", c6_def, "harmonized_future_af_min_6h"),
        ("NonOverlapping_6h_Windows", c6_def.loc[nonov_idx], "future_af_min_6h"),
        ("LTAFDB_Only_6h", c6_def[c6_def["cohort"] == "LTAFDB"], "future_af_min_6h"),
        ("EXCL_LTAFDB_6h", c6_def[c6_def["cohort"] != "LTAFDB"], "future_af_min_6h"),
        ("Horizon_1h", act[act["complete_1h"] & act["w6h_density"].notna()], "future_af_min_1h"),
        ("Horizon_3h", act[act["complete_3h"] & act["w6h_density"].notna()], "future_af_min_3h"),
        ("Horizon_12h", act[act["complete_12h"] & act["w6h_density"].notna()], "future_af_min_12h"),
        ("Secondary_Prolonged_gt1h_bin", c6_def, "prolonged_any_gt1h_in_6h"),
        ("Secondary_LandmarkRecov_60m_bin", c6_def, "landmark_recovery_60m_in_6h"),
    ]:
        df_s = df_s.copy()
        df_s[y_c] = df_s[y_c].astype(float)
        d_col = "w6h_density_fill" if "DensityFill" in s_name else "w6h_density"
        r_s = fit_contextual_ols_clustered(df_s, y_c, dens_col=d_col)
        sens_rows.append({"sensitivity": s_name, "outcome": y_c, **r_s})

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "clinical_endpoint_cohort_sensitivity.csv", index=False)
    print("\n=== COHORT & DEFINITION SENSITIVITIES ===")
    print(sens_df[["sensitivity", "n_ep", "n_pt", "beta_w", "p_w", "beta_b", "p_b", "p_diff"]].to_string(index=False))


if __name__ == "__main__":
    main()
