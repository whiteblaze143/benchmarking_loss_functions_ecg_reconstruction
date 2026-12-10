#!/home/mithunmanivannan/.venv/bin/python3
"""
V2.1 P1: Identical-Support Recurrence Opportunity Analysis & Corrected
Row-Preserving Fixed-Grid 12h Analysis (with LOCO Ridge Prediction + Bootstrap CIs).
Outputs in experiments/density_af_transition_dynamics_v2_1/:
  - identical_support_opportunity_results.csv
  - fixed_grid_v2_1_provenance.csv
  - fixed_grid_v2_1_results.csv
  - fixed_grid_v2_1_loco_prediction.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
TD_DIR = ROOT / "experiments/density_af_transition_dynamics"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(ROOT / "experiments/density_af_measurement_audit_v1_1"))
from density_fast import exact_density
butk_mod = import_module("02_exact_butkuviene_aggregation")

SEED = 2027
N_BOOT = 1000


def clip_sum(clips, t0, t1):
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def run_identical_support_opportunity(ri: pd.DataFrame, exp_df: pd.DataFrame):
    print("--- Running P1 Identical-Support Recurrence Opportunity ---")
    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}

    # Intersection: active AF + defined 6h density + terminated + complete 6h landmark + complete 6h post-offset
    cand = exp_df[exp_df["active_af_at_landmark"] & exp_df["w6h_density"].notna() & exp_df["terminated"] & exp_df["complete_6h"]].copy()
    rows = []
    for _, r in cand.iterrows():
        coh, rec = r["cohort"], r["record"]
        t_off = float(r["offset_sec"])
        rec_end = float(rec_ends[(coh, rec)])
        g = ri_by_rec[(coh, rec)]
        af_c = list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
        unk_c = list(zip(g[g["rhythm"] == "unknown"]["start_sec"].values, g[g["rhythm"] == "unknown"]["end_sec"].values))
        t1_post = t_off + 21600.0
        unk_post = clip_sum(unk_c, t_off, min(t1_post, rec_end)) + max(0.0, t1_post - rec_end)
        if unk_post > 1e-6:
            continue
        a_post_60 = clip_sum(af_c, t_off, t_off + 3600.0) / 60.0
        a_post_360 = clip_sum(af_c, t_off, t_off + 21600.0) / 60.0
        y_r = float(r["future_recurrent_af_min_6h"])
        f_min = min(float(r["remaining_sec"]) / 60.0, 360.0)
        r_min = max(0.0, 360.0 - f_min)
        rows.append({
            "cohort": coh, "record": rec, "patient": r["patient"],
            "w6h_density": float(r["w6h_density"]), "w6h_burden": float(r["w6h_burden"]),
            "log_just_term_dur": float(np.log1p(r["dur_sec"])),
            "Y_R_min": y_r, "Y_R_pct": 100.0 * y_r / 360.0,
            "R_min": r_min,
            "A_post_60_min": a_post_60, "A_post_60_pct": 100.0 * a_post_60 / 60.0,
            "A_post_360_min": a_post_360, "A_post_360_pct": 100.0 * a_post_360 / 360.0,
            "prop_avail_af_pct": (100.0 * y_r / r_min) if r_min > 1e-6 else np.nan,
        })
    d = pd.DataFrame(rows).reset_index(drop=True)
    pt = d.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    d["D_W"] = (d["w6h_density"] - pt["w6h_density"]) * 10.0
    d["D_B"] = pt["w6h_density"] * 10.0
    d["B_W"] = (d["w6h_burden"] - pt["w6h_burden"]) * 10.0
    d["B_B"] = pt["w6h_burden"] * 10.0
    cd = pd.get_dummies(d["cohort"], drop_first=True, dtype=float)

    out_rows = []
    for y_col, scale in [
        ("Y_R_min", "min_in_6h_lm"), ("Y_R_pct", "pct_of_6h_lm"),
        ("R_min", "min_remaining_opp"),
        ("A_post_60_min", "min_in_60m_post"), ("A_post_60_pct", "pct_of_60m_post"),
        ("A_post_360_min", "min_in_360m_post"), ("A_post_360_pct", "pct_of_360m_post"),
        ("prop_avail_af_pct", "pct_of_positive_R_descriptive"),
    ]:
        sub = d.dropna(subset=[y_col]).copy()
        cd_s = pd.get_dummies(sub["cohort"], drop_first=True, dtype=float)
        for adj, ex in [("burden_only", []), ("plus_log_just_term_dur", ["log_just_term_dur"])]:
            X = pd.concat([pd.Series(1.0, index=sub.index), sub[["D_W", "D_B", "B_W", "B_B"] + ex], cd_s], axis=1).values
            fit = sm.OLS(sub[y_col].values, X).fit(cov_type="cluster", cov_kwds={"groups": sub["patient"].values})
            out_rows.append({
                "outcome": y_col, "scale": scale, "adjustment": adj,
                "n_ep": len(sub), "n_pt": int(sub["patient"].nunique()), "mean_outcome": float(sub[y_col].mean()),
                "beta_D_W": float(fit.params[1]), "se_W": float(fit.bse[1]), "p_W": float(fit.pvalues[1]),
                "beta_D_B": float(fit.params[2]), "se_B": float(fit.bse[2]), "p_B": float(fit.pvalues[2]),
            })
    pd.DataFrame(out_rows).to_csv(OUT_DIR / "identical_support_opportunity_results.csv", index=False)
    print(f"Identical support N={len(d)} ({d['patient'].nunique()} pts):")
    print(pd.DataFrame(out_rows)[["outcome", "adjustment", "n_ep", "beta_D_W", "p_W", "beta_D_B", "p_B"]].to_string(index=False))


def run_corrected_fixed_grid(ri: pd.DataFrame, runs_g0: pd.DataFrame, bs: pd.DataFrame):
    print("\n--- Running P1 Row-Preserving Fixed-Grid 12h & LOCO Ridge ---")
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}
    v20_fg = pd.read_parquet(TD_DIR / "fixed_grid_12h_manifest.parquet")

    rec_rows = []
    for _, br in bs.sort_values(["cohort", "patient", "record"]).iterrows():
        coh, rec, pt = br["cohort"], br["record"], f"{br['cohort']}:{br['patient']}"
        g = ri_by_rec[(coh, rec)]
        rec_end = float(g["end_sec"].max())
        if rec_end < 43200.0 - 1e-6:
            continue
        unk = list(zip(g[g["rhythm"] == "unknown"]["start_sec"].values, g[g["rhythm"] == "unknown"]["end_sec"].values))
        t0_found = None
        for _, iv in g[g["rhythm"] != "unknown"].iterrows():
            t0 = float(iv["start_sec"])
            if t0 + 43200.0 > rec_end + 1e-6:
                break
            if clip_sum(unk, t0, t0 + 43200.0) <= 1e-6:
                t0_found = t0
                break
        if t0_found is None:
            continue

        t_mid, t_end = t0_found + 21600.0, t0_found + 43200.0
        af_all = list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
        clips_pre = [(max(a, t0_found) - t0_found, min(b, t_mid) - t0_found) for a, b in af_all if b > t0_found and a < t_mid]
        clips_pre = [(a, b) for a, b in clips_pre if b > a]
        b_pre = sum(b - a for a, b in clips_pre) / 21600.0
        dens_pre = exact_density(clips_pre, 21600.0) if (0.0 < b_pre < 1.0 - 1e-12) else np.nan
        agg_pre = butk_mod.butkuviene_time_aggregation(clips_pre, 21600.0, n_grid=201) if (0.0 < b_pre < 1.0 - 1e-12) else np.nan

        clips_fut = [(max(a, t_mid) - t_mid, min(b, t_end) - t_mid) for a, b in af_all if b > t_mid and a < t_end]
        clips_fut = [(a, b) for a, b in clips_fut if b > a]
        af_fut_min = sum(b - a for a, b in clips_fut) / 60.0
        longest_fut_min = max((b - a for a, b in clips_fut), default=0.0) / 60.0

        rec_rows.append({
            "cohort": coh, "record": rec, "patient": pt, "t0_sec": t0_found,
            "t_mid_sec": t_mid, "t_end_sec": t_end,
            "pre_burden": b_pre, "pre_zero": float(b_pre <= 1e-12), "pre_cont": float(b_pre >= 1.0 - 1e-12),
            "pre_density": dens_pre, "pre_aggregation": agg_pre,
            "pre_log_runs": float(np.log1p(len(clips_pre))),
            "pre_longest_min": max((b - a for a, b in clips_pre), default=0.0) / 60.0,
            "pre_last_dur_min": (clips_pre[-1][1] - clips_pre[-1][0]) / 60.0 if clips_pre else 0.0,
            "fut_af_min": af_fut_min, "fut_longest_min": longest_fut_min,
        })

    # ROW-PRESERVING SELECTION (no groupby().first() column mixing!)
    fg_df = pd.DataFrame(rec_rows).sort_values(["patient", "record", "t0_sec"]).drop_duplicates(subset=["patient"], keep="first").reset_index(drop=True)

    # Provenance audit vs V2.0
    v20_map = v20_fg.set_index("patient")[["record", "pre_density", "fut_af_min"]].to_dict("index")
    prov_rows = []
    n_changed = 0
    for _, r in fg_df.iterrows():
        old = v20_map.get(r["patient"], {})
        d_new = r["pre_density"]
        d_old = old.get("pre_density", np.nan)
        changed = (r["record"] != old.get("record")) or (pd.isna(d_new) != pd.isna(d_old)) or (np.isfinite(d_new) and np.isfinite(d_old) and abs(d_new - d_old) > 1e-9)
        if changed:
            n_changed += 1
        prov_rows.append({
            "patient": r["patient"], "cohort": r["cohort"], "selected_record": r["record"],
            "t0_sec": r["t0_sec"], "t_mid_sec": r["t_mid_sec"], "t_end_sec": r["t_end_sec"],
            "pre_density_missing": bool(pd.isna(d_new)), "changed_vs_v2_0": changed,
        })
    pd.DataFrame(prov_rows).to_csv(OUT_DIR / "fixed_grid_v2_1_provenance.csv", index=False)
    print(f"Row-preserving P7: {len(fg_df)} patients ({fg_df['pre_density'].notna().sum()} defined density); rows changed vs V2.0 = {n_changed}")

    # Recompute OLS regressions
    fg_def = fg_df[fg_df["pre_density"].notna()].copy().reset_index(drop=True)
    res_rows = []
    for pop_lbl, d_sub, use_ind in [("defined_density_only", fg_def, False), ("all_with_state_indicators", fg_df, True)]:
        d_sub = d_sub.copy()
        d_sub["dens_10"] = d_sub["pre_density"].fillna(0.0) * 10.0
        d_sub["agg_10"] = d_sub["pre_aggregation"].fillna(0.0) * 10.0
        d_sub["burd_10"] = d_sub["pre_burden"] * 10.0
        cd = pd.get_dummies(d_sub["cohort"], drop_first=True, dtype=float)
        base_ind = ["pre_zero", "pre_cont"] if use_ind else []
        models = {
            "G0_Cohort": base_ind,
            "G1_Plus_Burden": base_ind + ["burd_10"],
            "G2_Plus_ConvHist": base_ind + ["burd_10", "pre_log_runs", "pre_longest_min", "pre_last_dur_min"],
            "G3_Plus_CharitosDens": base_ind + ["burd_10", "pre_log_runs", "pre_longest_min", "pre_last_dur_min", "dens_10"],
            "G4_Plus_ButkuvieneAgg": base_ind + ["burd_10", "pre_log_runs", "pre_longest_min", "pre_last_dur_min", "agg_10"],
        }
        for y_c in ["fut_af_min", "fut_longest_min"]:
            for m_nm, cols in models.items():
                X = pd.concat([pd.Series(1.0, index=d_sub.index), d_sub[cols], cd], axis=1).values
                fit = sm.OLS(d_sub[y_c].values, X).fit(cov_type="HC3")
                key_var = "dens_10" if "Charitos" in m_nm else ("agg_10" if "Butkuviene" in m_nm else ("burd_10" if "G1" in m_nm else None))
                idx_v = (1 + cols.index(key_var)) if key_var else None
                res_rows.append({
                    "population": pop_lbl, "outcome": y_c, "model": m_nm, "n_patients": len(d_sub),
                    "r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj),
                    "key_coef": float(fit.params[idx_v]) if idx_v else np.nan,
                    "key_se": float(fit.bse[idx_v]) if idx_v else np.nan,
                    "key_p": float(fit.pvalues[idx_v]) if idx_v else np.nan,
                })
    pd.DataFrame(res_rows).to_csv(OUT_DIR / "fixed_grid_v2_1_results.csv", index=False)

    # LOCO Ridge Prediction on corrected fixed-grid (all 326 independent patients + 130 defined density)
    d_p = fg_df.copy()
    d_p["pre_density_fill"] = np.where(d_p["pre_zero"] == 1, 0.0, np.where(d_p["pre_cont"] == 1, 1.0, d_p["pre_density"]))
    d_p["pre_agg_fill"] = np.where(d_p["pre_zero"] == 1, 0.0, np.where(d_p["pre_cont"] == 1, 0.0, d_p["pre_aggregation"]))
    cohs = sorted(d_p["cohort"].unique())
    y = d_p["fut_af_min"].to_numpy(float)
    pred_specs = {
        "1_Burden_CarryForward": None,
        "2_Burden_Plus_Indicators": ["pre_burden", "pre_zero", "pre_cont"],
        "3_Conv_History": ["pre_burden", "pre_zero", "pre_cont", "pre_log_runs", "pre_longest_min", "pre_last_dur_min"],
        "4_Conv_Plus_Charitos": ["pre_burden", "pre_zero", "pre_cont", "pre_log_runs", "pre_longest_min", "pre_last_dur_min", "pre_density_fill"],
        "5_Conv_Plus_Butkuviene": ["pre_burden", "pre_zero", "pre_cont", "pre_log_runs", "pre_longest_min", "pre_last_dur_min", "pre_agg_fill"],
    }
    preds = {k: np.zeros(len(d_p)) for k in pred_specs}
    for c in cohs:
        tr, te = (d_p["cohort"] != c).values, (d_p["cohort"] == c).values
        preds["1_Burden_CarryForward"][te] = d_p.loc[te, "pre_burden"].values * 360.0
        for mnm, cols in pred_specs.items():
            if cols is None:
                continue
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            Xtr = sc.fit_transform(imp.fit_transform(d_p.loc[tr, cols]))
            Xte = sc.transform(imp.transform(d_p.loc[te, cols]))
            reg = Ridge(alpha=10.0).fit(Xtr, y[tr])
            preds[mnm][te] = np.clip(reg.predict(Xte), 0.0, 360.0)

    rng = np.random.default_rng(SEED)
    pts_by_c = {c: np.where(d_p["cohort"].values == c)[0] for c in cohs}
    loco_rows = []
    base_err = np.abs(y - preds["3_Conv_History"])
    for mnm, p in preds.items():
        err = np.abs(y - p)
        maes = [float(np.mean(err[d_p["cohort"].values == c])) for c in cohs]
        rmses = [float(np.sqrt(mean_squared_error(y[d_p["cohort"].values == c], p[d_p["cohort"].values == c]))) for c in cohs]
        # Paired bootstrap vs 3_Conv_History
        d_b = []
        for _ in range(N_BOOT):
            cm = [np.mean((err - base_err)[rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True)]) for c in cohs]
            d_b.append(np.mean(cm))
        loco_rows.append({
            "model": mnm, "n_patients": len(d_p), "loco_macro_mae": float(np.mean(maes)),
            "loco_macro_rmse": float(np.mean(rmses)),
            "delta_mae_vs_conv": float(np.mean(maes) - np.mean([float(np.mean(base_err[d_p["cohort"].values == c])) for c in cohs])),
            "ci95_delta_mae_lo": float(np.percentile(d_b, 2.5)), "ci95_delta_mae_hi": float(np.percentile(d_b, 97.5)),
        })
    pd.DataFrame(loco_rows).to_csv(OUT_DIR / "fixed_grid_v2_1_loco_prediction.csv", index=False)
    print("Fixed-grid LOCO prediction (326 independent patients):")
    print(pd.DataFrame(loco_rows).to_string(index=False))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    bs = pd.read_parquet(FROZEN / "stage1/beat_summary.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    run_identical_support_opportunity(ri, exp_df)
    run_corrected_fixed_grid(ri, runs_g0, bs)


if __name__ == "__main__":
    main()
