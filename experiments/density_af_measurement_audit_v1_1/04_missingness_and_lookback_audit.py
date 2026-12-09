#!/home/mithunmanivannan/.venv/bin/python3
"""
V1.1 P1: Genuine Missingness Eligibility Reconciliation (from all 800 >6m runs_g0)
and Identical-Target Lookback Sensitivity (30m, 1h, 3h, 6h, 12h on Native,
12h-Supported, and All-5-Defined Populations + Paired Patient-Bootstrap Contrasts).
Outputs in experiments/density_af_measurement_audit_v1_1/:
  - missingness_eligibility_reconciliation.csv
  - identical_target_lookback_sensitivity.csv
"""
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit_v1_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density

SEED = 2027
N_BOOT = 1000


def fit_mundlak_cox(df: pd.DataFrame, dens_col: str, burd_col: str, time_col: str = "rem_sec",
                    event_col: str = "terminated", extra_cols: list[str] | None = None):
    cols = [time_col, event_col, dens_col, burd_col] + (extra_cols or [])
    d = df.dropna(subset=cols).copy()
    d = d[d[time_col] > 0].copy()
    if len(d) < 30 or d[event_col].sum() < 10 or d["patient"].nunique() < 10:
        return {"n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d[event_col].sum()) if len(d) else 0,
                "hr_within": np.nan, "ci_w_lo": np.nan, "ci_w_hi": np.nan, "p_within": np.nan,
                "hr_between": np.nan, "ci_b_lo": np.nan, "ci_b_hi": np.nan, "p_between": np.nan, "p_diff": np.nan}
    pt = d.groupby("patient")[[dens_col, burd_col]].transform("mean")
    d["d_W"] = (d[dens_col] - pt[dens_col]) * 10.0
    d["d_B"] = pt[dens_col] * 10.0
    d["b_W"] = (d[burd_col] - pt[burd_col]) * 10.0
    d["b_B"] = pt[burd_col] * 10.0
    if d["d_W"].std() < 1e-8 or d["d_B"].std() < 1e-8:
        return {"n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d[event_col].sum()),
                "hr_within": np.nan, "ci_w_lo": np.nan, "ci_w_hi": np.nan, "p_within": np.nan,
                "hr_between": np.nan, "ci_b_lo": np.nan, "ci_b_hi": np.nan, "p_between": np.nan, "p_diff": np.nan}
    X_list = [d[["d_W", "d_B", "b_W", "b_B"]].values]
    if extra_cols:
        X_list.append(d[extra_cols].values)
    X = np.hstack(X_list)
    try:
        mod = PHReg(d[time_col].values, X, status=d[event_col].astype(int).values, strata=d["cohort"].values, ties="efron")
        res = mod.fit(groups=d["patient"].values)
        b, cov = res.params, res.cov_params()
        se_w, se_b = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        vd = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        return {
            "n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d[event_col].sum()),
            "hr_within": float(np.exp(b[0])), "ci_w_lo": float(np.exp(b[0] - 1.96 * se_w)), "ci_w_hi": float(np.exp(b[0] + 1.96 * se_w)),
            "p_within": float(2 * norm.sf(abs(b[0] / se_w))) if se_w > 0 else np.nan,
            "hr_between": float(np.exp(b[1])), "ci_b_lo": float(np.exp(b[1] - 1.96 * se_b)), "ci_b_hi": float(np.exp(b[1] + 1.96 * se_b)),
            "p_between": float(2 * norm.sf(abs(b[1] / se_b))) if se_b > 0 else np.nan,
            "p_diff": float(2 * norm.sf(abs((b[0] - b[1]) / np.sqrt(vd)))) if vd > 0 else np.nan,
        }
    except Exception:
        return {"n_ep": len(d), "n_pt": int(d["patient"].nunique()), "n_ev": int(d[event_col].sum()),
                "hr_within": np.nan, "ci_w_lo": np.nan, "ci_w_hi": np.nan, "p_within": np.nan,
                "hr_between": np.nan, "ci_b_lo": np.nan, "ci_b_hi": np.nan, "p_between": np.nan, "p_diff": np.nan}


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")

    # Unrestricted canonical known-onset >6m runs (800 episodes)
    k6 = runs_g0[(~runs_g0["boundary_censored_start"]) & (runs_g0["dur_sec"] > 360.0)].copy().reset_index(drop=True)
    k6["patient"] = k6["cohort"] + ":" + k6["patient"]
    k6["rem_sec"] = k6["dur_sec"] - 360.0
    k6["terminated"] = (~k6["boundary_censored_end"]).astype(int)
    print(f"Unrestricted canonical >6m known-onset runs_g0: {len(k6)} episodes, {k6['patient'].nunique()} patients")

    # Index AF and UNKNOWN clips per (cohort, record)
    rec_clips = {}
    for (coh, rec), g in ri.groupby(["cohort", "record"], sort=False):
        af = g[g["rhythm"] == "AF"]
        unk = g[g["rhythm"] == "unknown"]
        rec_clips[(coh, rec)] = {
            "af": list(zip(af["start_sec"].values, af["end_sec"].values)),
            "unk": list(zip(unk["start_sec"].values, unk["end_sec"].values)),
        }

    def compute_window_stats(row, L_sec: float):
        ep_s = float(row["onset_sec"])
        ws = ep_s - L_sec
        rc = rec_clips[(row["cohort"], row["record"])]
        # Pre-recording time [ws, 0) is also unknown!
        pre_rec_unk = max(0.0, -ws)
        ws_rec = max(0.0, ws)
        unk_in_rec = sum(min(ue, ep_s) - max(us, ws_rec) for us, ue in rc["unk"] if ue > ws_rec and us < ep_s)
        unk_sec = pre_rec_unk + unk_in_rec
        known_sec = max(0.0, L_sec - unk_sec)
        clips = [(max(a, ws_rec) - ws, min(b, ep_s) - ws) for a, b in rc["af"] if b > ws_rec and a < ep_s]
        clips = [(a, b) for a, b in clips if b > a]
        af_sec = sum(b - a for a, b in clips)
        nonaf_sec = max(0.0, known_sec - af_sec)
        cov = known_sec / L_sec
        obs_burden = af_sec / known_sec if known_sec > 0 else np.nan
        b_lower = af_sec / L_sec
        b_upper = (af_sec + unk_sec) / L_sec
        # Density: defined on full window when 0 < b_lower < 1 (unknown treated as unoccupied if cov < 1)
        dens = exact_density(clips, L_sec) if (0.0 < b_lower < 1.0 - 1e-12) else np.nan
        longest_share = (max((b - a for a, b in clips), default=0.0) / af_sec) if af_sec > 0 else 0.0
        last_end = max((b for _, b in clips), default=np.nan)
        recency = (L_sec - last_end) if not np.isnan(last_end) else L_sec
        return {
            "cov": cov, "known_af_sec": af_sec, "known_nonaf_sec": nonaf_sec, "unknown_sec": unk_sec,
            "obs_burden": obs_burden, "b_lower": b_lower, "b_upper": b_upper, "density": dens,
            "log_runs": float(np.log1p(len(clips))), "longest_share": longest_share,
            "log_recency": float(np.log1p(recency)), "log_prev_gap": float(np.log1p(max(0.0, row["prev_gap_sec"]))),
        }

    # =========================================================================
    # 1. Genuine Missingness Eligibility Reconciliation (6h lookback on all 800)
    # =========================================================================
    print("\n--- Running Genuine Missingness Eligibility Reconciliation ---")
    w6_stats = pd.DataFrame([compute_window_stats(r, 21600.0) for _, r in k6.iterrows()])
    k6_w6 = pd.concat([k6, w6_stats], axis=1)

    miss_rows = []
    base_100_n = int(((k6_w6["cov"] >= 1.0 - 1e-9) & k6_w6["density"].notna()).sum())
    for scope_name, scope_mask in [
        ("onset_ge_6h_only", k6_w6["onset_sec"] >= 21600.0 - 1e-9),
        ("all_800_gt6m_runs", np.ones(len(k6_w6), dtype=bool)),
    ]:
        for cov_req in [1.00, 0.95, 0.90]:
            sub = k6_w6[scope_mask & (k6_w6["cov"] >= cov_req - 1e-9) & k6_w6["density"].notna()].copy()
            cox_obs = fit_mundlak_cox(sub, "density", "obs_burden")
            cox_low = fit_mundlak_cox(sub, "density", "b_lower")
            miss_rows.append({
                "scope": scope_name, "coverage_req": cov_req,
                "n_episodes_def_dens": len(sub), "n_newly_included_vs_100pct": len(sub) - base_100_n,
                "n_patients": int(sub["patient"].nunique()),
                "mean_unknown_sec": float(sub["unknown_sec"].mean()),
                "mean_obs_burden": float(sub["obs_burden"].mean()),
                "mean_b_lower": float(sub["b_lower"].mean()),
                "mean_b_upper": float(sub["b_upper"].mean()),
                "hr_within_obs_burd": cox_obs["hr_within"], "p_within_obs_burd": cox_obs["p_within"],
                "hr_between_obs_burd": cox_obs["hr_between"], "p_between_obs_burd": cox_obs["p_between"],
                "hr_within_lower_burd": cox_low["hr_within"], "p_within_lower_burd": cox_low["p_within"],
                "hr_between_lower_burd": cox_low["hr_between"], "p_between_lower_burd": cox_low["p_between"],
            })
            print(f"{scope_name:18s} cov>={int(cov_req*100):3d}% | n={len(sub):3d} (+{len(sub)-base_100_n:3d}) | "
                  f"mean_unk={sub['unknown_sec'].mean():5.1f}s | HR_W(obs)={cox_obs['hr_within']:.3f} (p={cox_obs['p_within']:.4f}) | "
                  f"HR_B(obs)={cox_obs['hr_between']:.3f} (p={cox_obs['p_between']:.4f})")
    pd.DataFrame(miss_rows).to_csv(OUT_DIR / "missingness_eligibility_reconciliation.csv", index=False)

    # =========================================================================
    # 2. Identical-Target Lookback Sensitivity (0.5h, 1h, 3h, 6h, 12h)
    # =========================================================================
    print("\n--- Running Identical-Target Lookback Sensitivity ---")
    lookbacks = [(0.5, "30m"), (1.0, "1h"), (3.0, "3h"), (6.0, "6h"), (12.0, "12h")]
    lb_tables = {}
    for L_h, lbl in lookbacks:
        st = pd.DataFrame([compute_window_stats(r, L_h * 3600.0) for _, r in k6.iterrows()])
        df_l = pd.concat([k6[["cohort", "record", "patient", "run_id", "onset_sec", "rem_sec", "terminated"]], st], axis=1)
        lb_tables[lbl] = df_l

    # Identify Population B (12h full coverage) and Population C (defined density in ALL 5 windows)
    mask_12h_cov = lb_tables["12h"]["cov"] >= 1.0 - 1e-9
    mask_all5_def = mask_12h_cov.copy()
    for _, lbl in lookbacks:
        mask_all5_def = mask_all5_def & (lb_tables[lbl]["cov"] >= 1.0 - 1e-9) & lb_tables[lbl]["density"].notna()
    print(f"Pop B (12h full coverage): {int(mask_12h_cov.sum())} episodes | Pop C (defined density in all 5 windows): {int(mask_all5_def.sum())} episodes ({k6.loc[mask_all5_def, 'patient'].nunique()} pts)")

    lb_rows = []
    for pop_name, pop_mask in [
        ("A_native_eligible", None),
        ("B_identical_12h_supported", mask_12h_cov),
        ("C_identical_all5_defined", mask_all5_def),
    ]:
        for _, lbl in lookbacks:
            df_l = lb_tables[lbl]
            m = (df_l["cov"] >= 1.0 - 1e-9) & df_l["density"].notna()
            if pop_mask is not None:
                m = m & pop_mask
            sub = df_l[m].copy()
            c_all = fit_mundlak_cox(sub, "density", "obs_burden")
            c_adj = fit_mundlak_cox(sub, "density", "obs_burden", extra_cols=["log_runs", "longest_share", "log_recency", "log_prev_gap"])
            c_ltaf = fit_mundlak_cox(sub[sub["cohort"] == "LTAFDB"], "density", "obs_burden")
            c_nonltaf = fit_mundlak_cox(sub[sub["cohort"] != "LTAFDB"], "density", "obs_burden")
            lb_rows.append({
                "population": pop_name, "lookback": lbl,
                "n_episodes": c_all["n_ep"], "n_patients": c_all["n_pt"], "n_events": c_all["n_ev"],
                "hr_within": c_all["hr_within"], "ci_w_lo": c_all["ci_w_lo"], "ci_w_hi": c_all["ci_w_hi"], "p_within": c_all["p_within"],
                "hr_between": c_all["hr_between"], "ci_b_lo": c_all["ci_b_lo"], "ci_b_hi": c_all["ci_b_hi"], "p_between": c_all["p_between"],
                "p_diff": c_all["p_diff"],
                "hr_within_conv_adj": c_adj["hr_within"], "p_within_conv_adj": c_adj["p_within"],
                "hr_between_conv_adj": c_adj["hr_between"], "p_between_conv_adj": c_adj["p_between"],
                "hr_within_LTAFDB": c_ltaf["hr_within"], "hr_between_LTAFDB": c_ltaf["hr_between"],
                "hr_within_nonLTAFDB": c_nonltaf["hr_within"], "hr_between_nonLTAFDB": c_nonltaf["hr_between"],
            })
            print(f"{pop_name:25s} | {lbl:3s} | n={c_all['n_ep']:3d} ({c_all['n_pt']:3d} pts) | "
                  f"HR_W={c_all['hr_within']:.3f} (p={c_all['p_within']:.4f}) | HR_B={c_all['hr_between']:.3f} (p={c_all['p_between']:.4f}) | "
                  f"LTAF_W={c_ltaf['hr_within']:.3f} nonLTAF_W={c_nonltaf['hr_within']:.3f}")

    # Paired patient-bootstrap contrast on Population C: 1h vs 6h and 1h vs 12h
    sub_1h = lb_tables["1h"][mask_all5_def].reset_index(drop=True)
    sub_6h = lb_tables["6h"][mask_all5_def].reset_index(drop=True)
    sub_12h = lb_tables["12h"][mask_all5_def].reset_index(drop=True)
    pts_c = sub_1h["patient"].unique()
    pt_idx_c = {p: np.where(sub_1h["patient"].values == p)[0] for p in pts_c}
    rng = np.random.default_rng(SEED)
    d_1v6, d_1v12 = [], []
    for _ in range(N_BOOT):
        b_pts = rng.choice(pts_c, size=len(pts_c), replace=True)
        b_i = np.concatenate([pt_idx_c[p] for p in b_pts])
        # Assign synthetic unique patient IDs per bootstrap draw so Mundlak groups properly
        pids = np.concatenate([np.full(len(pt_idx_c[p]), k) for k, p in enumerate(b_pts)])
        def get_b_w(tbl):
            d = tbl.iloc[b_i].copy()
            d["b_pt"] = pids
            pt = d.groupby("b_pt")[["density", "obs_burden"]].transform("mean")
            X = np.column_stack([(d["density"] - pt["density"]) * 10.0, pt["density"] * 10.0,
                                 (d["obs_burden"] - pt["obs_burden"]) * 10.0, pt["obs_burden"] * 10.0])
            if np.std(X[:, 0]) < 1e-8:
                return np.nan
            try:
                res = PHReg(d["rem_sec"].values, X, status=d["terminated"].values, strata=d["cohort"].values, ties="efron").fit()
                return float(res.params[0])
            except Exception:
                return np.nan
        b1, b6, b12 = get_b_w(sub_1h), get_b_w(sub_6h), get_b_w(sub_12h)
        if np.isfinite(b1) and np.isfinite(b6):
            d_1v6.append(b6 - b1)
        if np.isfinite(b1) and np.isfinite(b12):
            d_1v12.append(b12 - b1)
    print(f"\nPaired patient-bootstrap on Pop C (N={len(sub_1h)}, {len(pts_c)} pts):")
    print(f"  logHR_W(6h) - logHR_W(1h)  = {np.mean(d_1v6):+.4f} 95% CI [{np.percentile(d_1v6, 2.5):+.4f}, {np.percentile(d_1v6, 97.5):+.4f}]")
    print(f"  logHR_W(12h) - logHR_W(1h) = {np.mean(d_1v12):+.4f} 95% CI [{np.percentile(d_1v12, 2.5):+.4f}, {np.percentile(d_1v12, 97.5):+.4f}]")

    lb_df = pd.DataFrame(lb_rows)
    lb_df["boot_6h_vs_1h_logHR_W_ci"] = f"[{np.percentile(d_1v6, 2.5):+.4f}, {np.percentile(d_1v6, 97.5):+.4f}]"
    lb_df["boot_12h_vs_1h_logHR_W_ci"] = f"[{np.percentile(d_1v12, 2.5):+.4f}, {np.percentile(d_1v12, 97.5):+.4f}]"
    lb_df.to_csv(OUT_DIR / "identical_target_lookback_sensitivity.csv", index=False)
    print("Saved missingness_eligibility_reconciliation.csv and identical_target_lookback_sensitivity.csv.")


if __name__ == "__main__":
    main()
