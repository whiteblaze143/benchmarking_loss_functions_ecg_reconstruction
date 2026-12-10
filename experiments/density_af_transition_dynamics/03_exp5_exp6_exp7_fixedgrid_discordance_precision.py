#!/home/mithunmanivannan/.venv/bin/python3
"""
Experiments 5, 6 & 7:
  - Exp 5: Independent Fixed-Grid 12h Population (P7, 1 block/patient)
  - Exp 6: Early-Termination Exposure Discordance (2x2 + Patient-Weighted 2,000-boot)
  - Exp 7: Total 6h Exposure Precision & Equivalence (90% CI / TOST vs +-6, +-15, +-30 min)
Outputs in experiments/density_af_transition_dynamics/:
  - fixed_grid_12h_manifest.parquet
  - fixed_grid_architecture_results.csv
  - early_termination_exposure_discordance.csv
  - early_termination_patient_weighted_results.csv
  - total_exposure_precision_and_equivalence.csv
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
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics"

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(ROOT / "experiments/density_af_measurement_audit_v1_1"))
from density_fast import exact_density
butk_mod = import_module("02_exact_butkuviene_aggregation")

SEED = 2027
N_BOOT = 2000


def clip_sum(clips, t0, t1):
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def run_exp5_fixed_grid(ri: pd.DataFrame, runs_g0: pd.DataFrame, bs: pd.DataFrame):
    print("--- Running Exp 5: Independent Fixed-Grid 12h Population (P7) ---")
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    # Find earliest complete 12h block [t0, t0 + 43200) per recording, then 1 per patient (deterministic record order)
    rec_rows = []
    for _, br in bs.sort_values(["cohort", "patient", "record"]).iterrows():
        coh, rec, pt = br["cohort"], br["record"], f"{br['cohort']}:{br['patient']}"
        g = ri_by_rec[(coh, rec)]
        rec_end = float(g["end_sec"].max())
        if rec_end < 43200.0 - 1e-6:
            continue
        unk = list(zip(g[g["rhythm"] == "unknown"]["start_sec"].values, g[g["rhythm"] == "unknown"]["end_sec"].values))
        # Candidate t0: start of each known interval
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

        t_mid = t0_found + 21600.0
        t_end = t0_found + 43200.0
        af_all = list(zip(g[g["rhythm"] == "AF"]["start_sec"].values, g[g["rhythm"] == "AF"]["end_sec"].values))
        na_all = list(zip(g[g["rhythm"] == "nonAF"]["start_sec"].values, g[g["rhythm"] == "nonAF"]["end_sec"].values))

        # Preceding 6h [t0, t_mid)
        clips_pre = [(max(a, t0_found) - t0_found, min(b, t_mid) - t0_found) for a, b in af_all if b > t0_found and a < t_mid]
        clips_pre = [(a, b) for a, b in clips_pre if b > a]
        af_pre = sum(b - a for a, b in clips_pre)
        b_pre = af_pre / 21600.0
        dens_pre = exact_density(clips_pre, 21600.0) if (0.0 < b_pre < 1.0 - 1e-12) else np.nan
        agg_pre = butk_mod.butkuviene_time_aggregation(clips_pre, 21600.0, n_grid=201) if (0.0 < b_pre < 1.0 - 1e-12) else np.nan
        longest_pre = max((b - a for a, b in clips_pre), default=0.0) / 60.0
        last_dur_pre = (clips_pre[-1][1] - clips_pre[-1][0]) / 60.0 if clips_pre else 0.0

        # Subsequent 6h [t_mid, t_end)
        clips_fut = [(max(a, t_mid) - t_mid, min(b, t_end) - t_mid) for a, b in af_all if b > t_mid and a < t_end]
        clips_fut = [(a, b) for a, b in clips_fut if b > a]
        af_fut_min = sum(b - a for a, b in clips_fut) / 60.0
        nonaf_fut_h = clip_sum(na_all, t_mid, t_end) / 3600.0
        longest_fut_min = max((b - a for a, b in clips_fut), default=0.0) / 60.0
        gr = runs_by_rec.get((coh, rec), pd.DataFrame())
        n_init_fut = int(((gr["onset_sec"] >= t_mid) & (gr["onset_sec"] < t_end) & (~gr["boundary_censored_start"])).sum()) if len(gr) else 0

        rec_rows.append({
            "cohort": coh, "record": rec, "patient": pt, "t0_sec": t0_found,
            "pre_burden": b_pre, "pre_zero": float(b_pre <= 1e-12), "pre_cont": float(b_pre >= 1.0 - 1e-12),
            "pre_density": dens_pre, "pre_aggregation": agg_pre,
            "pre_log_runs": float(np.log1p(len(clips_pre))),
            "pre_longest_min": longest_pre, "pre_last_dur_min": last_dur_pre,
            "fut_af_min": af_fut_min, "fut_longest_min": longest_fut_min,
            "fut_n_init": n_init_fut, "fut_nonaf_h": nonaf_fut_h,
        })

    fg_df = pd.DataFrame(rec_rows).sort_values(["patient", "record"]).groupby("patient").first().reset_index()
    fg_df.to_parquet(OUT_DIR / "fixed_grid_12h_manifest.parquet", index=False)
    print(f"P7 fixed-grid 12h (1 block/patient): {len(fg_df)} patients ({fg_df['pre_density'].notna().sum()} defined density)")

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
    pd.DataFrame(res_rows).to_csv(OUT_DIR / "fixed_grid_architecture_results.csv", index=False)


def run_exp6_discordance(p2: pd.DataFrame):
    print("\n--- Running Exp 6: Early Termination Exposure Discordance ---")
    p2 = p2.copy()
    p2["early"] = p2["first_term_within_1h"].astype(bool)
    p2["high_50"] = p2["future_af_min_6h"] >= 180.0
    p2["high_25"] = p2["future_af_min_6h"] >= 90.0
    p2["high_75"] = p2["future_af_min_6h"] >= 270.0

    # 2x2 table
    tab_rows = []
    for e_val, e_lbl in [(True, "Early_term_le60m"), (False, "Later_or_no_term")]:
        for h_val, h_lbl in [(True, "High_exposure_ge180m"), (False, "Low_exposure_lt180m")]:
            sub = p2[(p2["early"] == e_val) & (p2["high_50"] == h_val)]
            tab_rows.append({
                "term_group": e_lbl, "exposure_group": h_lbl,
                "n_episodes": len(sub), "n_patients": int(sub["patient"].nunique()),
                "n_LTAFDB": int((sub["cohort"] == "LTAFDB").sum()),
                "fut_af_median": float(sub["future_af_min_6h"].median()) if len(sub) else np.nan,
                "fut_af_iqr": f"{sub['future_af_min_6h'].quantile(0.25):.1f}-{sub['future_af_min_6h'].quantile(0.75):.1f}" if len(sub) else "",
                "index_rem_mean": float(sub["future_index_rem_min_6h"].mean()) if len(sub) else np.nan,
                "recurrent_mean": float(sub["future_recurrent_af_min_6h"].mean()) if len(sub) else np.nan,
            })
    pd.DataFrame(tab_rows).to_csv(OUT_DIR / "early_termination_exposure_discordance.csv", index=False)

    # P(high >= 180m | early <= 60m) under 7 weighting/sampling schemes + 2,000 patient bootstrap
    early = p2[p2["early"]].copy().reset_index(drop=True)
    # Non-overlapping P4 early
    keep_nonov = []
    for (_, _), g in p2.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        le = -1.0
        for idx, r in gs.iterrows():
            tL = float(r["onset_sec"]) + 360.0
            if tL >= le - 1e-6:
                keep_nonov.append(idx)
                le = tL + 21600.0
    p4_early = p2.loc[keep_nonov]
    p4_early = p4_early[p4_early["early"]].copy().reset_index(drop=True)
    top3_pts = early["patient"].value_counts().head(3).index.tolist()

    def est_p(df_e, mode: str) -> float:
        if mode == "episode_weighted":
            return float(df_e["high_50"].mean())
        if mode == "equal_patient":
            return float(df_e.groupby("patient")["high_50"].mean().mean())
        if mode == "equal_cohort_macro":
            return float(df_e.groupby("cohort")["high_50"].mean().mean())
        return float(df_e["high_50"].mean())

    schemes = [
        ("1_episode_weighted_all_228", early, "episode_weighted"),
        ("2_equal_patient_weighted_67pts", early, "equal_patient"),
        ("3_equal_cohort_macro", early, "equal_cohort_macro"),
        ("4_one_earliest_per_patient", early.sort_values("onset_sec").groupby("patient").first().reset_index(), "episode_weighted"),
        ("5_nonoverlapping_P4_early", p4_early, "episode_weighted"),
        ("6_excl_LTAFDB", early[early["cohort"] != "LTAFDB"].reset_index(drop=True), "episode_weighted"),
        ("7_excl_top3_contributors", early[~early["patient"].isin(top3_pts)].reset_index(drop=True), "episode_weighted"),
    ]
    pw_rows = []
    rng = np.random.default_rng(SEED)
    for sname, df_s, mode in schemes:
        est = est_p(df_s, mode)
        pts = df_s["patient"].unique()
        pt_idx = {p: np.where(df_s["patient"].values == p)[0] for p in pts}
        b_vals = []
        for _ in range(N_BOOT):
            b_pts = rng.choice(pts, size=len(pts), replace=True)
            bi = np.concatenate([pt_idx[p] for p in b_pts])
            pids = np.concatenate([np.full(len(pt_idx[p]), k) for k, p in enumerate(b_pts)])
            db = df_s.iloc[bi].copy()
            db["b_pt"] = pids
            if mode == "equal_patient":
                b_vals.append(float(db.groupby("b_pt")["high_50"].mean().mean()))
            elif mode == "equal_cohort_macro":
                b_vals.append(float(db.groupby("cohort")["high_50"].mean().mean()))
            else:
                b_vals.append(float(db["high_50"].mean()))
        pw_rows.append({
            "scheme": sname, "n_episodes": len(df_s), "n_patients": int(df_s["patient"].nunique()),
            "p_high_ge180m": est, "ci95_lo": float(np.percentile(b_vals, 2.5)), "ci95_hi": float(np.percentile(b_vals, 97.5)),
            "p_high_ge90m_25pct": float(df_s["high_25"].mean()), "p_high_ge270m_75pct": float(df_s["high_75"].mean()),
            "cont_median_min": float(df_s["future_af_min_6h"].median()),
        })
    pw_df = pd.DataFrame(pw_rows)
    pw_df.to_csv(OUT_DIR / "early_termination_patient_weighted_results.csv", index=False)
    print(pw_df[["scheme", "n_episodes", "n_patients", "p_high_ge180m", "ci95_lo", "ci95_hi", "cont_median_min"]].to_string(index=False))


def run_exp7_precision(p3: pd.DataFrame):
    print("\n--- Running Exp 7: Total Exposure Precision & Equivalence (90% CI / TOST) ---")
    # P4D non-overlapping
    keep_nonov = []
    for (_, _), g in p3.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        le = -1.0
        for idx, r in gs.iterrows():
            tL = float(r["onset_sec"]) + 360.0
            if tL >= le - 1e-6:
                keep_nonov.append(idx)
                le = tL + 21600.0
    p4d = p3.loc[keep_nonov].copy().reset_index(drop=True)

    rows = []
    for pop_nm, d_in, eq_pt, conv in [
        ("P3_primary_burden_adj", p3, False, False),
        ("P3_conv_history_adj", p3, False, True),
        ("P4D_nonoverlapping", p4d, False, False),
        ("P5_equal_patient_weighted", p3, True, False),
    ]:
        d = d_in.copy().reset_index(drop=True)
        pt = d.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
        d["D_W"] = (d["w6h_density"] - pt["w6h_density"]) * 10.0
        d["D_B"] = pt["w6h_density"] * 10.0
        d["B_W"] = (d["w6h_burden"] - pt["w6h_burden"]) * 10.0
        d["B_B"] = pt["w6h_burden"] * 10.0
        cd = pd.get_dummies(d["cohort"], drop_first=True, dtype=float)
        ex = ["w6h_log_runs", "w6h_log_recency", "log_exact_last_dur"] if conv else []
        X = pd.concat([pd.Series(1.0, index=d.index), d[["D_W", "D_B", "B_W", "B_B"] + ex], cd], axis=1).values
        if eq_pt:
            w = (1.0 / d.groupby("patient")["patient"].transform("count")).values
            fit = sm.WLS(d["future_af_min_6h"].values, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": d["patient"].values})
        else:
            fit = sm.OLS(d["future_af_min_6h"].values, X).fit(cov_type="cluster", cov_kwds={"groups": d["patient"].values})

        for coef_nm, idx_c in [("within", 1), ("between", 2)]:
            est = float(fit.params[idx_c])
            se = float(fit.bse[idx_c])
            ci90_lo, ci90_hi = est - 1.64485 * se, est + 1.64485 * se
            ci95_lo, ci95_hi = est - 1.95996 * se, est + 1.95996 * se
            tost_p = {}
            for m_min in [6.0, 15.0, 30.0]:
                # TOST p = max(p(H0: beta <= -m), p(H0: beta >= +m))
                p1 = float(norm.sf((est + m_min) / se))
                p2 = float(norm.cdf((est - m_min) / se))
                tost_p[int(m_min)] = max(p1, p2)
            rows.append({
                "analysis": pop_nm, "component": coef_nm, "n_ep": len(d), "n_pt": int(d["patient"].nunique()),
                "beta_min": est, "se": se, "ci95_lo": ci95_lo, "ci95_hi": ci95_hi,
                "ci90_lo": ci90_lo, "ci90_hi": ci90_hi,
                "equiv_6m": (ci90_lo > -6.0) and (ci90_hi < 6.0), "tost_p_6m": tost_p[6],
                "equiv_15m": (ci90_lo > -15.0) and (ci90_hi < 15.0), "tost_p_15m": tost_p[15],
                "equiv_30m": (ci90_lo > -30.0) and (ci90_hi < 30.0), "tost_p_30m": tost_p[30],
            })
    eq_df = pd.DataFrame(rows)
    eq_df.to_csv(OUT_DIR / "total_exposure_precision_and_equivalence.csv", index=False)
    print(eq_df[["analysis", "component", "beta_min", "ci90_lo", "ci90_hi", "equiv_6m", "equiv_15m", "equiv_30m"]].to_string(index=False))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    bs = pd.read_parquet(FROZEN / "stage1/beat_summary.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    p2 = exp_df[exp_df["active_af_at_landmark"] & exp_df["complete_6h"]].copy().reset_index(drop=True)
    p3 = p2[p2["w6h_density"].notna()].copy().reset_index(drop=True)

    run_exp5_fixed_grid(ri, runs_g0, bs)
    run_exp6_discordance(p2)
    run_exp7_precision(p3)


if __name__ == "__main__":
    main()
