#!/home/mithunmanivannan/.venv/bin/python3
"""
DENSITY-AF V2.2 Tasks 3 & 4:
  - Task 3: Corrected Durable Rhythm Recovery (60m non-AF & confirmed sinus without
    requiring 6h follow-up; harmonized + raw sensitivity; patient-weighted KM
    time-to-reinitiation; consistent weighted empirical quantiles).
  - Task 4: Complete Paired Opportunity Contrasts (A_post_60_pct - Y_R_pct and
    A_post_360_pct - Y_R_pct, episode- and equal-patient-weighted) on the
    268-episode identical-support cohort.

Outputs in experiments/density_af_transition_dynamics_v2_2_closeout/:
  - corrected_recovery_endpoint_manifest.parquet
  - corrected_recovery_endpoint_summary.csv
  - paired_opportunity_contrasts.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import KaplanMeierFitter

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
CE_DIR = ROOT / "experiments/density_af_clinical_endpoints"
OUT_DIR = ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2027
N_BOOT = 2000
SINUS_CLASSES = {"CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA"}


def clip_sum(clips, t0, t1):
    return float(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in clips if b > t0 and a < t1))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return np.nan
    v = values[mask]
    w = weights[mask]
    idx = np.argsort(v)
    v = v[idx]
    w = w[idx]
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def eval_recovery_after_offset(
    t_off: float,
    rec_end: float,
    af_onsets: np.ndarray,
    unk_intervals: list[tuple[float, float]],
    non_sinus_intervals: list[tuple[float, float]] | None = None,
    horizon_sec: float = 3600.0,
):
    """
    Evaluate 60m recovery & time-to-first-reinitiation from t_off without requiring 6h follow-up.
    Returns:
      status_nonaf: 'Success' | 'Failure' | 'Indeterminate'
      status_sinus: 'Success' | 'Failure' | 'Indeterminate' | 'NA_cohort'
      t_reinit_sec: time from t_off to first AF reinitiation or censoring
      ev_reinit: 1 if AF reinitiation observed before censoring, else 0
    """
    # First unknown after t_off
    unk_after = [u0 for (u0, u1) in unk_intervals if u1 > t_off]
    # Check if t_off itself is inside unknown
    in_unk = any(u0 <= t_off < u1 for (u0, u1) in unk_intervals)
    first_unk = t_off if in_unk else min((u0 for (u0, u1) in unk_intervals if u0 >= t_off), default=rec_end)
    censor_time = min(rec_end, first_unk)

    # First AF onset strictly after t_off
    af_after = af_onsets[af_onsets > t_off + 1e-9]
    first_af = float(af_after[0]) if len(af_after) > 0 else np.inf

    if first_af <= censor_time + 1e-9:
        ev_reinit = 1
        t_reinit_sec = max(0.0, first_af - t_off)
    else:
        ev_reinit = 0
        t_reinit_sec = max(0.0, censor_time - t_off)

    t_hor = t_off + horizon_sec
    if first_af <= min(t_hor, censor_time) + 1e-9:
        status_nonaf = "Failure"
    elif censor_time >= t_hor - 1e-6:
        status_nonaf = "Success"
    else:
        status_nonaf = "Indeterminate"

    if non_sinus_intervals is None:
        status_sinus = "NA_cohort"
    else:
        # Failure if any AF or non-sinus rhythm occurs in (t_off, min(t_hor, censor_time)]
        ns_fail = any(
            (a < min(t_hor, censor_time) - 1e-9) and (b > t_off + 1e-9)
            for (a, b) in non_sinus_intervals
        )
        if status_nonaf == "Failure" or ns_fail:
            status_sinus = "Failure"
        elif censor_time >= t_hor - 1e-6:
            status_sinus = "Success"
        else:
            status_sinus = "Indeterminate"

    return status_nonaf, status_sinus, t_reinit_sec, ev_reinit


def run_task3_corrected_recovery(ri: pd.DataFrame, runs_g0: pd.DataFrame, exp_df: pd.DataFrame):
    print("--- Running Task 3: Corrected Durable Rhythm Recovery & KM Reinitiation ---")
    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}
    runs_by_rec = {k: g.sort_values("onset_sec").reset_index(drop=True) for k, g in runs_g0.groupby(["cohort", "record"], sort=False)}

    # All active-AF episodes at 6-min landmark that terminated within 1h (NOT gated by complete_6h!)
    cand = exp_df[exp_df["active_af_at_landmark"] & exp_df["terminated"] & exp_df["first_term_within_1h"]].copy().reset_index(drop=True)

    rows = []
    for _, r in cand.iterrows():
        coh, rec = r["cohort"], r["record"]
        t_off = float(r["offset_sec"])
        rec_end = float(rec_ends[(coh, rec)])
        g = ri_by_rec[(coh, rec)]
        g0 = runs_by_rec.get((coh, rec), pd.DataFrame())

        unk_iv = list(zip(g[g["rhythm"] == "unknown"]["start_sec"].values, g[g["rhythm"] == "unknown"]["end_sec"].values))
        g0_onsets = np.sort(g0["onset_sec"].values) if len(g0) else np.array([], dtype=float)
        raw_onsets = np.sort(g[g["rhythm"] == "AF"]["start_sec"].values)

        if coh in ("SHDB", "LTAFDB"):
            ns_iv = list(zip(
                g[(g["rhythm"] != "unknown") & (~g["rhythm_class"].isin(SINUS_CLASSES))]["start_sec"].values,
                g[(g["rhythm"] != "unknown") & (~g["rhythm_class"].isin(SINUS_CLASSES))]["end_sec"].values,
            ))
        else:
            ns_iv = None

        st_na_h, st_sin_h, t_re_h, ev_re_h = eval_recovery_after_offset(t_off, rec_end, g0_onsets, unk_iv, ns_iv, 3600.0)
        st_na_r, st_sin_r, t_re_r, ev_re_r = eval_recovery_after_offset(t_off, rec_end, raw_onsets, unk_iv, ns_iv, 3600.0)

        rows.append({
            "cohort": coh,
            "record": rec,
            "patient": r["patient"],
            "run_id": r["run_id"],
            "onset_sec": float(r["onset_sec"]),
            "offset_sec": t_off,
            "complete_6h_post": bool(r["complete_6h"]),
            "future_af_min_6h": float(r["future_af_min_6h"]) if pd.notna(r["future_af_min_6h"]) else np.nan,
            "harm_nonaf_60m_status": st_na_h,
            "harm_sinus_60m_status": st_sin_h,
            "harm_time_to_reinit_min": t_re_h / 60.0,
            "harm_reinit_event": int(ev_re_h),
            "raw_nonaf_60m_status": st_na_r,
            "raw_sinus_60m_status": st_sin_r,
            "raw_time_to_reinit_min": t_re_r / 60.0,
            "raw_reinit_event": int(ev_re_r),
        })

    man = pd.DataFrame(rows)
    man.to_parquet(OUT_DIR / "corrected_recovery_endpoint_manifest.parquet", index=False)

    summary_rows = []
    subsets = [
        ("All_EarlyTerm_Harmonized", man, "harm"),
        ("All_EarlyTerm_Raw", man, "raw"),
        ("Complete6h_Only_Harmonized", man[man["complete_6h_post"]].copy(), "harm"),
        ("IRIDIA_EarlyTerm_Harmonized", man[man["cohort"] == "IRIDIA"].copy(), "harm"),
        ("SHDB_EarlyTerm_Harmonized", man[man["cohort"] == "SHDB"].copy(), "harm"),
        ("LTAFDB_EarlyTerm_Harmonized", man[man["cohort"] == "LTAFDB"].copy(), "harm"),
    ]

    for lbl, sub, pfx in subsets:
        if len(sub) == 0:
            continue
        sub = sub.copy()
        pt_cnt = sub.groupby("patient")["run_id"].transform("count")
        sub["w_eq_pt"] = 1.0 / pt_cnt

        st_col = f"{pfx}_nonaf_60m_status"
        sin_col = f"{pfx}_sinus_60m_status"
        t_col = f"{pfx}_time_to_reinit_min"
        e_col = f"{pfx}_reinit_event"

        n_succ = int((sub[st_col] == "Success").sum())
        n_fail = int((sub[st_col] == "Failure").sum())
        n_ind = int((sub[st_col] == "Indeterminate").sum())

        det = sub[sub[st_col].isin(["Success", "Failure"])].copy()
        if len(det) > 0:
            det["w_det"] = 1.0 / det.groupby("patient")["run_id"].transform("count")
            det["is_succ"] = (det[st_col] == "Success").astype(float)
            p_nonaf_eqpt = float(np.average(det["is_succ"], weights=det["w_det"]))
            p_nonaf_ep = float(det["is_succ"].mean())
        else:
            p_nonaf_eqpt, p_nonaf_ep = np.nan, np.nan

        sin_det = sub[sub[sin_col].isin(["Success", "Failure"])].copy()
        n_sin_succ = int((sub[sin_col] == "Success").sum())
        n_sin_fail = int((sub[sin_col] == "Failure").sum())
        n_sin_ind = int((sub[sin_col] == "Indeterminate").sum())
        if len(sin_det) > 0:
            sin_det["w_s"] = 1.0 / sin_det.groupby("patient")["run_id"].transform("count")
            sin_det["is_ssucc"] = (sin_det[sin_col] == "Success").astype(float)
            p_sin_eqpt = float(np.average(sin_det["is_ssucc"], weights=sin_det["w_s"]))
            p_sin_ep = float(sin_det["is_ssucc"].mean())
        else:
            p_sin_eqpt, p_sin_ep = np.nan, np.nan

        # Patient-weighted Kaplan-Meier for time-to-first-reinitiation
        kmf = KaplanMeierFitter()
        kmf.fit(sub[t_col].values, event_observed=sub[e_col].values, weights=sub["w_eq_pt"].values)
        km_med = float(kmf.median_survival_time_)
        km_med_str = f"{km_med:.2f}" if np.isfinite(km_med) else "not_estimable"
        sf = kmf.survival_function_["KM_estimate"]
        q25_idx = sf[sf <= 0.75].index
        q75_idx = sf[sf <= 0.25].index
        km_q25 = f"{float(q25_idx[0]):.2f}" if len(q25_idx) > 0 else "not_estimable"
        km_q75 = f"{float(q75_idx[0]):.2f}" if len(q75_idx) > 0 else "not_estimable"
        reinit_60 = float(1.0 - kmf.predict(60.0))
        reinit_360 = float(1.0 - kmf.predict(360.0))

        # Weighted empirical quantiles of 6h future AF exposure (where complete_6h_post)
        f6 = sub[sub["complete_6h_post"] & sub["future_af_min_6h"].notna()].copy()
        if len(f6) > 0:
            w6 = (1.0 / f6.groupby("patient")["run_id"].transform("count")).values
            v6 = f6["future_af_min_6h"].values
            fut_med_w = weighted_quantile(v6, w6, 0.50)
            fut_q25_w = weighted_quantile(v6, w6, 0.25)
            fut_q75_w = weighted_quantile(v6, w6, 0.75)
        else:
            fut_med_w, fut_q25_w, fut_q75_w = np.nan, np.nan, np.nan

        summary_rows.append({
            "subset": lbl,
            "semantics": pfx,
            "n_ep": len(sub),
            "n_pt": int(sub["patient"].nunique()),
            "nonaf_60m_success": n_succ,
            "nonaf_60m_failure": n_fail,
            "nonaf_60m_indeterminate": n_ind,
            "p_durable_nonaf_60m_eqpt_excl_ind": p_nonaf_eqpt,
            "p_durable_nonaf_60m_ep_excl_ind": p_nonaf_ep,
            "sinus_60m_success": n_sin_succ,
            "sinus_60m_failure": n_sin_fail,
            "sinus_60m_indeterminate": n_sin_ind,
            "p_durable_sinus_60m_eqpt_excl_ind": p_sin_eqpt,
            "p_durable_sinus_60m_ep_excl_ind": p_sin_ep,
            "reinit_events": int(sub[e_col].sum()),
            "reinit_censored": int((1 - sub[e_col]).sum()),
            "censoring_rate": float(1.0 - sub[e_col].mean()),
            "km_median_reinit_min": km_med_str,
            "km_q25_reinit_min": km_q25,
            "km_q75_reinit_min": km_q75,
            "km_reinit_prob_60m": reinit_60,
            "km_reinit_prob_360m": reinit_360,
            "weighted_fut_af_q25_min": fut_q25_w,
            "weighted_fut_af_median_min": fut_med_w,
            "weighted_fut_af_q75_min": fut_q75_w,
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_DIR / "corrected_recovery_endpoint_summary.csv", index=False)
    print(sum_df[["subset", "n_ep", "n_pt", "nonaf_60m_success", "nonaf_60m_failure", "nonaf_60m_indeterminate", "p_durable_nonaf_60m_eqpt_excl_ind", "p_durable_sinus_60m_eqpt_excl_ind", "censoring_rate", "km_median_reinit_min", "km_reinit_prob_60m"]].to_string(index=False))


def run_task4_paired_opportunity(ri: pd.DataFrame, exp_df: pd.DataFrame):
    print("\n--- Running Task 4: Paired Opportunity Contrasts (268-ep Identical Support) ---")
    rec_ends = ri.groupby(["cohort", "record"])["end_sec"].max().to_dict()
    ri_by_rec = {k: g.sort_values("start_sec").reset_index(drop=True) for k, g in ri.groupby(["cohort", "record"], sort=False)}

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
        a_post_60_pct = 100.0 * (clip_sum(af_c, t_off, t_off + 3600.0) / 3600.0)
        a_post_360_pct = 100.0 * (clip_sum(af_c, t_off, t_off + 21600.0) / 21600.0)
        y_r_pct = 100.0 * (float(r["future_recurrent_af_min_6h"]) / 360.0)
        rows.append({
            "cohort": coh,
            "record": rec,
            "patient": r["patient"],
            "w6h_density": float(r["w6h_density"]),
            "w6h_burden": float(r["w6h_burden"]),
            "log_just_term_dur": float(np.log1p(r["dur_sec"])),
            "Y_R_pct": y_r_pct,
            "A_post_60_pct": a_post_60_pct,
            "A_post_360_pct": a_post_360_pct,
            "diff_60_minus_YR_pp": a_post_60_pct - y_r_pct,
            "diff_360_minus_YR_pp": a_post_360_pct - y_r_pct,
        })

    d = pd.DataFrame(rows).reset_index(drop=True)
    pt = d.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    d["D_W"] = (d["w6h_density"] - pt["w6h_density"]) * 10.0
    d["D_B"] = pt["w6h_density"] * 10.0
    d["B_W"] = (d["w6h_burden"] - pt["w6h_burden"]) * 10.0
    d["B_B"] = pt["w6h_burden"] * 10.0
    d["w_eq_pt"] = 1.0 / d.groupby("patient")["record"].transform("count")
    cd = pd.get_dummies(d["cohort"], drop_first=True, dtype=float)

    rng = np.random.default_rng(SEED)
    cohs = sorted(d["cohort"].unique())
    pts_by_c = {c: d.loc[d["cohort"] == c, "patient"].unique() for c in cohs}
    pt_idx = {p: np.where(d["patient"].values == p)[0] for p in d["patient"].unique()}

    out_rows = []
    for y_col in ["diff_60_minus_YR_pp", "diff_360_minus_YR_pp", "A_post_60_pct", "A_post_360_pct", "Y_R_pct"]:
        for adj, ex in [("burden_only", []), ("plus_log_just_term_dur", ["log_just_term_dur"])]:
            cols = ["D_W", "D_B", "B_W", "B_B"] + ex
            X = pd.concat([pd.Series(1.0, index=d.index), d[cols], cd], axis=1).values
            y_v = d[y_col].values

            for w_mode, w_vec in [("episode_weighted", None), ("equal_patient_weighted", d["w_eq_pt"].values)]:
                if w_vec is None:
                    fit = sm.OLS(y_v, X).fit(cov_type="cluster", cov_kwds={"groups": d["patient"].values})
                else:
                    fit = sm.WLS(y_v, X, weights=w_vec).fit(cov_type="cluster", cov_kwds={"groups": d["patient"].values})

                # 2,000-rep patient-clustered bootstrap
                b_W, b_B = [], []
                for _ in range(N_BOOT):
                    bi, pids = [], []
                    k_pt = 0
                    for c in cohs:
                        for pt_id in rng.choice(pts_by_c[c], size=len(pts_by_c[c]), replace=True):
                            ix = pt_idx[pt_id]
                            bi.extend(ix)
                            pids.extend([k_pt] * len(ix))
                            k_pt += 1
                    db = d.iloc[bi].copy().reset_index(drop=True)
                    db["b_pt"] = pids
                    ptb = db.groupby("b_pt")[["w6h_density", "w6h_burden"]].transform("mean")
                    db["D_W"] = (db["w6h_density"] - ptb["w6h_density"]) * 10.0
                    db["D_B"] = ptb["w6h_density"] * 10.0
                    db["B_W"] = (db["w6h_burden"] - ptb["w6h_burden"]) * 10.0
                    db["B_B"] = ptb["w6h_burden"] * 10.0
                    cdb = pd.get_dummies(db["cohort"], drop_first=True, dtype=float)
                    for c_col in cd.columns:
                        if c_col not in cdb.columns:
                            cdb[c_col] = 0.0
                    cdb = cdb[cd.columns]
                    Xb = pd.concat([pd.Series(1.0, index=db.index), db[cols], cdb], axis=1).values
                    yb = db[y_col].values
                    if w_vec is None:
                        fb = sm.OLS(yb, Xb).fit()
                    else:
                        wb = 1.0 / db.groupby("b_pt")["record"].transform("count").values
                        fb = sm.WLS(yb, Xb, weights=wb).fit()
                    b_W.append(float(fb.params[1]))
                    b_B.append(float(fb.params[2]))

                out_rows.append({
                    "outcome": y_col,
                    "unit": "percentage_points" if "diff" in y_col else "percent_of_window",
                    "adjustment": adj,
                    "weighting": w_mode,
                    "n_ep": len(d),
                    "n_pt": int(d["patient"].nunique()),
                    "beta_D_W": float(fit.params[1]),
                    "se_W_cluster": float(fit.bse[1]),
                    "p_W_cluster": float(fit.pvalues[1]),
                    "boot_W_ci95_lo": float(np.percentile(b_W, 2.5)),
                    "boot_W_ci95_hi": float(np.percentile(b_W, 97.5)),
                    "beta_D_B": float(fit.params[2]),
                    "se_B_cluster": float(fit.bse[2]),
                    "p_B_cluster": float(fit.pvalues[2]),
                    "boot_B_ci95_lo": float(np.percentile(b_B, 2.5)),
                    "boot_B_ci95_hi": float(np.percentile(b_B, 97.5)),
                })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_DIR / "paired_opportunity_contrasts.csv", index=False)
    print(out_df[out_df["outcome"].str.startswith("diff")][["outcome", "adjustment", "weighting", "beta_D_W", "boot_W_ci95_lo", "boot_W_ci95_hi", "p_W_cluster", "beta_D_B", "boot_B_ci95_lo", "boot_B_ci95_hi", "p_B_cluster"]].to_string(index=False))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    exp_df = pd.read_parquet(CE_DIR / "future_af_exposure_manifest.parquet")

    run_task3_corrected_recovery(ri, runs_g0, exp_df)
    run_task4_paired_opportunity(ri, exp_df)


if __name__ == "__main__":
    main()
