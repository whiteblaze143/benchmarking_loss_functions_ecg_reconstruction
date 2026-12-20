from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, LogNormalAFTFitter, WeibullAFTFitter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from af_audit.loaders import RecordingRecord, load_all_three_cohorts
from af_audit.metrics import (
    apply_symmetric_min_af_duration,
    build_causal_prior_termination_history,
    compute_dual_clock_binary_outcomes,
    compute_ipcw_binary,
    extract_lookback_features,
    find_frozen_sustained_termination,
    merge_short_non_af_gaps_whole_trajectory,
    weighted_auroc,
    weighted_brier_and_calibration,
)


def build_episode_table(
    records: List[RecordingRecord],
    tau_s: float = 0.0,
    d_min_s: float = 0.0,
    seg_mode: str = "whole_trajectory",
    lookback_s: float = 6 * 3600.0,
    landmark_s: float = 360.0,
    horizon_s: float = 3600.0,
) -> pd.DataFrame:
    """Builds the real-data episode table with strictly causal past-only features."""
    rows: List[Dict[str, object]] = []

    for rec in records:
        base_traj = apply_symmetric_min_af_duration(rec.intervals, d_min_s=d_min_s)
        if seg_mode == "whole_trajectory":
            traj = merge_short_non_af_gaps_whole_trajectory(base_traj, tau_s=tau_s)
            # Bridging does not confirm an interruption at recording end.
            endpoint_tau = tau_s
        elif seg_mode == "frozen_endpoint":
            traj = base_traj
            endpoint_tau = tau_s
        else:
            raise ValueError(f"Unknown seg_mode: {seg_mode}")

        all_rec_eps: List[Dict[str, object]] = []
        af_indices = traj.index[traj["state"] == "AF"].tolist()
        for idx in af_indices:
            if idx == 0 or traj.loc[idx - 1, "state"] != "NON_AF":
                continue
            if abs(float(traj.loc[idx - 1, "end_s"]) - float(traj.loc[idx, "start_s"])) > 1e-6:
                continue
            if float(traj.loc[idx, "end_s"]) - float(traj.loc[idx, "start_s"]) <= landmark_s + 1e-6:
                continue
            res = find_frozen_sustained_termination(traj, idx, tau_s=endpoint_tau)
            elapsed_s = float(res["event_time_s"]) - float(res["onset_s"])
            if elapsed_s <= landmark_s + 1e-6:
                continue
            if seg_mode == "whole_trajectory" and all_rec_eps and float(res["onset_s"]) < float(all_rec_eps[-1]["event_time_s"]) - 1e-6:
                continue
            conf_s = float(res["confirm_complete_s"])
            all_rec_eps.append(
                {
                    "af_row_idx": idx,
                    "onset_s": float(res["onset_s"]),
                    "event_time_s": float(res["event_time_s"]),
                    "confirm_complete_s": conf_s,
                    "elapsed_s": elapsed_s,
                    "resid_s": elapsed_s - landmark_s,
                    "terminated": int(res["terminated"]),
                    "censor_reason": str(res["censor_reason"]),
                }
            )

        if not all_rec_eps:
            continue
        rec_ep_df = pd.DataFrame(all_rec_eps)

        for ep in all_rec_eps:
            onset_s = float(ep["onset_s"])
            if onset_s < lookback_s - 1e-6:
                continue
            lb = extract_lookback_features(traj, onset_s=onset_s, lookback_s=lookback_s)
            # A six-hour clock span is not sufficient if rhythm is missing.
            win = traj[(traj.end_s > onset_s-lookback_s) & (traj.start_s < onset_s)]
            covered = np.maximum(0., np.minimum(win.end_s.to_numpy(), onset_s) - np.maximum(win.start_s.to_numpy(), onset_s-lookback_s)).sum()
            if lb["unknown_frac_lookback"] > 1e-9 or abs(covered-lookback_s) > 1e-6:
                continue
            dc = compute_dual_clock_binary_outcomes(
                onset_s=onset_s,
                event_time_s=float(ep["event_time_s"]),
                terminated=int(ep["terminated"]),
                landmark_s=landmark_s,
                horizon_s=horizon_s,
            )
            hist_A = build_causal_prior_termination_history(rec_ep_df, onset_s, landmark_s, horizon_s, confirmation_sec=tau_s)
            hist_B = build_causal_prior_termination_history(rec_ep_df, onset_s, landmark_s, landmark_s + horizon_s, confirmation_sec=tau_s)

            meta = rec.metadata or {}
            age = meta.get("Age_at_Holter", meta.get("Age at Holter", meta.get("patient_age", meta.get("Age", np.nan))))
            sex = meta.get("Sex", meta.get("patient_sex", np.nan))
            chad = meta.get("patient_chadvasc", meta.get("CHA2DS2-VASc", np.nan))
            af_type = meta.get("AF_Type", meta.get("AF_type", meta.get("AF_\\type", np.nan)))
            prev_abl = meta.get("Previous_AF_Ablation", np.nan)
            bmi = meta.get("BMI", np.nan)
            aad_any = np.nan
            aad_cols = [c for c in meta.keys() if "aad" in str(c).lower() or "antiarrhythmic" in str(c).lower()]
            if aad_cols:
                vals = [meta[c] for c in aad_cols if pd.notna(meta[c])]
                aad_any = float(any(str(v).strip() not in {"", "0", "0.0", "No", "NO", "None", "nan"} for v in vals))

            row_out: Dict[str, object] = {
                "cohort": rec.cohort,
                "record_id": rec.record_id,
                "patient_id": rec.patient_id,
                "rec_duration_s": rec.duration_s,
                "onset_s": onset_s,
                "event_time_s": float(ep["event_time_s"]),
                "elapsed_s": float(ep["elapsed_s"]),
                "resid_s": float(ep["resid_s"]),
                "resid_min": float(ep["resid_s"]) / 60.0,
                "terminated": int(ep["terminated"]),
                "censor_reason": ep["censor_reason"],
                "age": pd.to_numeric(age, errors="coerce"),
                "sex_raw": sex,
                "chadvasc": pd.to_numeric(chad, errors="coerce"),
                "af_type_raw": af_type,
                "prev_ablation": pd.to_numeric(prev_abl, errors="coerce"),
                "bmi": pd.to_numeric(bmi, errors="coerce"),
                "aad_any": aad_any,
            }
            row_out.update(lb)
            row_out.update(dc)
            for k, v in hist_A.items():
                row_out[f"{k}_clockA"] = v
            for k, v in hist_B.items():
                row_out[f"{k}_clockB"] = v
            rows.append(row_out)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["density_10"] = df["density"] * 10.0
    df["burden_10"] = df["burden"] * 10.0
    df["agg_G_10"] = df["aggregation_G"] * 10.0
    df["log1p_n_runs"] = np.log1p(df["n_runs"])
    df["log1p_prev_dur_min"] = np.log1p(df["prev_af_dur_s"] / 60.0)
    df["log1p_iei_min"] = np.log1p(df["inter_ep_interval_s"].fillna(lookback_s) / 60.0)
    df["log1p_prev_dur_sec"] = np.log1p(df["prev_af_dur_s"])
    df["log1p_iei_sec"] = np.log1p(df["inter_ep_interval_s"].fillna(lookback_s))
    df["density_defined"] = df["density"].notna().astype(int)
    df["n_ep_patient"] = df.groupby("patient_id")["onset_s"].transform("count")
    df["inv_cluster_w"] = 1.0 / df["n_ep_patient"]

    df = df.sort_values(["patient_id", "record_id", "onset_s"]).reset_index(drop=True)
    def_mask = df["density"].notna()
    df["density_10_retro_mean"] = np.nan
    df["density_10_retro_dev"] = np.nan
    df["density_10_past_mean"] = np.nan
    df["density_10_past_dev"] = np.nan

    for _, grp in df[def_mask].groupby("patient_id"):
        vals = grp["density_10"].values
        retro_m = float(np.mean(vals))
        df.loc[grp.index, "density_10_retro_mean"] = retro_m
        df.loc[grp.index, "density_10_retro_dev"] = vals - retro_m
    # Absolute chronology between separate recordings is not assumed.
    for _, grp in df[def_mask].groupby(["patient_id", "record_id"]):
        vals = grp["density_10"].values
        past_means = [np.nan] + [float(np.mean(vals[:k])) for k in range(1, len(vals))]
        df.loc[grp.index, "density_10_past_mean"] = past_means
        df.loc[grp.index, "density_10_past_dev"] = vals - np.asarray(past_means, dtype=float)

    return df


def run_exp1_denominators(records: List[RecordingRecord], ep_df: pd.DataFrame, out_dir: Path) -> Dict[str, object]:
    rec_df = pd.DataFrame(
        [{"cohort": r.cohort, "record_id": r.record_id, "patient_id": r.patient_id, "dur_h": r.duration_s / 3600.0} for r in records]
    )
    summary_rows = []
    for cohort in ["IRIDIA-AF", "SHDB-AF", "LTAFDB", "ALL"]:
        rsub = rec_df if cohort == "ALL" else rec_df[rec_df["cohort"] == cohort]
        esub = ep_df if cohort == "ALL" else ep_df[ep_df["cohort"] == cohort]
        dsub = esub[esub["density_defined"] == 1]
        zsub = esub[esub["density_defined"] == 0]

        pt_counts = dsub.groupby("patient_id")["density"].agg(["count", "std"])
        n_pt_ge2 = int((pt_counts["count"] >= 2).sum())
        n_pt_var = int(((pt_counts["count"] >= 2) & (pt_counts["std"].fillna(0) > 1e-6)).sum())
        top10_n = max(1, int(np.ceil(0.10 * len(pt_counts)))) if len(pt_counts) else 0
        top10_share = float(pt_counts["count"].nlargest(top10_n).sum() / max(1, len(dsub))) if top10_n else np.nan

        summary_rows.append(
            {
                "cohort": cohort,
                "n_recordings": int(rsub["record_id"].nunique()),
                "n_patients_total": int(rsub["patient_id"].nunique()),
                "n_ep_eligible": int(len(esub)),
                "n_pt_eligible": int(esub["patient_id"].nunique()),
                "n_ep_density_def": int(len(dsub)),
                "n_pt_density_def": int(dsub["patient_id"].nunique()),
                "n_ep_density_undef": int(len(zsub)),
                "pct_ep_undef": 100.0 * len(zsub) / max(1, len(esub)),
                "pct_ep_censored_overall": 100.0 * (1.0 - esub["terminated"].mean()) if len(esub) else np.nan,
                "pct_ep_censored_lt_1h_clockB": 100.0 * esub["cens_lt_clock_B_landmark"].mean() if len(esub) else np.nan,
                "term_1h_rate_def_clockB_pct": 100.0 * dsub["y_clock_B_landmark"].dropna().mean() if len(dsub) else np.nan,
                "term_1h_rate_undef_clockB_pct": 100.0 * zsub["y_clock_B_landmark"].dropna().mean() if len(zsub) else np.nan,
                "term_1h_km_def_clockB_pct": 100.0 * (1.0 - KaplanMeierFitter().fit(dsub.resid_s, event_observed=dsub.terminated).predict(3600.)) if len(dsub) else np.nan,
                "term_1h_km_undef_clockB_pct": 100.0 * (1.0 - KaplanMeierFitter().fit(zsub.resid_s, event_observed=zsub.terminated).predict(3600.)) if len(zsub) else np.nan,
                "med_resid_min_def": float(dsub["resid_min"].median()) if len(dsub) else np.nan,
                "med_resid_min_undef": float(zsub["resid_min"].median()) if len(zsub) else np.nan,
                "n_pt_ge2_def_ep": n_pt_ge2,
                "n_pt_nonzero_D_var": n_pt_var,
                "top10pct_patient_ep_share": top10_share,
                "pct_def_high_burden_gt90": 100.0 * (dsub["burden"] > 0.90).mean() if len(dsub) else np.nan,
                "signed_bug_max_abs_diff": float((dsub["density"] - dsub["density_signed_bug_check"]).abs().max()) if len(dsub) else np.nan,
            }
        )
    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(out_dir / "exp1_denominators_missingness_audit.csv", index=False)
    return res_df.set_index("cohort").to_dict(orient="index")


def _fit_cox(
    df: pd.DataFrame,
    cols: List[str],
    strata: List[str] | None = None,
    cluster_col: str | None = "patient_id",
    weight_col: str | None = None,
    penalizer: float = 1e-4,
) -> pd.DataFrame:
    keep = ["resid_s", "terminated"] + cols + (strata or []) + ([cluster_col] if cluster_col else []) + ([weight_col] if weight_col else [])
    sub = df[list(dict.fromkeys(keep))].dropna().copy()
    cph = CoxPHFitter(penalizer=penalizer)
    use_cluster = cluster_col is not None
    fit_kwargs: Dict[str, object] = {
        "duration_col": "resid_s",
        "event_col": "terminated",
        "strata": strata,
        "robust": True,
    }
    if use_cluster:
        if strata is not None and cluster_col in strata:
            sub["_cluster_copy"] = sub[cluster_col]
            fit_kwargs["cluster_col"] = "_cluster_copy"
        else:
            fit_kwargs["cluster_col"] = cluster_col
    elif cluster_col is None and strata is None:
        # Preserve naive unclustered SE for M1a diagnostic contrast
        fit_kwargs["robust"] = False
    if weight_col is not None:
        fit_kwargs["weights_col"] = weight_col
    cph.fit(sub, **fit_kwargs)
    s = cph.summary[["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
    s.columns = ["coef", "hr", "ci_lo", "ci_hi", "p"]
    s["n_ep"] = len(sub)
    s["n_events"] = int(sub["terminated"].sum())
    s["n_pt"] = int(df.loc[sub.index, "patient_id"].nunique())
    s["concordance"] = float(cph.concordance_index_)
    return s.reset_index().rename(columns={"covariate": "term"})


def run_exp2_cox_audit(ep_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    d_df = ep_df[ep_df["density_defined"] == 1].copy()
    all_rows = []

    specs = [
        ("M1a_naive_unstratified", d_df, ["density_10", "burden_10"], None, None, None),
        ("M1b_clustered_unstratified", d_df, ["density_10", "burden_10"], None, "patient_id", None),
        ("M2_cohort_stratified_clustered", d_df, ["density_10", "burden_10"], ["cohort"], "patient_id", None),
        ("M3_inv_cluster_weighted_cohort_strat", d_df, ["density_10", "burden_10"], ["cohort"], "patient_id", "inv_cluster_w"),
        ("M4a_retrospective_between_within", d_df, ["density_10_retro_mean", "density_10_retro_dev", "burden_10"], ["cohort"], "patient_id", None),
        ("M4b_causal_past_only_within", d_df, ["density_10_past_mean", "density_10_past_dev", "burden_10"], ["cohort"], "patient_id", None),
        ("M4c_patient_stratified_leakfree", d_df, ["density_10", "burden_10"], ["patient_id"], "patient_id", None),
        ("M5a_history_adjusted_density", d_df, ["density_10", "burden_10", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min"], ["cohort"], "patient_id", None),
        ("M5_locked_history_definition", d_df, ["density_10", "burden_10", "log1p_n_runs", "log1p_prev_dur_sec", "log1p_iei_sec", "longest_run_share"], ["cohort"], "patient_id", None),
        ("M5b_history_plus_recency", d_df, ["density_10", "burden_10", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min", "recency_1h"], ["cohort"], "patient_id", None),
        ("M6a_ALL618_AF_aggregation_G", ep_df, ["agg_G_10", "burden_10", "prior_af_present"], ["cohort"], "patient_id", None),
        ("M6b_ALL618_AF_aggregation_G_patient_strat", ep_df, ["agg_G_10", "burden_10", "prior_af_present"], ["patient_id"], "patient_id", None),
        ("M6c_ALL618_AF_aggregation_G_history", ep_df, ["agg_G_10", "burden_10", "prior_af_present", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min"], ["cohort"], "patient_id", None),
    ]

    for coh in ["IRIDIA-AF", "SHDB-AF", "LTAFDB"]:
        csub = d_df[d_df["cohort"] == coh]
        if len(csub) >= 20:
            specs.append((f"M2_cohort_only_{coh}", csub, ["density_10", "burden_10"], None, "patient_id", None))

    shdb_sub = d_df[d_df["cohort"] == "SHDB-AF"].copy()
    if shdb_sub['age'].notna().sum() >= 25:
        specs.append(("M7a_SHDB_age_only", shdb_sub, ["density_10", "burden_10", "age"], None, "patient_id", None))
    if shdb_sub[["age", "aad_any"]].dropna().shape[0] >= 25:
        specs.append(("M7a_SHDB_clinical_adj", shdb_sub, ["density_10", "burden_10", "age", "aad_any"], None, "patient_id", None))
    irid_sub = d_df[d_df["cohort"] == "IRIDIA-AF"].copy()
    if irid_sub['age'].notna().sum() >= 25:
        specs.append(("M7b_IRIDIA_age_only", irid_sub, ["density_10", "burden_10", "age"], None, "patient_id", None))
    if irid_sub[["age", "chadvasc"]].dropna().shape[0] >= 25:
        specs.append(("M7b_IRIDIA_clinical_adj", irid_sub, ["density_10", "burden_10", "age", "chadvasc"], None, "patient_id", None))

    for name, df_in, cols, strata, clust, wcol in specs:
        try:
            res = _fit_cox(df_in, cols, strata=strata, cluster_col=clust, weight_col=wcol)
            res.insert(0, "model", name)
            all_rows.append(res)
        except Exception as exc:
            all_rows.append(pd.DataFrame([{"model": name, "term": f"ERROR: {exc}"}]))

    out_df = pd.concat(all_rows, ignore_index=True)
    out_df.to_csv(out_dir / "exp2_cox_models_audit.csv", index=False)

    vif_cols = ["density_10", "burden_10", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min"]
    vsub = d_df[vif_cols].dropna()
    X_vif = np.column_stack([np.ones(len(vsub)), vsub.values])
    vif_df = pd.DataFrame(
        [{"covariate": col, "vif": float(variance_inflation_factor(X_vif, i + 1))} for i, col in enumerate(vif_cols)]
    )
    vif_df.to_csv(out_dir / "exp2_collinearity_vif.csv", index=False)

    aft_rows = []
    aft_sub = ep_df[["resid_min", "terminated", "burden_10", "agg_G_10", "prior_af_present"]].dropna()
    aft_sub = aft_sub[aft_sub["resid_min"] > 0]
    if len(aft_sub) >= 30:
        w_aft = WeibullAFTFitter(penalizer=1e-4).fit(aft_sub, duration_col="resid_min", event_col="terminated")
        ln_aft = LogNormalAFTFitter(penalizer=1e-4).fit(aft_sub, duration_col="resid_min", event_col="terminated")
        weib_shape = float(np.exp(w_aft.params_.loc[("rho_", "Intercept")]))
        aft_rows.append({"family": "WeibullAFT", "AIC": float(w_aft.AIC_), "weibull_shape_k": weib_shape})
        aft_rows.append({"family": "LogNormalAFT", "AIC": float(ln_aft.AIC_), "weibull_shape_k": np.nan})
    pd.DataFrame(aft_rows).to_csv(out_dir / "exp2_duration_dependence_aft.csv", index=False)

    return out_df


def run_exp3_sensitivity_grid(
    iridia_dir: Path,
    shdb_dir: Path,
    ltafdb_dir: Path,
    out_dir: Path,
    initial_records: List[RecordingRecord] | None = None,
) -> pd.DataFrame:
    checkpoint = out_dir / "exp3_sensitivity_grid.csv"
    grid_rows = pd.read_csv(checkpoint).to_dict("records") if checkpoint.exists() else []
    completed = {row["config"] for row in grid_rows}
    configs = [
        ("baseline_tau0_d0_atachNonAF", "non_af", 0.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("tau30s_whole_d0", "non_af", 30.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("tau30s_frozen_d0", "non_af", 30.0, 0.0, "frozen_endpoint", 6 * 3600.0, 360.0),
        ("tau60s_whole_d0", "non_af", 60.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("tau120s_whole_d0", "non_af", 120.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("tau300s_whole_d0", "non_af", 300.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("sym_dmin30s_tau30s", "non_af", 30.0, 30.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("sym_dmin60s_tau30s", "non_af", 30.0, 60.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("sym_dmin360s_tau30s", "non_af", 30.0, 360.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("atach_AFequiv_tau30s", "af_equiv", 30.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("atach_UNKNOWN_tau30s", "unknown", 30.0, 0.0, "whole_trajectory", 6 * 3600.0, 360.0),
        ("lookback_2h_tau30s", "non_af", 30.0, 0.0, "whole_trajectory", 2 * 3600.0, 360.0),
        ("lookback_12h_tau30s", "non_af", 30.0, 0.0, "whole_trajectory", 12 * 3600.0, 360.0),
        ("lookback_24h_multiday_tau30s", "non_af", 30.0, 0.0, "whole_trajectory", 24 * 3600.0, 360.0),
        ("landmark_15m_tau30s", "non_af", 30.0, 0.0, "whole_trajectory", 6 * 3600.0, 900.0),
        ("landmark_30m_tau30s", "non_af", 30.0, 0.0, "whole_trajectory", 6 * 3600.0, 1800.0),
    ]

    cache_recs: Dict[str, List[RecordingRecord]] = {'non_af': initial_records} if initial_records is not None else {}
    for label, atach_mode, tau_s, d_min_s, seg_mode, lb_s, lm_s in configs:
        if label in completed:
            continue
        print(f'  sensitivity {label}', flush=True)
        if atach_mode not in cache_recs:
            cache_recs[atach_mode] = load_all_three_cohorts(iridia_dir, shdb_dir, ltafdb_dir, atach_mode=atach_mode)
        ep = build_episode_table(
            cache_recs[atach_mode],
            tau_s=tau_s,
            d_min_s=d_min_s,
            seg_mode=seg_mode,
            lookback_s=lb_s,
            landmark_s=lm_s,
        )
        if ep.empty:
            grid_rows.append({"config": label, "n_elig": 0, "n_pt_elig": 0, "n_def": 0,
                              "n_pt_def": 0, "status": "no eligible episodes"})
            pd.DataFrame(grid_rows).to_csv(checkpoint, index=False)
            continue
        d_sub = ep[ep["density_defined"] == 1]
        row = {
            "config": label,
            "n_elig": len(ep),
            "n_pt_elig": int(ep["patient_id"].nunique()) if len(ep) else 0,
            "n_def": len(d_sub),
            "n_pt_def": int(d_sub["patient_id"].nunique()) if len(d_sub) else 0,
        }
        strata_coh = ["cohort"] if ep["cohort"].nunique() > 1 else None
        for tag, df_in, cols, strata, clust in [
            ("cohort_strat_D", d_sub, ["density_10", "burden_10"], strata_coh, "patient_id"),
            ("pt_strat_D", d_sub, ["density_10", "burden_10"], ["patient_id"], "patient_id"),
            ("all_ep_G", ep, ["agg_G_10", "burden_10", "prior_af_present"], strata_coh, "patient_id"),
        ]:
            try:
                fit = _fit_cox(df_in, cols, strata=strata, cluster_col=clust)
                trow = fit[fit["term"] == cols[0]].iloc[0]
                row[f"{tag}_hr"] = float(trow["hr"])
                row[f"{tag}_lo"] = float(trow["ci_lo"])
                row[f"{tag}_hi"] = float(trow["ci_hi"])
            except Exception as exc:
                row[f"{tag}_hr"] = np.nan
                row[f"{tag}_lo"] = np.nan
                row[f"{tag}_hi"] = np.nan
                row[f"{tag}_error"] = f'{type(exc).__name__}: {exc}'
        grid_rows.append(row)
        pd.DataFrame(grid_rows).to_csv(out_dir / "exp3_sensitivity_grid.csv", index=False)

    gdf = pd.DataFrame(grid_rows)
    gdf.to_csv(out_dir / "exp3_sensitivity_grid.csv", index=False)
    return gdf


def _patient_bootstrap_draws(df_eval: pd.DataFrame, horizon: float, n_boot: int, seed: int = 20261219):
    """Resample all patients within cohorts and recompute censoring weights."""
    df_eval=df_eval.reset_index(drop=True);rng=np.random.default_rng(seed)
    cohorts=[[g.index.to_numpy() for _,g in part.groupby('patient_id',sort=True)] for _,part in df_eval.groupby('cohort',sort=True)]
    times=df_eval.resid_s.to_numpy();events=df_eval.terminated.to_numpy();draws=[]
    for _ in range(n_boot):
        indices=[];targets=[];weights=[]
        for groups in cohorts:
            sample=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]);y,w=compute_ipcw_binary(times[sample],events[sample],horizon)
            indices.append(sample);targets.append(y);weights.append(w)
        draws.append((np.concatenate(indices),np.concatenate(targets),np.concatenate(weights)))
    return draws


def _ipcw_by_cohort(df: pd.DataFrame, horizon: float):
    """Estimate censoring survival separately in each cohort, preserving row order."""
    z=df.reset_index(drop=True);y=np.full(len(z),np.nan);w=np.zeros(len(z))
    for _,g in z.groupby('cohort',sort=True):
        ix=g.index.to_numpy();y[ix],w[ix]=compute_ipcw_binary(g.resid_s.to_numpy(),g.terminated.to_numpy(),horizon)
    return y,w


def _patient_cluster_bootstrap_delta(
    df_eval: pd.DataFrame,
    prob_a: str,
    prob_b: str,
    y_col: str,
    w_col: str,
    horizon_from_landmark: float,
    n_boot: int = 1000,
    seed: int = 20261219,
    draws=None,
    macro: bool = False,
) -> Dict[str, float]:
    """Patient-cluster bootstrap, recomputing censoring weights within each cohort."""
    df_eval=df_eval.reset_index(drop=True)
    if draws is None:draws=_patient_bootstrap_draws(df_eval,horizon_from_landmark,n_boot,seed)
    daucs, dbriers = [], []
    source_a=df_eval[prob_a].to_numpy();source_b=df_eval[prob_b].to_numpy()
    for index,y,w in draws:
        pa = source_a[index]
        pb = source_b[index]
        cohort_values=df_eval.cohort.to_numpy()[index]
        masks=[cohort_values==cohort for cohort in sorted(df_eval.cohort.unique())] if macro else [np.ones(len(index),dtype=bool)]
        da=[];db=[]
        for mask in masks:
            yy,ww,aaa,bbb=y[mask],w[mask],pa[mask],pb[mask]
            aa=weighted_auroc(yy,aaa,ww);ab=weighted_auroc(yy,bbb,ww)
            if not np.isfinite(aa) or not np.isfinite(ab):break
            known=(~np.isnan(yy)) & (ww>0)
            ba=float(np.sum(ww[known]*(yy[known]-aaa[known])**2)/len(yy));bb=float(np.sum(ww[known]*(yy[known]-bbb[known])**2)/len(yy))
            da.append(ab-aa);db.append(bb-ba)
        if len(da)==len(masks):daucs.append(float(np.mean(da)));dbriers.append(float(np.mean(db)))

    def _ci(arr: List[float]) -> Tuple[float, float]:
        if len(arr) < 20:
            return np.nan, np.nan
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    d_lo, d_hi = _ci(daucs)
    b_lo, b_hi = _ci(dbriers)
    return {
        "delta_auroc_ci_lo": d_lo,
        "delta_auroc_ci_hi": d_hi,
        "delta_brier_ci_lo": b_lo,
        "delta_brier_ci_hi": b_hi,
        "bootstrap_valid": len(daucs),
    }


def _patient_bootstrap_metric(df_eval: pd.DataFrame, probability: str, draws, macro: bool = False):
    """Fixed-prediction patient-bootstrap intervals for AUROC and standard Brier."""
    z=df_eval.reset_index(drop=True);prediction=z[probability].to_numpy();cohorts=z.cohort.to_numpy();aucs=[];briers=[]
    for index,y,w in draws:
        p=prediction[index];cs=cohorts[index]
        masks=[cs==cohort for cohort in sorted(z.cohort.unique())] if macro else [np.ones(len(index),dtype=bool)]
        au=[];br=[]
        for mask in masks:
            yy,ww,pp=y[mask],w[mask],p[mask];known=(~np.isnan(yy))&(ww>0)
            if not known.any():break
            auc=weighted_auroc(yy,pp,ww)
            if not np.isfinite(auc):break
            au.append(auc);br.append(float(np.sum(ww[known]*(yy[known]-pp[known])**2)/len(yy)))
        if len(au)==len(masks):aucs.append(float(np.mean(au)));briers.append(float(np.mean(br)))
    result={'bootstrap_valid':len(aucs)}
    for label,vals in [('auroc',aucs),('brier',briers)]:
        result[label+'_ci_lo']=float(np.quantile(vals,.025)) if len(vals)>=20 else np.nan
        result[label+'_ci_hi']=float(np.quantile(vals,.975)) if len(vals)>=20 else np.nan
    return result


def _varying_training_features(frame: pd.DataFrame, features: List[str]) -> List[str]:
    """Drop columns with no training-fold variation; they cannot identify a Cox coefficient."""
    return [feature for feature in features if frame[feature].nunique(dropna=False) > 1]


def run_exp4_loco_prediction(
    ep_df: pd.DataFrame,
    out_dir: Path,
    clock: str = "clockB",
    subset_name: str = "ALL_EPISODES",
    horizon_s: float = 3600.0,
    landmark_s: float = 360.0,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """
    Leave-One-Cohort-Out (LOCO) validation across IRIDIA-AF, SHDB-AF, LTAFDB
    using IPCW-weighted L2 Logistic Regression and penalized CoxPH survival models.
    Reports both per-cohort and pooled IPCW metrics with patient-cluster bootstrap 95% CIs.
    """
    df = ep_df.copy()
    if subset_name == "DENSITY_DEFINED_ONLY":
        df = df[df["density_defined"] == 1].copy()

    h_from_lm = horizon_s if clock == "clockB" else max(60.0, horizon_s - landmark_s)
    suffix = "clockB" if clock == "clockB" else "clockA"
    tag_h = f"{int(round(horizon_s / 60.0))}m" if horizon_s < 3600 else f"{int(round(horizon_s / 3600.0))}h"

    df["density_zero_filled"] = df["density"].fillna(0.0)
    df["has_prior_res"] = (df[f"n_prior_resolved_{suffix}"] > 0).astype(float)

    feature_sets = {
        "M0_burden_only": ["burden", "prior_af_present"],
        "M1_burden_plus_density": ["burden", "prior_af_present", "density_zero_filled"],
        "M2_burden_plus_aggG": ["burden", "prior_af_present", "aggregation_G"],
        "M3_conventional_history": ["burden", "prior_af_present", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min"],
        "M7_conventional_history_plus_density": ["burden", "prior_af_present", "log1p_n_runs", "log1p_prev_dur_min", "log1p_iei_min", "density_zero_filled"],
        "M4_history_plus_causal_counts": [
            "burden",
            "prior_af_present",
            "log1p_n_runs",
            "log1p_prev_dur_min",
            "log1p_iei_min",
            f"n_prior_term_{suffix}",
            f"n_prior_nonterm_{suffix}",
            f"prior_term_rate_shrunk_{suffix}",
            "has_prior_res",
        ],
        "M5_M4_plus_density": [
            "burden",
            "prior_af_present",
            "log1p_n_runs",
            "log1p_prev_dur_min",
            "log1p_iei_min",
            f"n_prior_term_{suffix}",
            f"n_prior_nonterm_{suffix}",
            f"prior_term_rate_shrunk_{suffix}",
            "has_prior_res",
            "density_zero_filled",
        ],
        "M6_M4_plus_aggG_recency": [
            "burden",
            "prior_af_present",
            "log1p_n_runs",
            "log1p_prev_dur_min",
            "log1p_iei_min",
            f"n_prior_term_{suffix}",
            f"n_prior_nonterm_{suffix}",
            f"prior_term_rate_shrunk_{suffix}",
            "has_prior_res",
            "aggregation_G",
            "recency_1h",
        ],
    }

    cohorts = ["IRIDIA-AF", "SHDB-AF", "LTAFDB"]
    pred_frames = []
    omitted_features = []

    for held_out in cohorts:
        tr = df[df["cohort"] != held_out].copy()
        te = df[df["cohort"] == held_out].copy()

        y_tr, w_tr = _ipcw_by_cohort(tr, h_from_lm)
        y_te, w_te = _ipcw_by_cohort(te, h_from_lm)
        tr["y_ipcw"], tr["w_ipcw"] = y_tr, w_tr
        te["y_ipcw"], te["w_ipcw"] = y_te, w_te

        tr_valid = tr[tr["y_ipcw"].notna() & (tr["w_ipcw"] > 0)].copy()

        for mname, fcols in feature_sets.items():
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=2000))])
            pipe.fit(tr_valid[fcols].values, tr_valid["y_ipcw"].values.astype(int), clf__sample_weight=tr_valid["w_ipcw"].values)
            te[f"prob_lr_{mname}"] = pipe.predict_proba(te[fcols].values)[:, 1]

            cox_cols = _varying_training_features(tr, fcols)
            if not cox_cols:
                raise ValueError(f"No varying Cox predictors in {held_out}, {mname}")
            omitted_features.append({"held_out": held_out, "model": mname,
                                     "constant_features": ",".join(c for c in fcols if c not in cox_cols)})
            cph_df = tr[["resid_s", "terminated"] + cox_cols].copy()
            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(cph_df, duration_col="resid_s", event_col="terminated")
            surv_h = cph.predict_survival_function(te[cox_cols], times=[h_from_lm]).iloc[0].values
            te[f"prob_cox_{mname}"] = np.clip(1.0 - surv_h, 1e-5, 1.0 - 1e-5)

        pred_frames.append(te)

    eval_df = pd.concat(pred_frames, ignore_index=True)
    pd.DataFrame(omitted_features).to_csv(out_dir / f"exp4_constant_cox_features_{subset_name}_{clock}_{tag_h}.csv", index=False)
    eval_df.to_parquet(out_dir / f"exp4_loco_predictions_{subset_name}_{clock}_{tag_h}.parquet", index=False)

    metric_rows = []
    for fam in ["lr", "cox"]:
        for mname in feature_sets.keys():
            pcol = f"prob_{fam}_{mname}"
            for scope in cohorts + ["POOLED"]:
                sub = eval_df if scope == "POOLED" else eval_df[eval_df["cohort"] == scope]
                auc = weighted_auroc(sub["y_ipcw"].values, sub[pcol].values, sub["w_ipcw"].values)
                cal = weighted_brier_and_calibration(sub["y_ipcw"].values, sub[pcol].values, sub["w_ipcw"].values)
                row = {
                    "subset": subset_name,
                    "clock": clock,
                    "horizon": tag_h,
                    "family": fam,
                    "model": mname,
                    "scope": scope,
                    "n_eval_uncensored": int(sub["y_ipcw"].notna().sum()),
                    "n_censored_lt_h": int(sub["y_ipcw"].isna().sum()),
                    "ipcw_auroc": auc,
                }
                row.update(cal)
                metric_rows.append(row)

    # Keep the equal-cohort mean separate from pooled episode discrimination.
    metric_frame=pd.DataFrame(metric_rows);macro_rows=[]
    for (fam,model),g in metric_frame[metric_frame.scope.isin(cohorts)].groupby(['family','model']):
        row={'subset':subset_name,'clock':clock,'horizon':tag_h,'family':fam,'model':model,'scope':'MACRO','n_eval_uncensored':int(g.n_eval_uncensored.sum()),'n_censored_lt_h':int(g.n_censored_lt_h.sum()),'calibration_status':'mean_of_cohort_calibrations'}
        for key in ['ipcw_auroc','ipcw_brier','ipcw_brier_normalized','ipcw_bss','weighted_prevalence','oe_ratio','cal_intercept','cal_slope']:
            row[key]=float(g[key].mean()) if len(g)==len(cohorts) and g[key].notna().all() else np.nan
        macro_rows.append(row)
    metric_rows.extend(macro_rows)

    boot_rows = []
    pairs = [
        ("M3_conventional_history", "M7_conventional_history_plus_density"),
        ("M3_conventional_history", "M4_history_plus_causal_counts"),
        ("M0_burden_only", "M4_history_plus_causal_counts"),
        ("M0_burden_only", "M1_burden_plus_density"),
        ("M0_burden_only", "M2_burden_plus_aggG"),
        ("M4_history_plus_causal_counts", "M5_M4_plus_density"),
        ("M4_history_plus_causal_counts", "M6_M4_plus_aggG_recency"),
    ]
    scopes={scope:(eval_df if scope=='POOLED' else eval_df[eval_df.cohort==scope]).reset_index(drop=True) for scope in cohorts+['POOLED']}
    bootstrap_draws={scope:_patient_bootstrap_draws(sub,h_from_lm,n_boot) for scope,sub in scopes.items()}
    scopes['MACRO']=scopes['POOLED'];bootstrap_draws['MACRO']=bootstrap_draws['POOLED']
    for row in metric_rows:
        scope=row['scope'];pcol=f"prob_{row['family']}_{row['model']}"
        row.update(_patient_bootstrap_metric(scopes[scope],pcol,bootstrap_draws[scope],macro=scope=='MACRO'))
    for fam in ["lr", "cox"]:
        for ma, mb in pairs:
            pa, pb = f"prob_{fam}_{ma}", f"prob_{fam}_{mb}"
            for scope in cohorts + ["MACRO", "POOLED"]:
                sub = scopes[scope]
                parts=[scopes[c] for c in cohorts] if scope=='MACRO' else [sub]
                auc_a = float(np.mean([weighted_auroc(v.y_ipcw.values,v[pa].values,v.w_ipcw.values) for v in parts]))
                auc_b = float(np.mean([weighted_auroc(v.y_ipcw.values,v[pb].values,v.w_ipcw.values) for v in parts]))
                ba = float(np.mean([weighted_brier_and_calibration(v.y_ipcw.values,v[pa].values,v.w_ipcw.values)['ipcw_brier'] for v in parts]))
                bb = float(np.mean([weighted_brier_and_calibration(v.y_ipcw.values,v[pb].values,v.w_ipcw.values)['ipcw_brier'] for v in parts]))
                ci = _patient_cluster_bootstrap_delta(sub, pa, pb, "y_ipcw", "w_ipcw", h_from_lm, n_boot=n_boot, draws=bootstrap_draws[scope], macro=scope=='MACRO')
                boot_rows.append(
                    {
                        "subset": subset_name,
                        "clock": clock,
                        "horizon": tag_h,
                        "family": fam,
                        "scope": scope,
                        "base_model": ma,
                        "new_model": mb,
                        "auroc_base": auc_a,
                        "auroc_new": auc_b,
                        "delta_auroc": auc_b - auc_a,
                        "brier_base": ba,
                        "brier_new": bb,
                        "delta_brier": bb - ba,
                        **ci,
                    }
                )

    mdf = pd.DataFrame(metric_rows)
    bdf = pd.DataFrame(boot_rows)
    mdf.to_csv(out_dir / f"exp4_loco_metrics_{subset_name}_{clock}_{tag_h}.csv", index=False)
    bdf.to_csv(out_dir / f"exp4_loco_bootstrap_deltas_{subset_name}_{clock}_{tag_h}.csv", index=False)
    return mdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-data AF Density Scientific Audit Suite")
    parser.add_argument("--iridia-dir", type=Path, required=True)
    parser.add_argument("--shdb-dir", type=Path, required=True)
    parser.add_argument("--ltafdb-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/audit_v2"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="Reuse complete prediction outputs from this audit run")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("[1/5] Loading real IRIDIA-AF, SHDB-AF v1.0.1, and LTAFDB cohorts...")
    records = load_all_three_cohorts(args.iridia_dir, args.shdb_dir, args.ltafdb_dir, atach_mode="non_af")

    print("[2/5] Building parity (tau=0 s) and primary sustained-termination (tau=30 s) episode tables...")
    ep_tau0 = build_episode_table(records, tau_s=0.0, d_min_s=0.0, seg_mode="whole_trajectory")
    ep_tau30 = build_episode_table(records, tau_s=30.0, d_min_s=0.0, seg_mode="whole_trajectory")
    ep_tau0.to_parquet(args.out_dir / "episodes_real_tau0s.parquet", index=False)
    ep_tau30.to_parquet(args.out_dir / "episodes_real_tau30s.parquet", index=False)

    print("[3/5] Running Exp 1 (Denominators & Missingness) and Exp 2 (Cox Audit & Leakage)...")
    exp1_tau0 = run_exp1_denominators(records, ep_tau0, args.out_dir)
    run_exp2_cox_audit(ep_tau0, args.out_dir)

    tau30_dir = args.out_dir / "tau30s_primary"
    tau30_dir.mkdir(exist_ok=True)
    exp1_tau30 = run_exp1_denominators(records, ep_tau30, tau30_dir)
    run_exp2_cox_audit(ep_tau30, tau30_dir)

    print("[4/5] Running Exp 3 (Measurement, Segmentation & Multi-Lookback Sensitivity Grid)...")
    run_exp3_sensitivity_grid(args.iridia_dir, args.shdb_dir, args.ltafdb_dir, args.out_dir, initial_records=records)

    print("[5/5] Running Exp 4 (Leak-Free IPCW LOCO Benchmarks across 1 h, 2 h, 4 h, 6 h horizons)...")
    def prediction(ep, directory, clock, subset, horizon):
        tag = f"{subset}_{clock}_{int(round(horizon / 3600.0))}h"
        metric_path = directory / f"exp4_loco_metrics_{tag}.csv"
        delta_path = directory / f"exp4_loco_bootstrap_deltas_{tag}.csv"
        pred_path = directory / f"exp4_loco_predictions_{tag}.parquet"
        if args.resume and metric_path.exists() and delta_path.exists() and pred_path.exists():
            metrics, deltas = pd.read_csv(metric_path), pd.read_csv(delta_path)
            if len(metrics) == 80 and len(deltas) == 70 and metrics.bootstrap_valid.max() == args.n_boot and deltas.bootstrap_valid.max() == args.n_boot:
                print(f"  reusing completed {tag} in {directory}", flush=True)
                return
        print(f"  prediction {tag} in {directory}", flush=True)
        run_exp4_loco_prediction(ep, directory, clock=clock, subset_name=subset, horizon_s=horizon, n_boot=args.n_boot)

    prediction(ep_tau0, args.out_dir, "clockB", "ALL_EPISODES", 3600.0)
    prediction(ep_tau0, args.out_dir, "clockA", "ALL_EPISODES", 3600.0)
    prediction(ep_tau0, args.out_dir, "clockB", "DENSITY_DEFINED_ONLY", 3600.0)
    prediction(ep_tau30, tau30_dir, "clockB", "ALL_EPISODES", 3600.0)

    # Multi-horizon clinical-scale sensitivity (2 h, 4 h, 6 h) on primary tau=30 s dataset
    for h_sec in [7200.0, 14400.0, 21600.0]:
        ep_h = build_episode_table(records, tau_s=30.0, d_min_s=0.0, seg_mode="whole_trajectory", horizon_s=h_sec)
        prediction(ep_h, tau30_dir, "clockB", "ALL_EPISODES", h_sec)

    summary_md = [
        "# Real-Data AF Density Scientific Audit Summary",
        "",
        "## Raw-annotation baseline (tau = 0 s)",
        "Raw annotations and per-file calibration exclusions use different rules from the original beat-harmonized timeline; their episode counts are not expected to match.",
        f"- Total recordings loaded: {exp1_tau0['ALL']['n_recordings']} (Target abstract: 349)",
        f"- Total unique patients loaded: {exp1_tau0['ALL']['n_patients_total']} (Target abstract: 329)",
        f"- Eligible episodes (>6 min + 6 h lookback): {exp1_tau0['ALL']['n_ep_eligible']} across {exp1_tau0['ALL']['n_pt_eligible']} patients (Target abstract: 618 / 201)",
        f"- Density-defined episodes: {exp1_tau0['ALL']['n_ep_density_def']} across {exp1_tau0['ALL']['n_pt_density_def']} patients (Target abstract: 452 / 106)",
        f"- Max abs difference from signed-integral bug check: {exp1_tau0['ALL']['signed_bug_max_abs_diff']:.6f}",
        "- The separate canonical replay reproduces all 618 original onsets; see `canonical_episode_parity.csv` and `00_repo_forensic_report.md`.",
        "",
        "## Primary Sustained-Termination Check (tau = 30 s)",
        f"- Eligible episodes: {exp1_tau30['ALL']['n_ep_eligible']} across {exp1_tau30['ALL']['n_pt_eligible']} patients",
        f"- Density-defined episodes: {exp1_tau30['ALL']['n_ep_density_def']} across {exp1_tau30['ALL']['n_pt_density_def']} patients",
        "",
        "## Output Artifacts Generated",
        "- `exp1_denominators_missingness_audit.csv`",
        "- `exp2_cox_models_audit.csv`, `exp2_collinearity_vif.csv`, `exp2_duration_dependence_aft.csv`",
        "- `exp3_sensitivity_grid.csv`",
        "- `exp4_loco_metrics_*.csv` and `exp4_loco_bootstrap_deltas_*.csv`",
        "- `tau30s_primary/` (parallel sustained-termination + 2 h / 4 h / 6 h multi-horizon outputs)",
        "- `RESULTS_AND_INTERPRETATION.md` contains the reconciled interpretation and limits.",
        "- `HRS_WORKING_ABSTRACT.md`, `FIGURE_INPUT_NOTES.md`, and `HRS_SUBMISSION_NOTES.md` are for author review.",
    ]
    (args.out_dir / "FINAL_AUDIT_SUMMARY.md").write_text("\n".join(summary_md), encoding="utf-8")
    print("DONE. Inspect outputs/audit_v2/FINAL_AUDIT_SUMMARY.md and all CSV artifacts.")


if __name__ == "__main__":
    main()
