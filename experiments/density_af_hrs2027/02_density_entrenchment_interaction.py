#!/usr/bin/env python3
"""Experiment 2: Density and early AF entrenchment (density-by-elapsed-duration interaction)."""

from __future__ import annotations

from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from patsy import dmatrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
# Elapsed duration bins from 6 min onward (in seconds)
T_BINS = [360.0, 900.0, 1800.0, 3600.0, 7200.0, 14400.0, 28800.0, 86400.0]


def expand_elapsed_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Expand 6-min landmark episodes into person-interval rows across elapsed AF duration."""
    rows = []
    for idx, r in enumerate(df.itertuples(index=False)):
        dur = float(r.dur_sec)
        term = bool(r.terminated)
        for b_idx, (t0, t1) in enumerate(zip(T_BINS[:-1], T_BINS[1:])):
            if dur <= t0:
                break
            dt = min(dur, t1) - t0
            if dt <= 1e-6:
                continue
            ev = int(term and (dur <= t1 + 1e-6))
            w_bin = 1.0 if (ev == 1 or dur >= t1 - 1e-6) else max(dt / (t1 - t0), 1e-3)
            t_mid = 0.5 * (t0 + t1)  # Fixed bin midpoint (zero leakage of event time)
            rows.append(
                dict(
                    ep_idx=idx,
                    patient=r.patient,
                    cohort=r.cohort,
                    bin_idx=b_idx,
                    t0=t0,
                    t1=t1,
                    log_t=float(np.log(t_mid / 360.0)),
                    dt_hours=float(dt / 3600.0),
                    event=ev,
                    w_bin=w_bin,
                    burden=float(r.burden),
                    density=float(r.density),
                )
            )
    return pd.DataFrame(rows)


def make_design(edf: pd.DataFrame, interaction: bool) -> np.ndarray:
    coh_d = np.column_stack([
        (edf["cohort"].to_numpy() == "LTAFDB").astype(float),
        (edf["cohort"].to_numpy() == "SHDB").astype(float),
    ])
    log_t = edf["log_t"].to_numpy(float)
    log_t2 = log_t ** 2
    b = edf["burden"].to_numpy(float)
    b2 = b ** 2
    d = edf["density"].to_numpy(float)
    d2 = d ** 2
    cols = [log_t, log_t2, coh_d, b, b2, d, d2]
    if interaction:
        cols.extend([d * log_t, d2 * log_t])
    return np.column_stack(cols)


def eval_discrete_cv(edf: pd.DataFrame, split_type: str) -> list[dict]:
    """Evaluate No-Interaction vs Interaction vs LightGBM under grouped CV / leave-one-cohort-out."""
    out_rows = []
    if split_type == "leave_one_cohort_out":
        splits = [(coh, edf["cohort"] != coh, edf["cohort"] == coh) for coh in ["IRIDIA", "SHDB", "LTAFDB"]]
    else:
        gkf = GroupKFold(n_splits=5)
        splits = []
        for f_idx, (tr, te) in enumerate(gkf.split(edf, edf["event"], groups=edf["patient"])):
            tr_m = np.zeros(len(edf), dtype=bool)
            te_m = np.zeros(len(edf), dtype=bool)
            tr_m[tr] = True
            te_m[te] = True
            splits.append((f"fold_{f_idx}", tr_m, te_m))

    for fold_name, tr_m, te_m in splits:
        tr_df = edf[tr_m]
        te_df = edf[te_m]
        y_tr = tr_df["event"].to_numpy(int)
        w_tr = tr_df["w_bin"].to_numpy(float)
        y_te = te_df["event"].to_numpy(int)
        w_te = te_df["w_bin"].to_numpy(float)

        for m_name, inter in [("NoInteraction_SplineLogit", False), ("DensityXDuration_SplineLogit", True)]:
            X_tr = make_design(tr_df, inter)
            X_te = make_design(te_df, inter)
            clf = LogisticRegression(C=5.0, max_iter=1000)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
            p_te = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
            ll = float(-log_loss(y_te, p_te, sample_weight=w_te))
            brier = float(np.average((y_te - p_te) ** 2, weights=w_te))
            auc = float(roc_auc_score(y_te, p_te, sample_weight=w_te)) if len(np.unique(y_te)) > 1 else np.nan
            out_rows.append(
                dict(
                    row_type="cv_model_comparison",
                    split_type=split_type,
                    fold=fold_name,
                    model=m_name,
                    n_intervals=len(te_df),
                    n_events=int(y_te.sum()),
                    heldout_loglik=ll,
                    heldout_brier=brier,
                    heldout_auroc=auc,
                )
            )

        # LightGBM discrete-time survival comparator
        feat_cols = ["log_t", "burden", "density"]
        X_tr_g = np.column_stack([
            tr_df[feat_cols].to_numpy(float),
            (tr_df["cohort"].to_numpy() == "LTAFDB").astype(float),
            (tr_df["cohort"].to_numpy() == "SHDB").astype(float),
        ])
        X_te_g = np.column_stack([
            te_df[feat_cols].to_numpy(float),
            (te_df["cohort"].to_numpy() == "LTAFDB").astype(float),
            (te_df["cohort"].to_numpy() == "SHDB").astype(float),
        ])
        gbm = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            min_child_samples=25,
            subsample=0.8,
            random_state=SEED,
            verbose=-1,
        )
        gbm.fit(X_tr_g, y_tr, sample_weight=w_tr)
        p_te_g = np.clip(gbm.predict_proba(X_te_g)[:, 1], 1e-6, 1 - 1e-6)
        out_rows.append(
            dict(
                row_type="cv_model_comparison",
                split_type=split_type,
                fold=fold_name,
                model="LightGBM_DiscreteSurvival",
                n_intervals=len(te_df),
                n_events=int(y_te.sum()),
                heldout_loglik=float(-log_loss(y_te, p_te_g, sample_weight=w_te)),
                heldout_brier=float(np.average((y_te - p_te_g) ** 2, weights=w_te)),
                heldout_auroc=float(roc_auc_score(y_te, p_te_g, sample_weight=w_te)) if len(np.unique(y_te)) > 1 else np.nan,
            )
        )
    return out_rows


def run_experiment2() -> None:
    lm = pd.read_csv(OUT_DIR / "density_af_landmark_manifest.csv")
    df6_def = lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True)
    edf = expand_elapsed_bins(df6_def)

    results = []

    # 1. Held-out CV comparison (Interaction vs No-Interaction vs LightGBM)
    for st in ["patient_5fold_cv", "leave_one_cohort_out"]:
        cv_rows = eval_discrete_cv(edf, st)
        results.extend(cv_rows)

    # 2. Landmark-specific Cox HRs at 6, 30, 60, 120 minutes
    for lm_min in [6, 30, 60, 120]:
        sub_all = lm[lm["landmark_min"] == lm_min].copy().reset_index(drop=True)
        sub_def = sub_all[sub_all["status"] == "defined"].copy().reset_index(drop=True)
        if len(sub_def) >= 20 and sub_def["terminated"].sum() >= 10:
            sub_def["burden_10"] = sub_def["burden"] * 10.0
            sub_def["density_10"] = sub_def["density"] * 10.0
            cph = CoxPHFitter(penalizer=1e-3)
            cph.fit(
                sub_def[["remaining_sec", "terminated", "patient", "cohort", "burden_10", "density_10"]],
                duration_col="remaining_sec",
                event_col="terminated",
                strata=["cohort"],
                cluster_col="patient",
                robust=True,
            )
            hr = float(np.exp(cph.params_["density_10"]))
            ci = cph.confidence_intervals_.loc["density_10"]
            results.append(
                dict(
                    row_type="landmark_specific_hr",
                    landmark_min=lm_min,
                    n_episodes=len(sub_def),
                    n_patients=int(sub_def["patient"].nunique()),
                    n_events=int(sub_def["terminated"].sum()),
                    density_hr_per_010=hr,
                    density_ci_low=float(np.exp(ci.iloc[0])),
                    density_ci_high=float(np.exp(ci.iloc[1])),
                    density_p=float(cph.summary.loc["density_10", "p"]),
                )
            )

    # 3. Density-by-Duration Response Surface (conditional 1-hour termination prob
    #    starting at elapsed t_min = [6, 15, 30, 60, 120, 240] across density levels)
    # Fit full discrete-time interaction model on edf
    X_full = make_design(edf, interaction=True)
    clf_full = LogisticRegression(C=5.0, max_iter=1000)
    clf_full.fit(X_full, edf["event"].to_numpy(int), sample_weight=edf["w_bin"].to_numpy(float))

    # To convert bin hazard to standardized 1-hour conditional termination probability
    # starting at t0_min, integrate hazard over [t0_sec, t0_sec + 3600] using 4 sub-steps (15m each)
    b_med = float(df6_def["burden"].median())
    t_eval_mins = [6, 15, 30, 60, 120, 240]
    d_evals = [0.20, 0.35, 0.50, 0.65, 0.80, 0.90]
    coh_props = df6_def["cohort"].value_counts(normalize=True).to_dict()

    def predict_surface(clf_obj):
        surf = []
        for t_m in t_eval_mins:
            t_sec = t_m * 60.0
            at_risk = df6_def[df6_def["dur_sec"] >= t_sec]
            for d_v in d_evals:
                # Local empirical support near (t >= t_sec, density within +/-0.15)
                near_n = int(((at_risk["density"] - d_v).abs() <= 0.15).sum())
                # Compute 1h conditional termination prob averaged over cohort mix
                p_coh = 0.0
                for coh_name, w_c in coh_props.items():
                    # 4 sub-intervals of 900s each -> approximate bin hazard scaled to 900s
                    surv_1h = 1.0
                    for step_k in range(4):
                        tk_mid = t_sec + (step_k + 0.5) * 900.0
                        # Find which T_BINS bin tk_mid falls into to scale dt / bin_width
                        b_idx = int(np.searchsorted(T_BINS[1:], tk_mid, side="right"))
                        b_idx = min(b_idx, len(T_BINS) - 2)
                        bin_w = T_BINS[b_idx + 1] - T_BINS[b_idx]
                        tmp = pd.DataFrame({
                            "log_t": [float(np.log(tk_mid / 360.0))],
                            "cohort": [coh_name],
                            "burden": [b_med],
                            "density": [d_v],
                        })
                        h_bin = float(clf_obj.predict_proba(make_design(tmp, True))[:, 1][0])
                        # Convert bin probability to constant-rate hazard over bin_w, then 900s step
                        rate = -np.log(max(1.0 - h_bin, 1e-6)) / bin_w
                        surv_1h *= float(np.exp(-rate * 900.0))
                    p_coh += w_c * (1.0 - surv_1h)
                surf.append((t_m, d_v, len(at_risk), near_n, p_coh))
        return surf

    pt_surf = predict_surface(clf_full)

    # Patient-cluster bootstrap for surface uncertainty
    rng = np.random.default_rng(SEED)
    patients = df6_def["patient"].unique()
    ep_by_pt = {p: np.where(df6_def["patient"].to_numpy() == p)[0] for p in patients}
    edf_by_ep = {ep: edf[edf["ep_idx"] == ep] for ep in range(len(df6_def))}

    boot_vals = np.zeros((N_BOOT, len(pt_surf)), dtype=float)
    for b in range(N_BOOT):
        s_pts = rng.choice(patients, size=len(patients), replace=True)
        s_eps = np.concatenate([ep_by_pt[p] for p in s_pts])
        bdf = pd.concat([edf_by_ep[ep] for ep in s_eps], ignore_index=True)
        try:
            clf_b = LogisticRegression(C=5.0, max_iter=500)
            clf_b.fit(make_design(bdf, True), bdf["event"].to_numpy(int), sample_weight=bdf["w_bin"].to_numpy(float))
            b_surf = predict_surface(clf_b)
            boot_vals[b] = [x[4] for x in b_surf]
        except Exception:
            boot_vals[b] = np.nan

    for k, (t_m, d_v, n_risk, near_n, p_val) in enumerate(pt_surf):
        valid = boot_vals[:, k]
        valid = valid[np.isfinite(valid)]
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5]) if len(valid) >= 20 else (np.nan, np.nan)
        results.append(
            dict(
                row_type="response_surface",
                elapsed_min=t_m,
                density_eval=d_v,
                burden_median=b_med,
                n_at_risk=n_risk,
                local_support_n=near_n,
                empirically_supported=bool(near_n >= 8),
                cond_1h_term_prob=float(p_val),
                prob_ci_low=float(ci_lo),
                prob_ci_high=float(ci_hi),
            )
        )

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "density_duration_interactions.csv", index=False)

    print("=== Experiment 2: Density x Elapsed Duration Entrenchment ===")
    cv_sum = (
        res_df[res_df["row_type"] == "cv_model_comparison"]
        .groupby(["split_type", "model"])[["heldout_loglik", "heldout_brier", "heldout_auroc"]]
        .mean()
    )
    print("\nHeld-out CV comparison (mean across folds):")
    print(cv_sum.to_string())
    print("\nLandmark-specific Cox HRs (per +0.10 density, burden-adjusted):")
    print(res_df[res_df["row_type"] == "landmark_specific_hr"][["landmark_min", "n_episodes", "n_patients", "density_hr_per_010", "density_ci_low", "density_ci_high", "density_p"]].to_string(index=False))
    print("\nResponse surface (empirically supported cells, 6 min vs 60 min vs 240 min):")
    surf_sub = res_df[(res_df["row_type"] == "response_surface") & (res_df["elapsed_min"].isin([6, 60, 240])) & (res_df["density_eval"].isin([0.20, 0.50, 0.80]))]
    print(surf_sub[["elapsed_min", "density_eval", "local_support_n", "empirically_supported", "cond_1h_term_prob", "prob_ci_low", "prob_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    run_experiment2()
