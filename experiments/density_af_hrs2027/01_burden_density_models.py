#!/usr/bin/env python3
"""Experiment 1: Burden-conditioned density-termination relationship."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from patsy import dmatrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]  # 0-5m, 5-15m, 15-30m, 30-60m after landmark


def compute_ipcw_weights(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute IPCW weights and binary outcome y_h for horizon=3600s."""
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    # Censoring indicator: 1 if censored before horizon
    c_event = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter()
    km.fit(t, event_observed=c_event.astype(int))

    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        if c_event[i]:
            w[i] = 0.0
        else:
            t_eval = t[i] if y[i] == 1.0 else horizon
            g_t = float(km.predict(t_eval))
            w[i] = 1.0 / max(g_t, 0.05)
    # Normalize weights to sum to number of non-censored
    pos = w > 0
    if pos.any():
        w[pos] = w[pos] * (pos.sum() / w[pos].sum())
    return y, w


def expand_discrete_bins(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Expand episode rows into discrete-time person-interval rows over [0, 3600]s after landmark."""
    rows = []
    for idx, r in enumerate(df.itertuples(index=False)):
        rem = float(r.remaining_sec)
        term = bool(r.terminated)
        for b_idx, (b0, b1) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
            if rem <= b0:
                break
            dt = min(rem, b1) - b0
            if dt <= 1e-6:
                continue
            ev = int(term and (rem <= b1 + 1e-6))
            # If censored strictly before b1, weight by fraction of bin observed
            w_bin = 1.0 if (ev == 1 or rem >= b1 - 1e-6) else max(dt / (b1 - b0), 1e-3)
            rec = {
                "_row_idx": idx,
                "patient": r.patient,
                "cohort": r.cohort,
                "bin": b_idx,
                "event": ev,
                "w_bin": w_bin,
            }
            for c in feature_cols:
                rec[c] = getattr(r, c)
            rows.append(rec)
    return pd.DataFrame(rows)


def fit_discrete_logit(
    df: pd.DataFrame,
    design_cols: list[str],
    X_mat: np.ndarray,
    C_reg: float = 10.0,
) -> tuple[LogisticRegression, np.ndarray]:
    """Fit discrete-time logistic hazard with bin indicators + cohort indicators."""
    # Expand indices
    exp_df = expand_discrete_bins(df, [])
    idx = exp_df["_row_idx"].to_numpy(int)
    bins = pd.get_dummies(exp_df["bin"], prefix="bin", drop_first=False, dtype=float).to_numpy()
    cohs = pd.get_dummies(exp_df["cohort"], prefix="coh", drop_first=True, dtype=float).to_numpy()
    X_exp = np.hstack([bins, cohs, X_mat[idx]])
    y_exp = exp_df["event"].to_numpy(int)
    w_exp = exp_df["w_bin"].to_numpy(float)

    clf = LogisticRegression(C=C_reg, max_iter=1000, solver="lbfgs")
    clf.fit(X_exp, y_exp, sample_weight=w_exp)
    return clf, X_exp


def predict_1h_prob_discrete(
    clf: LogisticRegression,
    cohorts: pd.Series,
    X_mat: np.ndarray,
    cohort_levels: list[str],
) -> np.ndarray:
    """Predict cumulative 1-hour termination probability = 1 - prod_b (1 - h_b)."""
    n = len(X_mat)
    n_bins = len(BIN_EDGES) - 1
    surv = np.ones(n, dtype=float)
    coh_dummies = np.zeros((n, max(0, len(cohort_levels) - 1)), dtype=float)
    for j, c_name in enumerate(cohort_levels[1:]):
        coh_dummies[:, j] = (cohorts.to_numpy() == c_name).astype(float)

    for b_idx in range(n_bins):
        bin_mat = np.zeros((n, n_bins), dtype=float)
        bin_mat[:, b_idx] = 1.0
        Xb = np.hstack([bin_mat, coh_dummies, X_mat])
        hb = clf.predict_proba(Xb)[:, 1]
        surv *= (1.0 - hb)
    return 1.0 - surv


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["density_10"] = out["density"].fillna(0.0) * 10.0
    out["burden_10"] = out["burden"] * 10.0
    out["is_zero_af"] = (out["status"] == "zero_af_burden").astype(float)
    out["log_runs"] = np.log1p(out["runs"].fillna(0.0))
    out["log_recency"] = np.log1p(out["recency_sec"].fillna(21600.0))
    out["longest_share_fill"] = out["longest_share"].fillna(0.0)
    out["log_last_dur"] = np.log1p(out["last_af_dur_sec"].fillna(0.0))
    return out


def fit_cox_model(df: pd.DataFrame, cols: list[str], strata_col: str = "cohort") -> CoxPHFitter:
    work = df[["remaining_sec", "terminated", "patient", strata_col] + cols].copy()
    cph = CoxPHFitter(penalizer=1e-3)
    cph.fit(
        work,
        duration_col="remaining_sec",
        event_col="terminated",
        strata=[strata_col],
        cluster_col="patient",
        robust=True,
    )
    return cph


def run_experiment1() -> None:
    lm = pd.read_csv(OUT_DIR / "density_af_landmark_manifest.csv")
    df6 = lm[lm["landmark_min"] == 6].copy().reset_index(drop=True)
    df6 = prepare_features(df6)

    df_def = df6[df6["status"] == "defined"].copy().reset_index(drop=True)
    y_def, w_def = compute_ipcw_weights(df_def, 3600.0)
    y_all, w_all = compute_ipcw_weights(df6, 3600.0)

    results = []

    # ------------------------------------------------------------------
    # Part 1: 5 Nested Cox Models + Discrete-Time Spline Survival
    # ------------------------------------------------------------------
    for track_name, sub, y_w, w_ipcw, extra_zero in [
        ("defined_density_only", df_def, y_def, w_def, []),
        ("all_eligible_with_zero_af", df6, y_all, w_all, ["is_zero_af"]),
    ]:
        specs = {
            "M1_duration_only": extra_zero,
            "M2_duration_plus_burden": extra_zero + ["burden_10"],
            "M3_duration_plus_burden_density": extra_zero + ["burden_10", "density_10"],
            "M4_duration_plus_conv_history": extra_zero + ["burden_10", "log_runs", "log_recency", "longest_share_fill", "log_last_dur"],
            "M5_duration_plus_conv_history_density": extra_zero + ["burden_10", "log_runs", "log_recency", "longest_share_fill", "log_last_dur", "density_10"],
        }

        for m_name, cols in specs.items():
            if len(cols) == 0:
                # Null Cox partial likelihood / discrete logit with bin+cohort only
                X_empty = np.zeros((len(sub), 0), dtype=float)
                coh_levels = sorted(sub["cohort"].unique().tolist())
                clf, _ = fit_discrete_logit(sub, [], X_empty)
                p1h = predict_1h_prob_discrete(clf, sub["cohort"], X_empty, coh_levels)
                mask = w_ipcw > 0
                brier = float(np.average((y_w[mask] - p1h[mask]) ** 2, weights=w_ipcw[mask]))
                auroc = float(roc_auc_score(y_w[mask], p1h[mask], sample_weight=w_ipcw[mask]))
                results.append(
                    dict(
                        row_type="nested_model",
                        track=track_name,
                        model=m_name,
                        n_episodes=len(sub),
                        n_patients=int(sub["patient"].nunique()),
                        n_events=int(sub["terminated"].sum()),
                        density_hr_per_010=np.nan,
                        density_ci_low=np.nan,
                        density_ci_high=np.nan,
                        density_p=np.nan,
                        cox_loglik=np.nan,
                        discrete_1h_auroc=auroc,
                        discrete_1h_ipcw_brier=brier,
                        notes="Baseline elapsed-duration hazard only",
                    )
                )
                continue

            cph = fit_cox_model(sub, cols)
            if "density_10" in cols:
                hr = float(np.exp(cph.params_["density_10"]))
                ci = cph.confidence_intervals_.loc["density_10"]
                ci_lo, ci_hi = float(np.exp(ci.iloc[0])), float(np.exp(ci.iloc[1]))
                pval = float(cph.summary.loc["density_10", "p"])
            else:
                hr = ci_lo = ci_hi = pval = np.nan

            # Also fit discrete-time spline survival (natural cubic splines for burden/density)
            if "density_10" in cols:
                b_sp = np.asarray(dmatrix("cr(burden, df=3) - 1", sub))
                d_sp = np.asarray(dmatrix("cr(density_10, df=3) - 1", sub))
                other = [c for c in cols if c not in ("burden_10", "density_10")]
                X_sp = np.hstack([b_sp, d_sp, sub[other].to_numpy(float)]) if other else np.hstack([b_sp, d_sp])
            elif "burden_10" in cols:
                b_sp = np.asarray(dmatrix("cr(burden, df=3) - 1", sub))
                other = [c for c in cols if c != "burden_10"]
                X_sp = np.hstack([b_sp, sub[other].to_numpy(float)]) if other else b_sp
            else:
                X_sp = sub[cols].to_numpy(float)

            coh_levels = sorted(sub["cohort"].unique().tolist())
            clf, _ = fit_discrete_logit(sub, cols, X_sp)
            p1h = predict_1h_prob_discrete(clf, sub["cohort"], X_sp, coh_levels)
            mask = w_ipcw > 0
            brier = float(np.average((y_w[mask] - p1h[mask]) ** 2, weights=w_ipcw[mask]))
            auroc = float(roc_auc_score(y_w[mask], p1h[mask], sample_weight=w_ipcw[mask]))

            results.append(
                dict(
                    row_type="nested_model",
                    track=track_name,
                    model=m_name,
                    n_episodes=len(sub),
                    n_patients=int(sub["patient"].nunique()),
                    n_events=int(sub["terminated"].sum()),
                    density_hr_per_010=hr,
                    density_ci_low=ci_lo,
                    density_ci_high=ci_hi,
                    density_p=pval,
                    cox_loglik=float(cph.log_likelihood_),
                    discrete_1h_auroc=auroc,
                    discrete_1h_ipcw_brier=brier,
                    notes="Patient-clustered CoxPH + spline discrete-time 1h probability",
                )
            )

    # ------------------------------------------------------------------
    # Part 2: Standardized 1-hour termination probabilities across
    # empirically supported (burden, density) combinations
    # ------------------------------------------------------------------
    b_sp_full = np.asarray(dmatrix("cr(burden, df=3) - 1", df_def))
    d_sp_full = np.asarray(dmatrix("cr(density, df=3) - 1", df_def))
    X_bd = np.hstack([b_sp_full, d_sp_full])
    coh_levels = sorted(df_def["cohort"].unique().tolist())
    clf_bd, _ = fit_discrete_logit(df_def, ["burden", "density"], X_bd)

    # Define burden strata and check empirical density support
    burden_strata = [
        ("Low (0.01-0.15)", 0.01, 0.15),
        ("Moderate (0.15-0.40)", 0.15, 0.40),
        ("High (0.40-0.85)", 0.40, 0.85),
    ]
    density_targets = [0.20, 0.50, 0.80]

    # Precompute spline design transformers via patsy design_info
    b_design = dmatrix("cr(burden, df=3) - 1", df_def, return_type="dataframe").design_info
    d_design = dmatrix("cr(density, df=3) - 1", df_def, return_type="dataframe").design_info

    # Bootstrap over patients for standardized probabilities
    rng = np.random.default_rng(SEED)
    patients = df_def["patient"].unique()
    pt_to_idx = {p: np.where(df_def["patient"].to_numpy() == p)[0] for p in patients}

    grid_cells = []
    for b_label, b_lo, b_hi in burden_strata:
        b_mask = (df_def["burden"] >= b_lo) & (df_def["burden"] < b_hi)
        if b_mask.sum() < 15:
            continue
        b_rep = float(df_def.loc[b_mask, "burden"].median())
        d_p5, d_p95 = float(df_def.loc[b_mask, "density"].quantile(0.05)), float(df_def.loc[b_mask, "density"].quantile(0.95))
        for d_val in density_targets:
            # Check empirical support: within [p5, p95] and at least 8 episodes within +/-0.15
            near_n = int(((b_mask) & ((df_def["density"] - d_val).abs() <= 0.15)).sum())
            if d_val < d_p5 - 0.02 or d_val > d_p95 + 0.02 or near_n < 8:
                continue
            grid_cells.append((b_label, b_rep, d_val, int(b_mask.sum()), near_n))

    def eval_grid(clf_obj, base_df):
        probs = []
        for _, b_rep, d_val, _, _ in grid_cells:
            tmp = pd.DataFrame({"burden": np.full(len(base_df), b_rep), "density": np.full(len(base_df), d_val)})
            Xb = np.asarray(dmatrix(b_design, tmp))
            Xd = np.asarray(dmatrix(d_design, tmp))
            p_vec = predict_1h_prob_discrete(clf_obj, base_df["cohort"], np.hstack([Xb, Xd]), coh_levels)
            probs.append(float(np.mean(p_vec)))
        return np.array(probs)

    point_probs = eval_grid(clf_bd, df_def)

    boot_probs = np.zeros((N_BOOT, len(grid_cells)), dtype=float)
    for b in range(N_BOOT):
        sampled_pts = rng.choice(patients, size=len(patients), replace=True)
        b_idx = np.concatenate([pt_to_idx[p] for p in sampled_pts])
        bdf = df_def.iloc[b_idx].reset_index(drop=True)
        try:
            Xb = np.asarray(dmatrix(b_design, bdf))
            Xd = np.asarray(dmatrix(d_design, bdf))
            clf_b, _ = fit_discrete_logit(bdf, ["burden", "density"], np.hstack([Xb, Xd]))
            boot_probs[b] = eval_grid(clf_b, bdf)
        except Exception:
            boot_probs[b] = np.nan

    for k, (b_label, b_rep, d_val, b_n, near_n) in enumerate(grid_cells):
        valid = boot_probs[:, k]
        valid = valid[np.isfinite(valid)]
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5]) if len(valid) >= 20 else (np.nan, np.nan)
        results.append(
            dict(
                row_type="standardized_prob_grid",
                track="defined_density_only",
                model="SplineDiscreteLogit_Burden_Density",
                burden_stratum=b_label,
                burden_median=b_rep,
                density_eval=d_val,
                stratum_n=b_n,
                local_support_n=near_n,
                std_1h_term_prob=float(point_probs[k]),
                prob_ci_low=float(ci_lo),
                prob_ci_high=float(ci_hi),
                n_episodes=len(df_def),
                n_patients=int(df_def["patient"].nunique()),
            )
        )

    # ------------------------------------------------------------------
    # Part 3: Cohort-specific Cox models (M3: burden + density)
    # ------------------------------------------------------------------
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        csub = df_def[df_def["cohort"] == coh].copy().reset_index(drop=True)
        if len(csub) < 20 or csub["terminated"].sum() < 10:
            continue
        cph = CoxPHFitter(penalizer=1e-3)
        cph.fit(
            csub[["remaining_sec", "terminated", "patient", "burden_10", "density_10"]],
            duration_col="remaining_sec",
            event_col="terminated",
            cluster_col="patient",
            robust=True,
        )
        hr = float(np.exp(cph.params_["density_10"]))
        ci = cph.confidence_intervals_.loc["density_10"]
        results.append(
            dict(
                row_type="cohort_specific",
                track="defined_density_only",
                model="M3_duration_plus_burden_density",
                cohort=coh,
                n_episodes=len(csub),
                n_patients=int(csub["patient"].nunique()),
                n_events=int(csub["terminated"].sum()),
                density_hr_per_010=hr,
                density_ci_low=float(np.exp(ci.iloc[0])),
                density_ci_high=float(np.exp(ci.iloc[1])),
                density_p=float(cph.summary.loc["density_10", "p"]),
            )
        )

    # ------------------------------------------------------------------
    # Part 4: Within-patient comparison (patient-stratified & centered)
    # ------------------------------------------------------------------
    pt_stats = df_def.groupby("patient").agg(n=("run_id", "size"), d_std=("density", "std"), ev=("terminated", "sum"))
    multi_pts = pt_stats[(pt_stats["n"] >= 2) & (pt_stats["d_std"] > 0.01) & (pt_stats["ev"] >= 1)].index
    wp_df = df_def[df_def["patient"].isin(multi_pts)].copy().reset_index(drop=True)
    if len(wp_df) >= 20:
        cph_wp = CoxPHFitter(penalizer=1e-3)
        cph_wp.fit(
            wp_df[["remaining_sec", "terminated", "patient", "burden_10", "density_10"]],
            duration_col="remaining_sec",
            event_col="terminated",
            strata=["patient"],
            robust=True,
        )
        hr = float(np.exp(cph_wp.params_["density_10"]))
        ci = cph_wp.confidence_intervals_.loc["density_10"]
        results.append(
            dict(
                row_type="within_patient_stratified",
                track="defined_density_only",
                model="M3_within_patient_strata",
                n_episodes=len(wp_df),
                n_patients=int(wp_df["patient"].nunique()),
                n_events=int(wp_df["terminated"].sum()),
                density_hr_per_010=hr,
                density_ci_low=float(np.exp(ci.iloc[0])),
                density_ci_high=float(np.exp(ci.iloc[1])),
                density_p=float(cph_wp.summary.loc["density_10", "p"]),
            )
        )

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "density_burden_response.csv", index=False)

    print("=== Experiment 1: Burden-Conditioned Density-Termination ===")
    print("\nNested Models (defined_density_only):")
    cols_show = ["model", "n_episodes", "n_patients", "density_hr_per_010", "density_ci_low", "density_ci_high", "density_p", "discrete_1h_auroc", "discrete_1h_ipcw_brier"]
    print(res_df[(res_df["row_type"] == "nested_model") & (res_df["track"] == "defined_density_only")][cols_show].to_string(index=False))
    print("\nStandardized 1-h Termination Probabilities (empirically supported cells):")
    print(res_df[res_df["row_type"] == "standardized_prob_grid"][["burden_stratum", "density_eval", "local_support_n", "std_1h_term_prob", "prob_ci_low", "prob_ci_high"]].to_string(index=False))
    print("\nCohort-specific & Within-patient M3:")
    print(res_df[res_df["row_type"].isin(["cohort_specific", "within_patient_stratified"])][["row_type", "cohort", "n_episodes", "n_patients", "density_hr_per_010", "density_ci_low", "density_ci_high", "density_p"]].to_string(index=False))


if __name__ == "__main__":
    run_experiment1()
