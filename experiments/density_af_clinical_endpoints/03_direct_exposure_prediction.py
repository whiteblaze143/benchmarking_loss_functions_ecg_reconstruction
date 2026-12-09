#!/home/mithunmanivannan/.venv/bin/python3
"""
Stage C: Direct Future 6h AF Exposure Prediction (P0-P5) and Binary Secondary
Endpoint Prediction (prolonged >1h AF, 60m landmark recovery) in LOCO & 5-fold CV.
Outputs in experiments/density_af_clinical_endpoints/:
  - future_af_exposure_prediction_metrics.csv
  - future_af_exposure_paired_contrasts.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
OUT_DIR = ROOT / "experiments/density_af_clinical_endpoints"
SEED = 2027
N_BOOT = 1000

CONV_COLS = [
    "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
    "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
]


def compute_causal_prior_future_min(df: pd.DataFrame, dev_mean: float, k_shrink: float = 2.0) -> np.ndarray:
    """
    Strictly causal past-only patient empirical-Bayes mean of future_af_min_6h
    using ONLY prior episodes in the same record whose 6h future window
    [onset_l + 360 + 21600) has already completed before current onset_j + 360!
    """
    prior_est = np.full(len(df), dev_mean, dtype=float)
    y_vals = df["future_af_min_6h"].to_numpy(float)
    for (_, _), g in df.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        idxs = gs.index.to_numpy()
        t_lms = gs["onset_sec"].to_numpy(float) + 360.0
        for j in range(len(idxs)):
            cur_t = t_lms[j]
            priors = [y_vals[idxs[l]] for l in range(j) if t_lms[l] + 21600.0 <= cur_t + 1e-6]
            if priors:
                prior_est[idxs[j]] = (float(np.sum(priors)) + k_shrink * dev_mean) / (len(priors) + k_shrink)
    return prior_est


def eval_regression_split(df: pd.DataFrame, split_type: str, splits: list):
    coh_levels = sorted(df["cohort"].unique().tolist())
    models = ["P0_DevMean", "P1_HistBurdenCarry", "P2_ConvHistory_Ridge", "P3_Conv_Plus_Density",
              "P4_PatientAdaptive_History", "P5a_Adaptive_Plus_AbsDens", "P5b_Adaptive_Plus_RelDens"]
    preds = {m: np.zeros(len(df)) for m in models}
    y = df["future_af_min_6h"].to_numpy(float)

    for tr_idx, te_idx in splits:
        dev_mean = float(np.mean(y[tr_idx]))
        preds["P0_DevMean"][te_idx] = dev_mean
        preds["P1_HistBurdenCarry"][te_idx] = df["w6h_burden"].iloc[te_idx].to_numpy(float) * 360.0

        # Causal prior future AF minutes
        prior_fut = compute_causal_prior_future_min(df, dev_mean, k_shrink=2.0)
        df_tmp = df.copy()
        df_tmp["prior_fut_min"] = prior_fut

        specs = {
            "P2_ConvHistory_Ridge": CONV_COLS,
            "P3_Conv_Plus_Density": CONV_COLS + ["w6h_density_fill"],
            "P4_PatientAdaptive_History": CONV_COLS + ["prior_fut_min"],
            "P5a_Adaptive_Plus_AbsDens": CONV_COLS + ["prior_fut_min", "w6h_density_fill"],
            "P5b_Adaptive_Plus_RelDens": CONV_COLS + ["prior_fut_min", "rel_density_raw", "has_prior_def_dens"],
        }
        for mname, cols in specs.items():
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df_tmp[cols].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df_tmp[cols].iloc[te_idx]))
            reg = Ridge(alpha=10.0)
            reg.fit(X_tr, y[tr_idx])
            preds[mname][te_idx] = np.clip(reg.predict(X_te), 0.0, 360.0)

    metric_rows = []
    for m in models:
        p = preds[m]
        if split_type == "leave_one_cohort_out":
            maes = [float(mean_absolute_error(y[df["cohort"] == c], p[df["cohort"] == c])) for c in coh_levels]
            rmses = [float(np.sqrt(mean_squared_error(y[df["cohort"] == c], p[df["cohort"] == c]))) for c in coh_levels]
            # Patient-weighted MAE per cohort
            pw_maes = []
            for c in coh_levels:
                sub = pd.DataFrame({"pt": df.loc[df["cohort"] == c, "patient"].values, "err": np.abs(y[df["cohort"] == c] - p[df["cohort"] == c])})
                pw_maes.append(float(sub.groupby("pt")["err"].mean().mean()))
            mae_v, rmse_v, pw_mae_v = float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(pw_maes))
        else:
            mae_v = float(mean_absolute_error(y, p))
            rmse_v = float(np.sqrt(mean_squared_error(y, p)))
            pw_mae_v = float(pd.DataFrame({"pt": df["patient"].values, "err": np.abs(y - p)}).groupby("pt")["err"].mean().mean())
        # Calibration slope & intercept
        slope, intercept = np.polyfit(p, y, 1) if np.std(p) > 1e-6 else (np.nan, float(np.mean(y) - np.mean(p)))
        metric_rows.append({
            "split_type": split_type, "task": "future_af_min_6h", "model": m,
            "n_ep": len(df), "n_pt": int(df["patient"].nunique()),
            "mae_min": mae_v, "rmse_min": rmse_v, "burden_pp_mae": mae_v / 360.0 * 100.0,
            "pw_mae_min": pw_mae_v, "cal_intercept": float(intercept), "cal_slope": float(slope),
        })

    # Paired patient-bootstrap contrasts
    rng = np.random.default_rng(SEED)
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in coh_levels}
    pt_to_idx = {pt: np.where(df["patient"].to_numpy() == pt)[0] for pt in df["patient"].unique()}
    contrasts = [
        ("P2_ConvHistory_Ridge", "P1_HistBurdenCarry", "Conv_vs_HistBurden"),
        ("P3_Conv_Plus_Density", "P2_ConvHistory_Ridge", "ConvDens_vs_Conv"),
        ("P4_PatientAdaptive_History", "P2_ConvHistory_Ridge", "Adaptive_vs_Conv"),
        ("P5a_Adaptive_Plus_AbsDens", "P4_PatientAdaptive_History", "AdaptiveAbsDens_vs_Adaptive"),
        ("P5b_Adaptive_Plus_RelDens", "P4_PatientAdaptive_History", "AdaptiveRelDens_vs_Adaptive"),
    ]
    cont_rows = []
    for m1, m2, cname in contrasts:
        e1, e2 = np.abs(y - preds[m1]), np.abs(y - preds[m2])
        d_maes = []
        for _ in range(N_BOOT):
            b_idx = []
            for c in coh_levels:
                for pt in rng.choice(pts_by_coh[c], size=len(pts_by_coh[c]), replace=True):
                    b_idx.extend(pt_to_idx[pt])
            b_idx = np.array(b_idx, dtype=int)
            if split_type == "leave_one_cohort_out":
                cm = [np.mean(e1[b_idx][df["cohort"].values[b_idx] == c]) - np.mean(e2[b_idx][df["cohort"].values[b_idx] == c])
                      for c in coh_levels if (df["cohort"].values[b_idx] == c).any()]
                if len(cm) == len(coh_levels):
                    d_maes.append(np.mean(cm))
            else:
                d_maes.append(np.mean(e1[b_idx] - e2[b_idx]))
        v1 = [x for x in metric_rows if x["model"] == m1][0]["mae_min"]
        v2 = [x for x in metric_rows if x["model"] == m2][0]["mae_min"]
        cont_rows.append({
            "split_type": split_type, "contrast": cname,
            "delta_mae_min": v1 - v2,
            "ci95_mae_lo": float(np.percentile(d_maes, 2.5)), "ci95_mae_hi": float(np.percentile(d_maes, 97.5)),
        })
    return metric_rows, cont_rows


def eval_binary_secondary(df: pd.DataFrame, splits: list, target_col: str):
    coh_levels = sorted(df["cohort"].unique().tolist())
    y = df[target_col].to_numpy(int)
    models = ["Conv_Logit", "Conv_Plus_Dens_Logit"]
    preds = {m: np.zeros(len(df)) for m in models}
    for tr_idx, te_idx in splits:
        for m, cols in [("Conv_Logit", CONV_COLS), ("Conv_Plus_Dens_Logit", CONV_COLS + ["w6h_density_fill"])]:
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
            clf = LogisticRegression(C=0.5, max_iter=500).fit(X_tr, y[tr_idx])
            preds[m][te_idx] = clf.predict_proba(X_te)[:, 1]
    rows = []
    for m in models:
        p = preds[m]
        aucs = [roc_auc_score(y[df["cohort"] == c], p[df["cohort"] == c]) for c in coh_levels]
        auprcs = [average_precision_score(y[df["cohort"] == c], p[df["cohort"] == c]) for c in coh_levels]
        briers = [brier_score_loss(y[df["cohort"] == c], p[df["cohort"] == c]) for c in coh_levels]
        rows.append({
            "split_type": "leave_one_cohort_out", "task": target_col, "model": m,
            "n_ep": len(df), "n_pt": int(df["patient"].nunique()),
            "prevalence": float(np.mean(y)),
            "auroc": float(np.mean(aucs)), "auprc": float(np.mean(auprcs)), "brier": float(np.mean(briers)),
        })
    return rows


def main():
    exp_df = pd.read_parquet(OUT_DIR / "future_af_exposure_manifest.parquet")
    c6 = exp_df[exp_df["active_af_at_landmark"] & exp_df["complete_6h"]].copy().reset_index(drop=True)
    c6["rel_density_raw"] = c6["w6h_density_fill"] - c6["hist_mean_density"].fillna(c6["w6h_density_fill"])
    c6["has_prior_def_dens"] = (c6["n_prior_defined_dens"] >= 1).astype(float)

    coh_levels = sorted(c6["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    loco_splits = [(np.where(c6["cohort"] != c)[0], np.where(c6["cohort"] == c)[0]) for c in coh_levels]
    cv5_splits = list(gkf.split(c6, c6["prolonged_any_gt1h_in_6h"].astype(int), groups=c6["patient"]))

    m_all, c_all = [], []
    for st, sp in [("leave_one_cohort_out", loco_splits), ("patient_5fold_cv", cv5_splits)]:
        mr, cr = eval_regression_split(c6, st, sp)
        m_all.extend(mr)
        c_all.extend(cr)

    # Binary secondary endpoints in LOCO
    for bcol in ["prolonged_any_gt1h_in_6h", "landmark_recovery_60m_in_6h"]:
        m_all.extend(eval_binary_secondary(c6, loco_splits, bcol))

    pd.DataFrame(m_all).to_csv(OUT_DIR / "future_af_exposure_prediction_metrics.csv", index=False)
    pd.DataFrame(c_all).to_csv(OUT_DIR / "future_af_exposure_paired_contrasts.csv", index=False)

    print("=== FUTURE 6h AF EXPOSURE PREDICTION METRICS ===")
    print(pd.DataFrame(m_all).to_string(index=False))
    print("\n=== PAIRED CONTRASTS (MAE minutes) ===")
    print(pd.DataFrame(c_all).to_string(index=False))


if __name__ == "__main__":
    main()
