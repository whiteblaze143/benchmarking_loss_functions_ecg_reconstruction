#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 6 (Part C): Score all models/arms, compute IBS, calibration, and 1,000 patient-bootstrap contrasts."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
HORIZONS = [300.0, 900.0, 1800.0, 3600.0]
S_COLS = ["s_300", "s_900", "s_1800", "s_3600"]


def compute_ipcw(df: pd.DataFrame, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter()
    km.fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        if not c_ev[i]:
            te = t[i] if y[i] == 1.0 else horizon
            w[i] = 1.0 / max(float(km.predict(te)), 0.05)
    pos = w > 0
    if pos.any():
        w[pos] *= pos.sum() / w[pos].sum()
    return y, w


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    p_c = np.clip(p, 1e-5, 1 - 1e-5)
    lp = np.log(p_c / (1.0 - p_c))
    try:
        # Calibration slope & intercept via weighted logistic regression on logit(p)
        lr = LogisticRegression(C=1e4, max_iter=500)
        lr.fit(lp[:, None], y.astype(int), sample_weight=w)
        slope = float(lr.coef_[0, 0])
        # Calibration-in-the-large (intercept with slope=1 offset)
        lr0 = LogisticRegression(C=1e4, max_iter=500)
        lr0.fit(np.zeros((len(lp), 1)), y.astype(int), sample_weight=w)
        # Approximate intercept at lp=0 from fitted model
        intercept = float(lr.intercept_[0])
        return intercept, slope
    except Exception:
        return np.nan, np.nan


def score_predictions(df: pd.DataFrame, sub_pred: pd.DataFrame, y_map: dict, w_map: dict, weighting: str, cohort_filter: str = "ALL") -> dict:
    sub = sub_pred.sort_values("row_idx").reset_index(drop=True)
    if cohort_filter != "ALL":
        c_mask = (df["cohort"].to_numpy() == cohort_filter)
    else:
        c_mask = np.ones(len(df), dtype=bool)

    if weighting == "patient_weighted":
        pt_counts = df["patient"].map(df["patient"].value_counts()).to_numpy(float)
        base_w = 1.0 / pt_counts
    else:
        base_w = np.ones(len(df), dtype=float)

    # 1h metrics
    y1h = y_map[3600.0]
    w1h = w_map[3600.0] * base_w
    m1 = c_mask & (w1h > 0)
    p1h = np.clip(sub["p_term_1h"].to_numpy(float), 1e-6, 1 - 1e-6)
    auroc_1h = float(roc_auc_score(y1h[m1], p1h[m1], sample_weight=w1h[m1])) if len(np.unique(y1h[m1])) > 1 else np.nan
    brier_1h = float(np.average((y1h[m1] - p1h[m1]) ** 2, weights=w1h[m1]))
    cal_int, cal_slope = calibration_intercept_slope(y1h[m1], p1h[m1], w1h[m1])

    # Integrated Brier Score across [300, 900, 1800, 3600]
    briers = []
    for h, s_col in zip(HORIZONS, S_COLS):
        yh = y_map[h]
        wh = w_map[h] * base_w
        mh = c_mask & (wh > 0)
        ph = np.clip(1.0 - sub[s_col].to_numpy(float), 1e-6, 1 - 1e-6)
        briers.append(float(np.average((yh[mh] - ph[mh]) ** 2, weights=wh[mh])))
    ibs = float(np.trapezoid(briers, HORIZONS) / (HORIZONS[-1] - HORIZONS[0]))

    return dict(
        n_episodes=int(c_mask.sum()),
        n_patients=int(df.loc[c_mask, "patient"].nunique()),
        auroc_1h=auroc_1h,
        ipcw_brier_1h=brier_1h,
        ibs_6m_to_1h=ibs,
        cal_intercept=cal_int,
        cal_slope=cal_slope,
    )


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    pA = pd.read_parquet(OUT_DIR / "oof_predictions_partA.parquet")
    pB = pd.read_parquet(OUT_DIR / "oof_predictions_survivalpfn.parquet")
    preds = pd.concat([pA, pB], ignore_index=True)

    y_map, w_map = {}, {}
    for h in HORIZONS:
        y_map[h], w_map[h] = compute_ipcw(df, h)

    # 1. Main Results Table
    res_rows = []
    for (split_type, arm, model), g in preds.groupby(["split_type", "arm", "model"]):
        for weighting in ["episode_weighted", "patient_weighted"]:
            sc = score_predictions(df, g, y_map, w_map, weighting, "ALL")
            res_rows.append(dict(split_type=split_type, arm=arm, model=model, weighting=weighting, cohort="ALL", **sc))
        # Cohort-specific (episode-weighted) for 5-fold CV & LOCO
        for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
            sc = score_predictions(df, g, y_map, w_map, "episode_weighted", coh)
            res_rows.append(dict(split_type=split_type, arm=arm, model=model, weighting="episode_weighted", cohort=coh, **sc))

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(OUT_DIR / "internal_external_prediction_results.csv", index=False)

    # 2. Paired Patient-Bootstrap Contrasts (1,000 replicates)
    contrasts = [
        ("C_vs_B_Density_Beyond_Burden", "ArmC_Burden_Density", "ArmB_Burden"),
        ("E_vs_D_Density_Beyond_ConvHistory", "ArmE_ConvHistory_Density", "ArmD_ConvHistory"),
        ("F_vs_E_Multiscale_Beyond_ConvDens", "ArmF_Multiscale_Memory", "ArmE_ConvHistory_Density"),
        ("H_vs_G_Physiology_Beyond_Ordered", "ArmH_Plus_ECG_Physiology", "ArmG_OrderedHistory"),
        ("H_vs_F_Physiology_Beyond_Multiscale", "ArmH_Plus_ECG_Physiology", "ArmF_Multiscale_Memory"),
    ]
    rng = np.random.default_rng(SEED)
    patients = df["patient"].unique()
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in patients}
    y1h, w1h = y_map[3600.0], w_map[3600.0]

    boot_rows = []
    for split_type in ["patient_5fold_cv", "leave_one_cohort_out"]:
        for model in ["DiscreteLogit", "LightGBM", "SurvivalPFN"]:
            for c_name, arm_new, arm_base in contrasts:
                g_new = preds[(preds["split_type"] == split_type) & (preds["model"] == model) & (preds["arm"] == arm_new)].sort_values("row_idx")
                g_base = preds[(preds["split_type"] == split_type) & (preds["model"] == model) & (preds["arm"] == arm_base)].sort_values("row_idx")
                if len(g_new) == 0 or len(g_base) == 0:
                    continue
                p_new = g_new["p_term_1h"].to_numpy(float)
                p_base = g_base["p_term_1h"].to_numpy(float)
                m0 = w1h > 0
                obs_da = float(roc_auc_score(y1h[m0], p_new[m0], sample_weight=w1h[m0]) - roc_auc_score(y1h[m0], p_base[m0], sample_weight=w1h[m0]))
                obs_db = float(np.average((y1h[m0] - p_new[m0]) ** 2, weights=w1h[m0]) - np.average((y1h[m0] - p_base[m0]) ** 2, weights=w1h[m0]))

                da_list, db_list = [], []
                for _ in range(N_BOOT):
                    s_pts = rng.choice(patients, size=len(patients), replace=True)
                    idx = np.concatenate([pt_to_idx[pt] for pt in s_pts])
                    idx = idx[w1h[idx] > 0]
                    if len(np.unique(y1h[idx])) < 2:
                        continue
                    da_list.append(roc_auc_score(y1h[idx], p_new[idx], sample_weight=w1h[idx]) - roc_auc_score(y1h[idx], p_base[idx], sample_weight=w1h[idx]))
                    db_list.append(np.average((y1h[idx] - p_new[idx]) ** 2, weights=w1h[idx]) - np.average((y1h[idx] - p_base[idx]) ** 2, weights=w1h[idx]))

                da_lo, da_hi = np.percentile(da_list, [2.5, 97.5])
                db_lo, db_hi = np.percentile(db_list, [2.5, 97.5])
                boot_rows.append(
                    dict(
                        split_type=split_type,
                        model=model,
                        contrast=c_name,
                        arm_new=arm_new,
                        arm_base=arm_base,
                        delta_auroc=obs_da,
                        delta_auroc_ci_low=float(da_lo),
                        delta_auroc_ci_high=float(da_hi),
                        delta_brier=obs_db,
                        delta_brier_ci_low=float(db_lo),
                        delta_brier_ci_high=float(db_hi),
                        n_boot_valid=len(da_list),
                    )
                )

    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_DIR / "patient_bootstrap_contrasts.csv", index=False)

    print("=== Experiment 6: Internal-External & ML Benchmark Summary ===")
    sub_show = res_df[(res_df["cohort"] == "ALL") & (res_df["weighting"] == "episode_weighted")]
    for st in ["patient_5fold_cv", "leave_one_cohort_out"]:
        print(f"\n[{st} - Episode-Weighted]")
        print(sub_show[sub_show["split_type"] == st][["arm", "model", "auroc_1h", "ipcw_brier_1h", "ibs_6m_to_1h", "cal_slope"]].to_string(index=False))

    print("\n=== Paired Patient-Bootstrap Contrasts (1,000 replicates) ===")
    print(boot_df[["split_type", "model", "contrast", "delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high", "delta_brier", "delta_brier_ci_low", "delta_brier_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
