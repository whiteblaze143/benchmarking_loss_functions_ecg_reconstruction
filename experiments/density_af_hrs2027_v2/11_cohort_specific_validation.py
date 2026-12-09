#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 11: Cohort-specific ML validation, macro summaries, and within-cohort bootstrap contrasts."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
HORIZONS = [300.0, 900.0, 1800.0, 3600.0]
S_COLS = ["s_300", "s_900", "s_1800", "s_3600"]


def compute_ipcw(df: pd.DataFrame, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(df))])
    pos = w > 0
    if pos.any():
        w[pos] *= pos.sum() / w[pos].sum()
    return y, w


def cal_intercept_slope(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    pc = np.clip(p, 1e-5, 1 - 1e-5)
    lp = np.log(pc / (1.0 - pc))
    try:
        lr = LogisticRegression(C=1e4, max_iter=500).fit(lp[:, None], y.astype(int), sample_weight=w)
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    except Exception:
        return np.nan, np.nan


def score_slice(df: pd.DataFrame, sub_pred: pd.DataFrame, y_map: dict, w_map: dict, weighting: str, cohort_filter: str) -> dict:
    sub = sub_pred.sort_values("row_idx").reset_index(drop=True)
    c_mask = np.ones(len(df), dtype=bool) if cohort_filter == "SUPPLEMENTARY_POOLED" else (df["cohort"].to_numpy() == cohort_filter)
    if weighting == "patient_weighted":
        # Weight within slice so each patient has equal weight
        sub_pts = df.loc[c_mask, "patient"]
        counts = sub_pts.map(sub_pts.value_counts())
        base_w = np.zeros(len(df), dtype=float)
        base_w[c_mask] = 1.0 / counts.to_numpy(float)
    else:
        base_w = np.ones(len(df), dtype=float)

    y1h, w1h = y_map[3600.0], w_map[3600.0] * base_w
    m1 = c_mask & (w1h > 0)
    p1h = np.clip(sub["p_term_1h"].to_numpy(float), 1e-6, 1 - 1e-6)
    auc = float(roc_auc_score(y1h[m1], p1h[m1], sample_weight=w1h[m1])) if len(np.unique(y1h[m1])) > 1 else np.nan
    br = float(np.average((y1h[m1] - p1h[m1]) ** 2, weights=w1h[m1]))
    c_int, c_slp = cal_intercept_slope(y1h[m1], p1h[m1], w1h[m1])

    briers = []
    for h, s_col in zip(HORIZONS, S_COLS):
        yh, wh = y_map[h], w_map[h] * base_w
        mh = c_mask & (wh > 0)
        ph = np.clip(1.0 - sub[s_col].to_numpy(float), 1e-6, 1 - 1e-6)
        briers.append(float(np.average((yh[mh] - ph[mh]) ** 2, weights=wh[mh])))
    ibs = float(np.trapezoid(briers, HORIZONS) / (HORIZONS[-1] - HORIZONS[0]))
    return dict(
        n_episodes=int(c_mask.sum()),
        n_patients=int(df.loc[c_mask, "patient"].nunique()),
        auroc_1h=auc,
        ipcw_brier_1h=br,
        ibs_6m_to_1h=ibs,
        cal_intercept=c_int,
        cal_slope=c_slp,
    )


def main() -> None:
    df = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    pA = pd.read_parquet(V2_DIR / "v2_oof_partA.parquet")
    pB = pd.read_parquet(V2_DIR / "v2_oof_survivalpfn.parquet")
    preds = pd.concat([pA, pB], ignore_index=True)

    y_map, w_map = {}, {}
    for h in HORIZONS:
        y_map[h], w_map[h] = compute_ipcw(df, h)

    cohorts = ["IRIDIA", "SHDB", "LTAFDB"]
    val_rows = []
    for (split_type, arm, model), g in preds.groupby(["split_type", "arm", "model"]):
        for weighting in ["episode_weighted", "patient_weighted"]:
            coh_metrics = []
            for coh in cohorts:
                sc = score_slice(df, g, y_map, w_map, weighting, coh)
                val_rows.append(dict(split_type=split_type, arm=arm, model=model, weighting=weighting, cohort=coh, **sc))
                coh_metrics.append(sc)
            # Equal-cohort macro summary
            val_rows.append(
                dict(
                    split_type=split_type, arm=arm, model=model, weighting=weighting, cohort="MACRO_3COHORT_MEAN",
                    n_episodes=int(sum(x["n_episodes"] for x in coh_metrics)),
                    n_patients=int(sum(x["n_patients"] for x in coh_metrics)),
                    auroc_1h=float(np.nanmean([x["auroc_1h"] for x in coh_metrics])),
                    ipcw_brier_1h=float(np.nanmean([x["ipcw_brier_1h"] for x in coh_metrics])),
                    ibs_6m_to_1h=float(np.nanmean([x["ibs_6m_to_1h"] for x in coh_metrics])),
                    cal_intercept=float(np.nanmean([x["cal_intercept"] for x in coh_metrics])),
                    cal_slope=float(np.nanmean([x["cal_slope"] for x in coh_metrics])),
                )
            )
            # Supplementary pooled
            sc_pool = score_slice(df, g, y_map, w_map, weighting, "SUPPLEMENTARY_POOLED")
            val_rows.append(dict(split_type=split_type, arm=arm, model=model, weighting=weighting, cohort="SUPPLEMENTARY_POOLED", **sc_pool))

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(V2_DIR / "cohort_specific_ml_validation.csv", index=False)

    # Save Exp 10 summary (Macro + Supplementary Pooled for Arms A-I)
    ab_df = val_df[(val_df["weighting"] == "episode_weighted") & (val_df["cohort"].isin(["MACRO_3COHORT_MEAN", "SUPPLEMENTARY_POOLED", "IRIDIA", "SHDB", "LTAFDB"]))].copy()
    ab_df.to_csv(V2_DIR / "density_beyond_hawkes_ablation.csv", index=False)

    # 2. Cohort-specific & Macro Paired Patient-Bootstrap Contrasts (1,000 replicates)
    contrasts = [
        ("C_vs_B_Density_Beyond_Burden", "ArmC_Burden_Density", "ArmB_Burden"),
        ("E_vs_D_Density_Beyond_ConvHistory", "ArmE_ConvHistory_Density", "ArmD_ConvHistory"),
        ("G_vs_F_Density_Beyond_ExpMemory", "ArmG_Burden_ExpMemory_Density", "ArmF_Burden_ExpMemory"),
        ("I_vs_H_Density_Beyond_HawkesP", "ArmI_Burden_HawkesP_Density", "ArmH_Burden_HawkesP"),
        ("H_vs_B_HawkesP_Beyond_Burden", "ArmH_Burden_HawkesP", "ArmB_Burden"),
    ]
    rng = np.random.default_rng(SEED)
    y1h, w1h = y_map[3600.0], w_map[3600.0]
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in cohorts}
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in df["patient"].unique()}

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

                coh_da_boots = {c: [] for c in cohorts}
                coh_db_boots = {c: [] for c in cohorts}
                for c in cohorts:
                    mc = (df["cohort"].to_numpy() == c) & (w1h > 0)
                    obs_da = float(roc_auc_score(y1h[mc], p_new[mc], sample_weight=w1h[mc]) - roc_auc_score(y1h[mc], p_base[mc], sample_weight=w1h[mc]))
                    obs_db = float(np.average((y1h[mc] - p_new[mc]) ** 2, weights=w1h[mc]) - np.average((y1h[mc] - p_base[mc]) ** 2, weights=w1h[mc]))
                    c_pts = pts_by_coh[c]
                    for _ in range(N_BOOT):
                        s_pts = rng.choice(c_pts, size=len(c_pts), replace=True)
                        idx = np.concatenate([pt_to_idx[pt] for pt in s_pts])
                        idx = idx[w1h[idx] > 0]
                        if len(np.unique(y1h[idx])) < 2:
                            continue
                        coh_da_boots[c].append(roc_auc_score(y1h[idx], p_new[idx], sample_weight=w1h[idx]) - roc_auc_score(y1h[idx], p_base[idx], sample_weight=w1h[idx]))
                        coh_db_boots[c].append(np.average((y1h[idx] - p_new[idx]) ** 2, weights=w1h[idx]) - np.average((y1h[idx] - p_base[idx]) ** 2, weights=w1h[idx]))

                    da_lo, da_hi = np.percentile(coh_da_boots[c], [2.5, 97.5])
                    db_lo, db_hi = np.percentile(coh_db_boots[c], [2.5, 97.5])
                    boot_rows.append(
                        dict(
                            split_type=split_type, model=model, contrast=c_name, cohort=c,
                            delta_auroc=obs_da, delta_auroc_ci_low=float(da_lo), delta_auroc_ci_high=float(da_hi),
                            delta_brier=obs_db, delta_brier_ci_low=float(db_lo), delta_brier_ci_high=float(db_hi),
                        )
                    )
                # Macro-averaged contrast across the 3 cohorts
                n_m = min(len(coh_da_boots[c]) for c in cohorts)
                macro_da = np.mean([coh_da_boots[c][:n_m] for c in cohorts], axis=0)
                macro_db = np.mean([coh_db_boots[c][:n_m] for c in cohorts], axis=0)
                obs_macro_da = float(np.mean([r["delta_auroc"] for r in boot_rows[-3:]]))
                obs_macro_db = float(np.mean([r["delta_brier"] for r in boot_rows[-3:]]))
                boot_rows.append(
                    dict(
                        split_type=split_type, model=model, contrast=c_name, cohort="MACRO_3COHORT_MEAN",
                        delta_auroc=obs_macro_da,
                        delta_auroc_ci_low=float(np.percentile(macro_da, 2.5)),
                        delta_auroc_ci_high=float(np.percentile(macro_da, 97.5)),
                        delta_brier=obs_macro_db,
                        delta_brier_ci_low=float(np.percentile(macro_db, 2.5)),
                        delta_brier_ci_high=float(np.percentile(macro_db, 97.5)),
                    )
                )

    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(V2_DIR / "cohort_specific_bootstrap_contrasts.csv", index=False)

    print("=== Experiment 10 & 11: Macro vs Pooled & Within-Cohort Contrasts ===")
    m_show = val_df[(val_df["split_type"] == "leave_one_cohort_out") & (val_df["weighting"] == "episode_weighted") & (val_df["cohort"].isin(["MACRO_3COHORT_MEAN", "SUPPLEMENTARY_POOLED"]))]
    print("\n[LOCO: MACRO_3COHORT_MEAN vs SUPPLEMENTARY_POOLED]")
    print(m_show[m_show["model"] == "DiscreteLogit"][["arm", "cohort", "auroc_1h", "ipcw_brier_1h", "cal_slope"]].to_string(index=False))
    print("\n[LOCO Macro Contrasts (DiscreteLogit & SurvivalPFN)]")
    b_show = boot_df[(boot_df["split_type"] == "leave_one_cohort_out") & (boot_df["cohort"] == "MACRO_3COHORT_MEAN") & (boot_df["model"].isin(["DiscreteLogit", "SurvivalPFN"]))]
    print(b_show[["model", "contrast", "delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high", "delta_brier", "delta_brier_ci_low", "delta_brier_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
