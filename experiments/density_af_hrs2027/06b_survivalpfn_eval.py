#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""Experiment 6 (Part B): Evaluate frozen SurvivalPFN checkpoint on Arms B-F and H."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from survivalpfn import SurvivalEstimator

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parent
CKPT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt")
HORIZONS = np.array([300.0, 900.0, 1800.0, 3600.0], dtype=np.float32)


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    coh_levels = sorted(df["cohort"].unique().tolist())

    arms = {
        "ArmB_Burden": ["w6h_burden", "w6h_zero"],
        "ArmC_Burden_Density": ["w6h_burden", "w6h_zero", "w6h_density_fill"],
        "ArmD_ConvHistory": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
        ],
        "ArmE_ConvHistory_Density": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill",
        ],
        "ArmF_Multiscale_Memory": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill",
            "w30m_burden", "w30m_density_fill", "w1h_burden", "w1h_density_fill",
            "exp_occ_15m", "exp_occ_60m", "exp_trans_15m", "exp_trans_60m",
        ],
        "ArmH_Plus_ECG_Physiology": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill",
            "w30m_burden", "w30m_density_fill", "w1h_burden", "w1h_density_fill",
            "exp_occ_15m", "exp_occ_60m", "exp_trans_15m", "exp_trans_60m",
            "ord_last1_dur", "ord_last2_dur", "ord_last_gap", "ord_dur_trend",
            "sqi_pass_f", "afr_hz", "org_index", "fwave_env_mv", "vent_rate_bpm", "rr_iqr_over_med",
        ],
    }

    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df, df["event_60m"], groups=df["patient"])),
        "leave_one_cohort_out": [
            (np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0])
            for c in coh_levels
        ],
    }

    estimator = SurvivalEstimator(model_path=str(CKPT), device="cuda")
    T_all = df["remaining_sec"].to_numpy(np.float32)
    E_all = df["terminated"].to_numpy(np.float32)

    pred_records = []
    for split_type, splits in split_configs.items():
        for arm_name, cols in arms.items():
            s_mat = np.zeros((len(df), 4), dtype=float)
            for tr_idx, te_idx in splits:
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx])).astype(np.float32)
                X_te = sc.transform(imp.transform(df[cols].iloc[te_idx])).astype(np.float32)
                estimator.fit(X=X_tr, T=T_all[tr_idx], delta=E_all[tr_idx])
                s_mat[te_idx] = estimator.S(X_te, HORIZONS)

            for i in range(len(df)):
                pred_records.append(
                    dict(
                        split_type=split_type,
                        arm=arm_name,
                        model="SurvivalPFN",
                        row_idx=i,
                        patient=df["patient"].iloc[i],
                        cohort=df["cohort"].iloc[i],
                        s_300=float(s_mat[i, 0]),
                        s_900=float(s_mat[i, 1]),
                        s_1800=float(s_mat[i, 2]),
                        s_3600=float(s_mat[i, 3]),
                        p_term_1h=float(1.0 - s_mat[i, 3]),
                    )
                )
        print(f"SurvivalPFN finished {split_type}", flush=True)

    pd.DataFrame(pred_records).to_parquet(OUT_DIR / "oof_predictions_survivalpfn.parquet", index=False)
    print(f"Saved oof_predictions_survivalpfn.parquet: {len(pred_records)} rows")


if __name__ == "__main__":
    main()
