#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""Experiment 10 (Part B): SurvivalPFN evaluation on Arms B-I (including Hawkes-P)."""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
CKPT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt")
HORIZONS = np.array([300.0, 900.0, 1800.0, 3600.0], dtype=np.float32)


def main() -> None:
    df_base = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    hp_oof = pd.read_parquet(V2_DIR / "hawkes_p_oof_features.parquet")
    coh_levels = sorted(df_base["cohort"].unique().tolist())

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
        "ArmF_Burden_ExpMemory": [
            "w6h_burden", "w6h_zero", "exp_occ_15m", "exp_occ_60m", "exp_trans_15m", "exp_trans_60m",
        ],
        "ArmG_Burden_ExpMemory_Density": [
            "w6h_burden", "w6h_zero", "exp_occ_15m", "exp_occ_60m", "exp_trans_15m", "exp_trans_60m", "w6h_density_fill",
        ],
        "ArmH_Burden_HawkesP": [
            "w6h_burden", "w6h_zero", "hawkes_p_lam1_pre", "hawkes_p_lam2_at_L", "hawkes_p_1h_prob", "hawkes_p_log_ratio",
        ],
        "ArmI_Burden_HawkesP_Density": [
            "w6h_burden", "w6h_zero", "hawkes_p_lam1_pre", "hawkes_p_lam2_at_L", "hawkes_p_1h_prob", "hawkes_p_log_ratio", "w6h_density_fill",
        ],
    }

    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df_base, df_base["event_60m"], groups=df_base["patient"])),
        "leave_one_cohort_out": [(np.where(df_base["cohort"] != c)[0], np.where(df_base["cohort"] == c)[0]) for c in coh_levels],
    }

    estimator = SurvivalEstimator(model_path=str(CKPT), device="cuda")
    T_all = df_base["remaining_sec"].to_numpy(np.float32)
    E_all = df_base["terminated"].to_numpy(np.float32)

    pred_rows = []
    for split_type, splits in split_configs.items():
        hp_sub = hp_oof[hp_oof["split_type"] == split_type].sort_values("row_idx").reset_index(drop=True)
        df = df_base.copy()
        for c in ["hawkes_p_lam1_pre", "hawkes_p_lam2_at_L", "hawkes_p_1h_prob", "hawkes_p_log_ratio"]:
            df[c] = hp_sub[c].to_numpy(float)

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
                pred_rows.append(
                    dict(
                        split_type=split_type, arm=arm_name, model="SurvivalPFN", row_idx=i,
                        patient=df["patient"].iloc[i], cohort=df["cohort"].iloc[i],
                        s_300=float(s_mat[i, 0]), s_900=float(s_mat[i, 1]),
                        s_1800=float(s_mat[i, 2]), s_3600=float(s_mat[i, 3]),
                        p_term_1h=float(1.0 - s_mat[i, 3]),
                    )
                )
        print(f"SurvivalPFN finished {split_type}", flush=True)

    pd.DataFrame(pred_rows).to_parquet(V2_DIR / "v2_oof_survivalpfn.parquet", index=False)
    print(f"Saved v2_oof_survivalpfn.parquet: {len(pred_rows)} rows")


if __name__ == "__main__":
    main()
