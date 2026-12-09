#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""V2.1 Part D2: SurvivalPFN evaluation on corrected Arms H & I."""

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
V2_1_DIR = Path(__file__).resolve().parent
CKPT = Path("/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt")
HORIZONS = np.array([300.0, 900.0, 1800.0, 3600.0], dtype=np.float32)


def main() -> None:
    df_base = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    hp_corr = pd.read_parquet(V2_1_DIR / "hawkes_p_corrected_predictions.parquet")
    coh_levels = sorted(df_base["cohort"].unique().tolist())

    arms = {
        "ArmH_Burden_HawkesP_Corr": [
            "w6h_burden", "w6h_zero", "hawkes_p_lam1_pre", "hawkes_p_lam2_at_L", "hawkes_p_1h_prob", "hawkes_p_log_ratio",
        ],
        "ArmI_Burden_HawkesP_Corr_Density": [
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
        hp_sub = hp_corr[hp_corr["split_type"] == split_type].sort_values("row_idx").reset_index(drop=True)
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
                pred_rows.append(dict(
                    split_type=split_type, arm=arm_name, model="SurvivalPFN", row_idx=i,
                    patient=df["patient"].iloc[i], cohort=df["cohort"].iloc[i],
                    s_300=float(s_mat[i, 0]), s_900=float(s_mat[i, 1]),
                    s_1800=float(s_mat[i, 2]), s_3600=float(s_mat[i, 3]),
                    p_term_1h=float(1.0 - s_mat[i, 3]),
                ))

    pd.DataFrame(pred_rows).to_parquet(V2_1_DIR / "v2_1_oof_hi_survivalpfn.parquet", index=False)
    print(f"Saved v2_1_oof_hi_survivalpfn.parquet: {len(pred_rows)} rows")


if __name__ == "__main__":
    main()
