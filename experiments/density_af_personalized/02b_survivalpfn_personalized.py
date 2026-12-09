#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""PERSIST-AF Experiment 2 & 3 (Part B): SurvivalPFN evaluation on Arms B-I with train-derived shrinkage."""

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
K_SHRINK = 2.0


def add_shrunk_contextual_features(df: pd.DataFrame, tr_idx: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    tr = out.iloc[tr_idx]
    n_p = out["n_prior_complete_ep"].to_numpy(float)
    w_p = n_p / (n_p + K_SHRINK)
    n_d = out["n_prior_defined_dens"].to_numpy(float)
    w_d = n_d / (n_d + K_SHRINK)

    for raw_col, new_col in [
        ("prior_mean_af_dur_sec", "prior_mean_af_dur_shrunk"),
        ("prior_mean_nonaf_dur_sec", "prior_mean_nonaf_dur_shrunk"),
        ("hist_term_rate_per_h", "hist_term_rate_shrunk"),
        ("hist_init_rate_per_h", "hist_init_rate_shrunk"),
        ("hist_mean_burden", "hist_mean_burden_shrunk"),
    ]:
        mu_tr = float(tr[raw_col].median(skipna=True))
        vals = out[raw_col].fillna(mu_tr).to_numpy(float)
        out[new_col] = w_p * vals + (1.0 - w_p) * mu_tr

    mu_dens = float(tr["hist_mean_density"].median(skipna=True))
    d_vals = out["hist_mean_density"].fillna(mu_dens).to_numpy(float)
    out["hist_mean_density_shrunk"] = w_d * d_vals + (1.0 - w_d) * mu_dens
    out["rel_density_shrunk"] = out["w6h_density_fill"] - out["hist_mean_density_shrunk"]
    out["rel_burden_shrunk"] = out["w6h_burden"] - out["hist_mean_burden_shrunk"]
    out["log_n_prior_ep"] = np.log1p(n_p)
    out["has_prior_def_dens"] = (n_d >= 1).astype(float)
    return out


def main() -> None:
    df_base = pd.read_parquet(OUT_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    coh_levels = sorted(df_base["cohort"].unique().tolist())

    conv = [
        "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
        "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
    ]
    pers = conv + [
        "prior_mean_af_dur_shrunk", "prior_mean_nonaf_dur_shrunk",
        "hist_term_rate_shrunk", "hist_init_rate_shrunk",
        "log_n_prior_ep", "prior_known_obs_hours",
        "hist_mean_burden_shrunk", "rel_burden_shrunk", "hist_mean_density_shrunk", "has_prior_def_dens",
    ]
    arms = {
        "ArmB_Burden": ["w6h_burden", "w6h_zero"],
        "ArmC_Burden_AbsDensity": ["w6h_burden", "w6h_zero", "w6h_density_fill"],
        "ArmD_ConvHistory": conv,
        "ArmE_ConvHistory_AbsDensity": conv + ["w6h_density_fill"],
        "ArmF_Personalized": pers,
        "ArmG_Personalized_AbsDensity": pers + ["w6h_density_fill"],
        "ArmH_Personalized_RelDensity": pers + ["rel_density_shrunk"],
        "ArmI_Personalized_AbsAndRelDensity": pers + ["w6h_density_fill", "rel_density_shrunk"],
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
        for arm_name, cols in arms.items():
            s_mat = np.zeros((len(df_base), 4), dtype=float)
            for tr_idx, te_idx in splits:
                df_f = add_shrunk_contextual_features(df_base, tr_idx)
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(df_f[cols].iloc[tr_idx])).astype(np.float32)
                X_te = sc.transform(imp.transform(df_f[cols].iloc[te_idx])).astype(np.float32)
                estimator.fit(X=X_tr, T=T_all[tr_idx], delta=E_all[tr_idx])
                s_mat[te_idx] = estimator.S(X_te, HORIZONS)

            for i in range(len(df_base)):
                pred_rows.append(dict(
                    split_type=split_type, arm=arm_name, model="SurvivalPFN", row_idx=i,
                    patient=df_base["patient"].iloc[i], cohort=df_base["cohort"].iloc[i],
                    s_300=float(s_mat[i, 0]), s_900=float(s_mat[i, 1]),
                    s_1800=float(s_mat[i, 2]), s_3600=float(s_mat[i, 3]),
                    p_term_1h=float(1.0 - s_mat[i, 3]),
                ))
        print(f"SurvivalPFN finished {split_type}", flush=True)

    pd.DataFrame(pred_rows).to_parquet(OUT_DIR / "persist_oof_survivalpfn.parquet", index=False)
    print(f"Saved persist_oof_survivalpfn.parquet: {len(pred_rows)} rows")


if __name__ == "__main__":
    main()
