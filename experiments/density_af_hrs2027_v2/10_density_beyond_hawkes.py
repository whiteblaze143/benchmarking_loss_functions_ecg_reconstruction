#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 10 (Part A): Arms A-I (Burden, ConvHistory, ExpMemory, Hawkes-P +/- Density) for DiscreteLogit & LightGBM."""

from __future__ import annotations

from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SEED = 2027
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]


def expand_bins(df: pd.DataFrame) -> pd.DataFrame:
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
            w_bin = 1.0 if (ev == 1 or rem >= b1 - 1e-6) else max(dt / (b1 - b0), 1e-3)
            rows.append(dict(_row_idx=idx, patient=r.patient, cohort=r.cohort, bin=b_idx, event=ev, w_bin=w_bin))
    return pd.DataFrame(rows)


def get_arms() -> dict[str, list[str]]:
    return {
        "ArmA_Duration": [],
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


def main() -> None:
    df_base = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    hp_oof = pd.read_parquet(V2_DIR / "hawkes_p_oof_features.parquet")

    edf = expand_bins(df_base)
    n_bins = len(BIN_EDGES) - 1
    coh_levels = sorted(df_base["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df_base, df_base["event_60m"], groups=df_base["patient"])),
        "leave_one_cohort_out": [(np.where(df_base["cohort"] != c)[0], np.where(df_base["cohort"] == c)[0]) for c in coh_levels],
    }

    arms = get_arms()
    pred_rows = []
    for split_type, splits in split_configs.items():
        hp_sub = hp_oof[hp_oof["split_type"] == split_type].sort_values("row_idx").reset_index(drop=True)
        df = df_base.copy()
        for c in ["hawkes_p_lam1_pre", "hawkes_p_lam2_at_L", "hawkes_p_1h_prob", "hawkes_p_log_ratio"]:
            df[c] = hp_sub[c].to_numpy(float)

        for arm_name, cols in arms.items():
            s_logit = np.zeros((len(df), 4), dtype=float)
            s_lgb = np.zeros((len(df), 4), dtype=float)

            for tr_idx, te_idx in splits:
                if len(cols) > 0:
                    imp = SimpleImputer(strategy="median")
                    sc = StandardScaler()
                    X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
                    X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
                    X_all = np.zeros((len(df), len(cols)), dtype=float)
                    X_all[tr_idx] = X_tr
                    X_all[te_idx] = X_te
                else:
                    X_all = np.zeros((len(df), 0), dtype=float)

                tr_set = set(tr_idx.tolist())
                edf_tr = edf[edf["_row_idx"].isin(tr_set)]
                idx_tr = edf_tr["_row_idx"].to_numpy(int)
                bins_tr = np.eye(n_bins)[edf_tr["bin"].to_numpy(int)]
                if split_type == "patient_5fold_cv":
                    coh_tr = np.column_stack([(edf_tr["cohort"].to_numpy() == c).astype(float) for c in coh_levels[1:]])
                    coh_te = np.column_stack([(df["cohort"].iloc[te_idx].to_numpy() == c).astype(float) for c in coh_levels[1:]])
                    X_exp_tr = np.hstack([bins_tr, coh_tr, X_all[idx_tr]])
                else:
                    X_exp_tr = np.hstack([bins_tr, X_all[idx_tr]])

                clf = LogisticRegression(C=1.0, max_iter=1000)
                clf.fit(X_exp_tr, edf_tr["event"].to_numpy(int), sample_weight=edf_tr["w_bin"].to_numpy(float))

                s_cur = np.ones(len(te_idx), dtype=float)
                for b in range(n_bins):
                    bin_te = np.zeros((len(te_idx), n_bins), dtype=float)
                    bin_te[:, b] = 1.0
                    Xb = np.hstack([bin_te, coh_te, X_all[te_idx]]) if split_type == "patient_5fold_cv" else np.hstack([bin_te, X_all[te_idx]])
                    hb = clf.predict_proba(Xb)[:, 1]
                    s_cur = s_cur * (1.0 - hb)
                    s_logit[te_idx, b] = s_cur

                if len(cols) > 0:
                    X_lgb_tr = np.hstack([edf_tr["bin"].to_numpy(float)[:, None], X_all[idx_tr]])
                    gbm = lgb.LGBMClassifier(
                        n_estimators=80, max_depth=3, learning_rate=0.05,
                        min_child_samples=20, subsample=0.8, random_state=SEED, verbose=-1
                    )
                    gbm.fit(X_lgb_tr, edf_tr["event"].to_numpy(int), sample_weight=edf_tr["w_bin"].to_numpy(float))
                    s_g = np.ones(len(te_idx), dtype=float)
                    for b in range(n_bins):
                        Xb_g = np.hstack([np.full((len(te_idx), 1), float(b)), X_all[te_idx]])
                        hb_g = gbm.predict_proba(Xb_g)[:, 1]
                        s_g = s_g * (1.0 - hb_g)
                        s_lgb[te_idx, b] = s_g

            for m_name, s_mat, active in [("DiscreteLogit", s_logit, True), ("LightGBM", s_lgb, len(cols) > 0)]:
                if not active:
                    continue
                for i in range(len(df)):
                    pred_rows.append(
                        dict(
                            split_type=split_type, arm=arm_name, model=m_name, row_idx=i,
                            patient=df["patient"].iloc[i], cohort=df["cohort"].iloc[i],
                            s_300=float(s_mat[i, 0]), s_900=float(s_mat[i, 1]),
                            s_1800=float(s_mat[i, 2]), s_3600=float(s_mat[i, 3]),
                            p_term_1h=float(1.0 - s_mat[i, 3]),
                        )
                    )

    pd.DataFrame(pred_rows).to_parquet(V2_DIR / "v2_oof_partA.parquet", index=False)
    print(f"Saved v2_oof_partA.parquet: {len(pred_rows)} rows")


if __name__ == "__main__":
    main()
