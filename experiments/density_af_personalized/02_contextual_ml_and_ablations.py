#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF Experiment 2 & 3: Contextual ML (DiscreteLogit & LightGBM) across Arms A-I with train-derived shrinkage."""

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

OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]
K_SHRINK = 2.0


def add_shrunk_contextual_features(df: pd.DataFrame, tr_idx: np.ndarray) -> pd.DataFrame:
    """Compute strictly train-derived empirical-Bayes shrunk past-only contextual features."""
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
    return {
        "ArmA_Duration": [],
        "ArmB_Burden": ["w6h_burden", "w6h_zero"],
        "ArmC_Burden_AbsDensity": ["w6h_burden", "w6h_zero", "w6h_density_fill"],
        "ArmD_ConvHistory": conv,
        "ArmE_ConvHistory_AbsDensity": conv + ["w6h_density_fill"],
        "ArmF_Personalized": pers,
        "ArmG_Personalized_AbsDensity": pers + ["w6h_density_fill"],
        "ArmH_Personalized_RelDensity": pers + ["rel_density_shrunk"],
        "ArmI_Personalized_AbsAndRelDensity": pers + ["w6h_density_fill", "rel_density_shrunk"],
    }


def main() -> None:
    df_base = pd.read_parquet(OUT_DIR / "personalized_episodes.parquet").reset_index(drop=True)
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
        for arm_name, cols in arms.items():
            s_logit = np.zeros((len(df_base), 4), dtype=float)
            s_lgb = np.zeros((len(df_base), 4), dtype=float)

            for tr_idx, te_idx in splits:
                df_f = add_shrunk_contextual_features(df_base, tr_idx)
                if len(cols) > 0:
                    imp = SimpleImputer(strategy="median")
                    sc = StandardScaler()
                    X_tr = sc.fit_transform(imp.fit_transform(df_f[cols].iloc[tr_idx]))
                    X_te = sc.transform(imp.transform(df_f[cols].iloc[te_idx]))
                    X_all = np.zeros((len(df_f), len(cols)), dtype=float)
                    X_all[tr_idx] = X_tr
                    X_all[te_idx] = X_te
                else:
                    X_all = np.zeros((len(df_f), 0), dtype=float)

                tr_set = set(tr_idx.tolist())
                edf_tr = edf[edf["_row_idx"].isin(tr_set)]
                idx_tr = edf_tr["_row_idx"].to_numpy(int)
                bins_tr = np.eye(n_bins)[edf_tr["bin"].to_numpy(int)]
                if split_type == "patient_5fold_cv":
                    coh_tr = np.column_stack([(edf_tr["cohort"].to_numpy() == c).astype(float) for c in coh_levels[1:]])
                    coh_te = np.column_stack([(df_f["cohort"].iloc[te_idx].to_numpy() == c).astype(float) for c in coh_levels[1:]])
                    X_exp_tr = np.hstack([bins_tr, coh_tr, X_all[idx_tr]])
                else:
                    X_exp_tr = np.hstack([bins_tr, X_all[idx_tr]])

                clf = LogisticRegression(C=1.0, max_iter=1000).fit(X_exp_tr, edf_tr["event"].to_numpy(int), sample_weight=edf_tr["w_bin"].to_numpy(float))
                s_cur = np.ones(len(te_idx), dtype=float)
                for b in range(n_bins):
                    bin_te = np.zeros((len(te_idx), n_bins), dtype=float)
                    bin_te[:, b] = 1.0
                    Xb = np.hstack([bin_te, coh_te, X_all[te_idx]]) if split_type == "patient_5fold_cv" else np.hstack([bin_te, X_all[te_idx]])
                    s_cur = s_cur * (1.0 - clf.predict_proba(Xb)[:, 1])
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
                        s_g = s_g * (1.0 - gbm.predict_proba(Xb_g)[:, 1])
                        s_lgb[te_idx, b] = s_g

            for m_name, s_mat, active in [("DiscreteLogit", s_logit, True), ("LightGBM", s_lgb, len(cols) > 0)]:
                if not active:
                    continue
                for i in range(len(df_base)):
                    pred_rows.append(dict(
                        split_type=split_type, arm=arm_name, model=m_name, row_idx=i,
                        patient=df_base["patient"].iloc[i], cohort=df_base["cohort"].iloc[i],
                        s_300=float(s_mat[i, 0]), s_900=float(s_mat[i, 1]),
                        s_1800=float(s_mat[i, 2]), s_3600=float(s_mat[i, 3]),
                        p_term_1h=float(1.0 - s_mat[i, 3]),
                    ))

    pd.DataFrame(pred_rows).to_parquet(OUT_DIR / "persist_oof_partA.parquet", index=False)
    print(f"Saved persist_oof_partA.parquet: {len(pred_rows)} rows")


if __name__ == "__main__":
    main()
