#!/usr/bin/env python3
"""Experiment 4: Multi-timescale temporal organization and exponential memory ablation."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]


def compute_ipcw(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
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


def build_feature_matrix(df: pd.DataFrame, feat_names: list[str]) -> np.ndarray:
    cols = []
    for f in feat_names:
        cols.append(df[f].to_numpy(float))
    return np.column_stack(cols) if cols else np.zeros((len(df), 0), dtype=float)


def prepare_multiscale_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    for w in ["30m", "1h", "3h", "6h"]:
        out[f"w{w}_zero"] = (out[f"w{w}_status"] == "zero_af_burden").astype(float)
        out[f"w{w}_cont"] = (out[f"w{w}_status"] == "continuous_af").astype(float)
        out[f"w{w}_density_fill"] = out[f"w{w}_density"].fillna(0.0)
        out[f"w{w}_agg_fill"] = out[f"w{w}_aggregation"].fillna(0.0)
        out[f"w{w}_log_runs"] = np.log1p(out[f"w{w}_runs"].fillna(0.0))
        out[f"w{w}_longest_share_fill"] = out[f"w{w}_longest_share"].fillna(0.0)
        out[f"w{w}_log_recency"] = np.log1p(out[f"w{w}_recency_sec"].fillna(21600.0))
    out["log_exact_last_dur"] = np.log1p(out["exact_last_af_dur_sec"].fillna(0.0))
    out["log_exact_last_gap"] = np.log1p(out["exact_last_nonaf_gap_sec"].fillna(21600.0))
    out["has_prior_af"] = out["exact_last_af_dur_sec"].notna().astype(float)
    return out


def main() -> None:
    lm = pd.read_csv(OUT_DIR / "density_af_landmark_manifest.csv")
    df6 = prepare_multiscale_df(lm[lm["landmark_min"] == 6])
    y_all, w_all = compute_ipcw(df6, 3600.0)

    def win_feats(w: str) -> list[str]:
        return [
            f"w{w}_burden",
            f"w{w}_density_fill",
            f"w{w}_zero",
            f"w{w}_cont",
            f"w{w}_agg_fill",
            f"w{w}_log_runs",
            f"w{w}_longest_share_fill",
            f"w{w}_log_recency",
        ]

    exp_feats = [f"exp_occ_{t}" for t in ["5m", "15m", "30m", "60m", "180m"]] + [
        f"exp_trans_{t}" for t in ["5m", "15m", "30m", "60m", "180m"]
    ]
    prior_feats = ["log_exact_last_dur", "log_exact_last_gap", "has_prior_af"]

    feature_sets = {
        "01_6h_Burden": ["w6h_burden", "w6h_zero"],
        "02_6h_Primary_Burden_Density": ["w6h_burden", "w6h_density_fill", "w6h_zero"],
        "03_Timescale_30m": win_feats("30m"),
        "04_Timescale_1h": win_feats("1h"),
        "05_Timescale_3h": win_feats("3h"),
        "06_Timescale_6h_Full": win_feats("6h") + prior_feats,
        "07_MultiTimescale_30m_1h_3h_6h": win_feats("30m") + win_feats("1h") + win_feats("3h") + win_feats("6h") + prior_feats,
        "08_ExpMemory_Only": exp_feats,
        "09_6h_Primary_Plus_ExpMemory": ["w6h_burden", "w6h_density_fill", "w6h_zero"] + exp_feats,
        "10_All_Temporal_Representations": win_feats("30m") + win_feats("1h") + win_feats("3h") + win_feats("6h") + prior_feats + exp_feats,
    }

    edf = expand_bins(df6)
    n_bins = len(BIN_EDGES) - 1
    coh_levels = sorted(df6["cohort"].unique().tolist())

    def fit_predict_cv(feat_cols: list[str], split_type: str) -> np.ndarray:
        X_raw = build_feature_matrix(df6, feat_cols)
        oof_p = np.zeros(len(df6), dtype=float)
        if split_type == "patient_5fold_cv":
            gkf = GroupKFold(n_splits=5)
            splits = list(gkf.split(df6, df6["event_60m"], groups=df6["patient"]))
        else:
            splits = [
                (np.where(df6["cohort"] != c)[0], np.where(df6["cohort"] == c)[0])
                for c in coh_levels
            ]

        for tr_idx, te_idx in splits:
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_raw[tr_idx])
            X_te_s = scaler.transform(X_raw[te_idx])
            X_full_s = np.zeros((len(df6), X_tr_s.shape[1]), dtype=float)
            X_full_s[tr_idx] = X_tr_s
            X_full_s[te_idx] = X_te_s

            tr_set = set(tr_idx.tolist())
            edf_tr = edf[edf["_row_idx"].isin(tr_set)]
            idx_tr = edf_tr["_row_idx"].to_numpy(int)
            bins_tr = np.eye(n_bins)[edf_tr["bin"].to_numpy(int)]
            if split_type == "patient_5fold_cv":
                coh_tr = np.column_stack([(edf_tr["cohort"].to_numpy() == c).astype(float) for c in coh_levels[1:]])
                X_exp_tr = np.hstack([bins_tr, coh_tr, X_full_s[idx_tr]])
            else:
                X_exp_tr = np.hstack([bins_tr, X_full_s[idx_tr]])

            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(X_exp_tr, edf_tr["event"].to_numpy(int), sample_weight=edf_tr["w_bin"].to_numpy(float))

            surv = np.ones(len(te_idx), dtype=float)
            if split_type == "patient_5fold_cv":
                coh_te = np.column_stack([(df6["cohort"].iloc[te_idx].to_numpy() == c).astype(float) for c in coh_levels[1:]])
            for b in range(n_bins):
                bin_te = np.zeros((len(te_idx), n_bins), dtype=float)
                bin_te[:, b] = 1.0
                if split_type == "patient_5fold_cv":
                    Xb = np.hstack([bin_te, coh_te, X_full_s[te_idx]])
                else:
                    Xb = np.hstack([bin_te, X_full_s[te_idx]])
                hb = clf.predict_proba(Xb)[:, 1]
                surv *= (1.0 - hb)
            oof_p[te_idx] = 1.0 - surv
        return oof_p

    results = []
    rng = np.random.default_rng(SEED)
    patients = df6["patient"].unique()
    pt_to_idx = {p: np.where(df6["patient"].to_numpy() == p)[0] for p in patients}
    mask = w_all > 0

    for split_type in ["patient_5fold_cv", "leave_one_cohort_out"]:
        preds = {}
        for name, cols in feature_sets.items():
            preds[name] = fit_predict_cv(cols, split_type)
        ref_p = preds["02_6h_Primary_Burden_Density"]

        for name, cols in feature_sets.items():
            p = np.clip(preds[name], 1e-6, 1 - 1e-6)
            auroc = float(roc_auc_score(y_all[mask], p[mask], sample_weight=w_all[mask]))
            brier = float(np.average((y_all[mask] - p[mask]) ** 2, weights=w_all[mask]))
            ll = float(-log_loss(y_all[mask], p[mask], sample_weight=w_all[mask]))

            d_auc = auroc - float(roc_auc_score(y_all[mask], ref_p[mask], sample_weight=w_all[mask]))
            d_brier = brier - float(np.average((y_all[mask] - ref_p[mask]) ** 2, weights=w_all[mask]))

            # Patient-bootstrap CIs for delta vs 02_6h_Primary_Burden_Density
            b_da, b_db = [], []
            for _ in range(N_BOOT):
                s_pts = rng.choice(patients, size=len(patients), replace=True)
                idx = np.concatenate([pt_to_idx[pt] for pt in s_pts])
                idx = idx[w_all[idx] > 0]
                if len(np.unique(y_all[idx])) < 2:
                    continue
                auc_m = roc_auc_score(y_all[idx], p[idx], sample_weight=w_all[idx])
                auc_r = roc_auc_score(y_all[idx], ref_p[idx], sample_weight=w_all[idx])
                br_m = np.average((y_all[idx] - p[idx]) ** 2, weights=w_all[idx])
                br_r = np.average((y_all[idx] - ref_p[idx]) ** 2, weights=w_all[idx])
                b_da.append(auc_m - auc_r)
                b_db.append(br_m - br_r)

            da_lo, da_hi = np.percentile(b_da, [2.5, 97.5]) if b_da else (np.nan, np.nan)
            db_lo, db_hi = np.percentile(b_db, [2.5, 97.5]) if b_db else (np.nan, np.nan)
            results.append(
                dict(
                    split_type=split_type,
                    representation=name,
                    n_features=len(cols),
                    n_episodes=len(df6),
                    n_patients=int(df6["patient"].nunique()),
                    auroc_1h=auroc,
                    ipcw_brier_1h=brier,
                    loglik_1h=ll,
                    delta_auroc_vs_primary=d_auc,
                    delta_auroc_ci_low=float(da_lo),
                    delta_auroc_ci_high=float(da_hi),
                    delta_brier_vs_primary=d_brier,
                    delta_brier_ci_low=float(db_lo),
                    delta_brier_ci_high=float(db_hi),
                )
            )

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "multiscale_history_ablation.csv", index=False)

    print("=== Experiment 4: Multi-Timescale & Exponential Memory ===")
    for st in ["patient_5fold_cv", "leave_one_cohort_out"]:
        print(f"\n[{st}]")
        sub = res_df[res_df["split_type"] == st][
            ["representation", "n_features", "auroc_1h", "ipcw_brier_1h", "delta_auroc_vs_primary", "delta_auroc_ci_low", "delta_auroc_ci_high", "delta_brier_vs_primary"]
        ]
        print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
