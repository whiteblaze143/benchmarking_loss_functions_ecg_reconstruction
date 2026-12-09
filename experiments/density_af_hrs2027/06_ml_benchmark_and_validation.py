#!/usr/bin/env python3
"""Experiment 6 (Part A): Arms A-H with Spline Discrete-Time Survival, LightGBM, and Compact GRU."""

from __future__ import annotations

from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 1000
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]
HORIZONS_EVAL = [300.0, 900.0, 1800.0, 3600.0]


def compute_ipcw_at_horizon(df: pd.DataFrame, horizon: float) -> tuple[np.ndarray, np.ndarray]:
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


def build_ordered_history_sequences(df: pd.DataFrame, max_len: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build ordered sequence of up to `max_len` prior (log_dur, log_gap) episodes in 6h lookback."""
    runs_df = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    runs_by_rec = {}
    for key, g in runs_df.groupby(["cohort", "record"]):
        g = g.sort_values("onset_sec")
        runs_by_rec[key] = list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float)))

    seqs = np.zeros((len(df), max_len, 2), dtype=np.float32)
    # Also summary features of the last 3 episodes for tabular Arm G
    tab_ord = np.zeros((len(df), 4), dtype=np.float32)
    for i, r in enumerate(df.itertuples(index=False)):
        t_on = float(r.onset_sec)
        w0 = t_on - 21600.0
        clips = [(max(w0, a), min(t_on, b)) for a, b in runs_by_rec.get((r.cohort, r.record), []) if a < t_on - 1e-6 and b > w0]
        if not clips:
            continue
        clips = clips[-max_len:]
        for j, (a, b) in enumerate(clips):
            dur = max(0.0, b - a)
            gap = (clips[j + 1][0] - b) if j + 1 < len(clips) else (t_on - b)
            seqs[i, j + (max_len - len(clips)), 0] = np.log1p(dur)
            seqs[i, j + (max_len - len(clips)), 1] = np.log1p(max(0.0, gap))
        durs = [b - a for a, b in clips]
        gaps = [clips[j + 1][0] - clips[j][1] for j in range(len(clips) - 1)]
        tab_ord[i, 0] = np.log1p(durs[-1])
        tab_ord[i, 1] = np.log1p(durs[-2]) if len(durs) >= 2 else 0.0
        tab_ord[i, 2] = np.log1p(gaps[-1]) if gaps else np.log1p(21600.0)
        tab_ord[i, 3] = float(durs[-1] - durs[0]) / 3600.0 if len(durs) >= 2 else 0.0
    return seqs, tab_ord


class CompactGRUSurvival(nn.Module):
    def __init__(self, seq_dim: int = 2, tab_dim: int = 10, hidden: int = 16, n_bins: int = 4):
        super().__init__()
        self.gru = nn.GRU(seq_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + tab_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, n_bins),
        )

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(seq)
        x = torch.cat([h.squeeze(0), tab], dim=-1)
        return self.head(x)  # logits for each discrete bin


def train_predict_gru(
    seq_tr: np.ndarray,
    tab_tr: np.ndarray,
    rem_tr: np.ndarray,
    term_tr: np.ndarray,
    seq_te: np.ndarray,
    tab_te: np.ndarray,
) -> np.ndarray:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompactGRUSurvival(seq_dim=2, tab_dim=tab_tr.shape[1], hidden=16, n_bins=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    # Precompute discrete bin targets & masks per episode
    n = len(rem_tr)
    y_mat = np.zeros((n, 4), dtype=np.float32)
    m_mat = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        rem, term = float(rem_tr[i]), bool(term_tr[i])
        for b, (b0, b1) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
            if rem <= b0:
                break
            dt = min(rem, b1) - b0
            if dt <= 1e-6:
                continue
            ev = 1.0 if (term and rem <= b1 + 1e-6) else 0.0
            y_mat[i, b] = ev
            m_mat[i, b] = 1.0 if (ev == 1.0 or rem >= b1 - 1e-6) else max(dt / (b1 - b0), 1e-3)

    s_tr = torch.tensor(seq_tr, dtype=torch.float32, device=device)
    t_tr = torch.tensor(tab_tr, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_mat, dtype=torch.float32, device=device)
    m_t = torch.tensor(m_mat, dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    model.train()
    for _ in range(120):
        opt.zero_grad()
        logits = model(s_tr, t_tr)
        loss = (bce(logits, y_t) * m_t).sum() / (m_t.sum() + 1e-6)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        s_te = torch.tensor(seq_te, dtype=torch.float32, device=device)
        t_te = torch.tensor(tab_te, dtype=torch.float32, device=device)
        haz = torch.sigmoid(model(s_te, t_te)).cpu().numpy()
    # Cumulative survival across [300, 900, 1800, 3600]
    surv = np.cumprod(1.0 - haz, axis=1)
    return surv  # shape (n_te, 4)


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "electrophysiological_episodes.parquet").reset_index(drop=True)
    # Prepare clean tabular features
    df["w6h_zero"] = (df["w6h_status"] == "zero_af_burden").astype(float)
    df["w6h_density_fill"] = df["w6h_density"].fillna(0.0)
    df["w6h_log_runs"] = np.log1p(df["w6h_runs"].fillna(0.0))
    df["w6h_log_recency"] = np.log1p(df["w6h_recency_sec"].fillna(21600.0))
    df["w6h_longest_share_fill"] = df["w6h_longest_share"].fillna(0.0)
    df["log_exact_last_dur"] = np.log1p(df["exact_last_af_dur_sec"].fillna(0.0))
    df["has_prior_af"] = df["exact_last_af_dur_sec"].notna().astype(float)
    df["w30m_density_fill"] = df["w30m_density"].fillna(0.0)
    df["w1h_density_fill"] = df["w1h_density"].fillna(0.0)
    df["sqi_pass_f"] = df["sqi_pass"].astype(float)

    seqs, tab_ord = build_ordered_history_sequences(df, max_len=12)
    for k, col in enumerate(["ord_last1_dur", "ord_last2_dur", "ord_last_gap", "ord_dur_trend"]):
        df[col] = tab_ord[:, k]

    # Save enriched dataset for SurvivalPFN script
    df.to_parquet(OUT_DIR / "ml_benchmark_dataset.parquet", index=False)

    arms = {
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
        "ArmF_Multiscale_Memory": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill",
            "w30m_burden", "w30m_density_fill", "w1h_burden", "w1h_density_fill",
            "exp_occ_15m", "exp_occ_60m", "exp_trans_15m", "exp_trans_60m",
        ],
        "ArmG_OrderedHistory": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill",
            "w30m_burden", "w30m_density_fill", "w1h_burden", "w1h_density_fill",
            "exp_occ_15m", "exp_occ_60m", "exp_trans_15m", "exp_trans_60m",
            "ord_last1_dur", "ord_last2_dur", "ord_last_gap", "ord_dur_trend",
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

    edf = expand_bins(df)
    n_bins = len(BIN_EDGES) - 1
    coh_levels = sorted(df["cohort"].unique().tolist())

    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df, df["event_60m"], groups=df["patient"])),
        "leave_one_cohort_out": [
            (np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0])
            for c in coh_levels
        ],
    }

    pred_records = []
    for split_type, splits in split_configs.items():
        for arm_name, cols in arms.items():
            # 1. Spline / Regularized Discrete-Time Logit
            surv_logit = np.zeros((len(df), 4), dtype=float)
            # 2. LightGBM Discrete-Time Survival (for Arms B-H)
            surv_lgb = np.zeros((len(df), 4), dtype=float)
            # 3. Compact GRU (for Arm G and Arm H)
            surv_gru = np.zeros((len(df), 4), dtype=float)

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
                    surv_logit[te_idx, b] = s_cur

                if len(cols) > 0:
                    # LightGBM discrete-time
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
                        surv_lgb[te_idx, b] = s_g

                if arm_name in ("ArmG_OrderedHistory", "ArmH_Plus_ECG_Physiology"):
                    surv_gru[te_idx] = train_predict_gru(
                        seqs[tr_idx], X_all[tr_idx],
                        df["remaining_sec"].iloc[tr_idx].to_numpy(float),
                        df["terminated"].iloc[tr_idx].to_numpy(bool),
                        seqs[te_idx], X_all[te_idx],
                    )

            for m_name, s_mat, active in [
                ("DiscreteLogit", surv_logit, True),
                ("LightGBM", surv_lgb, len(cols) > 0),
                ("CompactGRU", surv_gru, arm_name in ("ArmG_OrderedHistory", "ArmH_Plus_ECG_Physiology")),
            ]:
                if not active:
                    continue
                for i in range(len(df)):
                    pred_records.append(
                        dict(
                            split_type=split_type,
                            arm=arm_name,
                            model=m_name,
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

    pred_df = pd.DataFrame(pred_records)
    pred_df.to_parquet(OUT_DIR / "oof_predictions_partA.parquet", index=False)
    print(f"Saved oof_predictions_partA.parquet: {len(pred_df)} rows")


if __name__ == "__main__":
    main()
