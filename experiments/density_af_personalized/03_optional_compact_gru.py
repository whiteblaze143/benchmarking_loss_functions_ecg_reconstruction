#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF Experiment 4: Optional compact 16-unit ordered-history GRU secondary comparator."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
OUT_DIR = Path(__file__).resolve().parent
SEED = 2027
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]


def build_full_history_sequences(df: pd.DataFrame, max_len: int = 20) -> np.ndarray:
    """Ordered sequence of strictly preceding (log_af_dur, log_nonaf_gap, obs_mask) in same recording."""
    episodes_all = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    ep_by_rec = {
        k: g.sort_values("onset_sec")
        for k, g in episodes_all.groupby(["cohort", "record"])
    }
    seqs = np.zeros((len(df), max_len, 3), dtype=np.float32)
    for i, r in enumerate(df.itertuples(index=False)):
        t_on = float(r.onset_sec)
        rec_df = ep_by_rec.get((r.cohort, r.record))
        if rec_df is None:
            continue
        prior = rec_df[rec_df["offset_sec"] <= t_on + 1e-6].tail(max_len)
        if len(prior) == 0:
            continue
        onsets = prior["onset_sec"].to_numpy(float)
        offsets = prior["offset_sec"].to_numpy(float)
        durs = prior["dur_sec"].to_numpy(float)
        off_pad = max_len - len(prior)
        for j in range(len(prior)):
            gap = (onsets[j + 1] - offsets[j]) if (j + 1 < len(prior)) else (t_on - offsets[j])
            seqs[i, off_pad + j, 0] = np.log1p(max(0.0, durs[j]))
            seqs[i, off_pad + j, 1] = np.log1p(max(0.0, gap))
            seqs[i, off_pad + j, 2] = 1.0
    return seqs


class CompactPersonalizedGRU(nn.Module):
    def __init__(self, seq_dim: int = 3, tab_dim: int = 10, hidden: int = 16, n_bins: int = 4):
        super().__init__()
        self.gru = nn.GRU(seq_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + tab_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(16, n_bins),
        )

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(seq)
        return self.head(torch.cat([h.squeeze(0), tab], dim=-1))


def train_eval_gru(seq_tr, tab_tr, rem_tr, term_tr, seq_te, tab_te) -> np.ndarray:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompactPersonalizedGRU(seq_dim=3, tab_dim=tab_tr.shape[1], hidden=16, n_bins=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)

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
        loss = (bce(model(s_tr, t_tr), y_t) * m_t).sum() / (m_t.sum() + 1e-6)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        haz = torch.sigmoid(
            model(torch.tensor(seq_te, dtype=torch.float32, device=device), torch.tensor(tab_te, dtype=torch.float32, device=device))
        ).cpu().numpy()
    return np.cumprod(1.0 - haz, axis=1)


def main() -> None:
    df_base = pd.read_parquet(OUT_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    seqs = build_full_history_sequences(df_base, max_len=20)
    coh_levels = sorted(df_base["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df_base, df_base["event_60m"], groups=df_base["patient"])),
        "leave_one_cohort_out": [(np.where(df_base["cohort"] != c)[0], np.where(df_base["cohort"] == c)[0]) for c in coh_levels],
    }

    conv = ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"]
    arms = {
        "ArmF_Personalized": conv,
        "ArmI_Personalized_AbsAndRelDensity": conv + ["w6h_density_fill", "rel_density_raw"],
    }
    df_base["rel_density_raw"] = df_base["w6h_density_fill"] - df_base["hist_mean_density"].fillna(df_base["w6h_density_fill"])

    pred_rows = []
    for split_type, splits in split_configs.items():
        for arm_name, cols in arms.items():
            s_mat = np.zeros((len(df_base), 4), dtype=float)
            for tr_idx, te_idx in splits:
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(df_base[cols].iloc[tr_idx]))
                X_te = sc.transform(imp.transform(df_base[cols].iloc[te_idx]))
                s_mat[te_idx] = train_eval_gru(
                    seqs[tr_idx], X_tr,
                    df_base["remaining_sec"].iloc[tr_idx].to_numpy(float),
                    df_base["terminated"].iloc[tr_idx].to_numpy(bool),
                    seqs[te_idx], X_te,
                )
            for i in range(len(df_base)):
                pred_rows.append(dict(
                    split_type=split_type, arm=arm_name, model="CompactGRU", row_idx=i,
                    patient=df_base["patient"].iloc[i], cohort=df_base["cohort"].iloc[i],
                    s_300=float(s_mat[i, 0]), s_900=float(s_mat[i, 1]),
                    s_1800=float(s_mat[i, 2]), s_3600=float(s_mat[i, 3]),
                    p_term_1h=float(1.0 - s_mat[i, 3]),
                ))

    pd.DataFrame(pred_rows).to_parquet(OUT_DIR / "persist_oof_gru.parquet", index=False)
    print(f"Saved persist_oof_gru.parquet: {len(pred_rows)} rows")


if __name__ == "__main__":
    main()
