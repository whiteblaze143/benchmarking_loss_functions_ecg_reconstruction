#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF V1.1 Part 2: Fixed-target sequential adaptation learning curves (k = 0, 1, 2, 3, 5, All)."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
P_DIR = REPO_ROOT / "experiments" / "density_af_personalized"
V1_1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(P_DIR))
from importlib import import_module
gf_mod = import_module("01_hierarchical_gamma_frailty")

SEED = 2027
N_BOOT = 1000
CONV_COLS = [
    "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
    "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
]


def compute_ipcw(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(df))])
    w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
    return y, w


def compute_k_prior_frailty(
    df: pd.DataFrame,
    X_all: np.ndarray,
    gamma_h: np.ndarray,
    beta_h: np.ndarray,
    a_h: float,
    k_recent: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (N_prior, Lam_prior) using ONLY the most recent `k_recent` prior >=6m episodes (or all if None)."""
    delta_all, _ = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
    eta = np.clip(X_all @ beta_h, -15.0, 15.0)
    Lam_all = np.exp(eta) * (delta_all @ np.exp(np.clip(gamma_h, -12.0, 8.0)))
    ev_all = df["terminated"].to_numpy(float)

    N_pr = np.zeros(len(df), dtype=float)
    Lam_pr = np.zeros(len(df), dtype=float)
    for (_, _), g in df.groupby(["cohort", "record"]):
        g_s = g.sort_values("onset_sec")
        idxs = g_s.index.to_numpy()
        onsets = g_s["onset_sec"].to_numpy(float)
        offsets = g_s["offset_sec"].to_numpy(float)
        for pos_j in range(len(idxs)):
            cur_on = onsets[pos_j]
            elig_pos = [pos_l for pos_l in range(pos_j) if offsets[pos_l] <= cur_on + 1e-6]
            if k_recent is not None:
                elig_pos = elig_pos[-k_recent:] if k_recent > 0 else []
            N_pr[idxs[pos_j]] = sum(ev_all[idxs[l]] for l in elig_pos)
            Lam_pr[idxs[pos_j]] = sum(Lam_all[idxs[l]] for l in elig_pos)
    return N_pr, Lam_pr


def main() -> None:
    df = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    y1h, w1h = compute_ipcw(df, 3600.0)
    coh_levels = sorted(df["cohort"].unique().tolist())

    # Fixed target mask: n_prior_ge6m >= 5 (strictly >=5 prior >=6m frailty-update episodes)
    target_mask = (df["n_prior_ge6m"] >= 5).to_numpy(bool)
    n_comp5 = int((df["n_prior_complete_ep"] >= 5).sum())
    print(f"Fixed target population (n_prior_ge6m >= 5): {int(target_mask.sum())} episodes across {df.loc[target_mask, 'patient'].nunique()} patients "
          f"(vs n_prior_complete_ep >= 5: {n_comp5} episodes)")

    # Fit LOCO population parameters ONCE per cohort fold and hold fixed across all k!
    k_levels: list[int | None] = [0, 1, 2, 3, 5, None]
    p_by_k = {str(k) if k is not None else "All": np.zeros(len(df)) for k in k_levels}

    for c in coh_levels:
        tr_idx = np.where(df["cohort"] != c)[0]
        te_idx = np.where(df["cohort"] == c)[0]
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(df[CONV_COLS].iloc[tr_idx]))
        X_te = sc.transform(imp.transform(df[CONV_COLS].iloc[te_idx]))
        X_all = np.zeros((len(df), len(CONV_COLS)))
        X_all[tr_idx] = X_tr
        X_all[te_idx] = X_te

        tr_df = df.iloc[tr_idx]
        delta_tr, lbin_tr = gf_mod.compute_bin_exposure_matrix(tr_df["remaining_sec"].to_numpy(float), tr_df["terminated"].to_numpy(int))
        _, pt_codes = np.unique(tr_df["patient"].to_numpy(), return_inverse=True)
        g_h, b_h, a_h = gf_mod.fit_gamma_frailty_pe(delta_tr, lbin_tr, tr_df["terminated"].to_numpy(float), X_tr, pt_codes, int(pt_codes.max() + 1))

        for k in k_levels:
            k_lbl = str(k) if k is not None else "All"
            N_pr, Lam_pr = compute_k_prior_frailty(df, X_all, g_h, b_h, a_h, k)
            S_k = gf_mod.predict_pareto_survival(X_te, g_h, b_h, a_h, N_pr[te_idx], Lam_pr[te_idx])
            p_by_k[k_lbl][te_idx] = 1.0 - S_k[:, 3]

    # Score on identical fixed target episodes (target_mask & w1h > 0) with 1,000 patient bootstraps vs k=0
    m_eval = target_mask & (w1h > 0)
    sub_pts = df.loc[m_eval, "patient"].unique()
    pt_idx = {p: np.where((df["patient"].to_numpy() == p) & m_eval)[0] for p in sub_pts}
    rng = np.random.default_rng(SEED)
    p0 = p_by_k["0"]

    rows = []
    for k in k_levels:
        k_lbl = str(k) if k is not None else "All"
        pk = p_by_k[k_lbl]
        auc = float(roc_auc_score(y1h[m_eval], pk[m_eval], sample_weight=w1h[m_eval]))
        br = float(np.average((y1h[m_eval] - pk[m_eval]) ** 2, weights=w1h[m_eval]))
        obs_da = auc - float(roc_auc_score(y1h[m_eval], p0[m_eval], sample_weight=w1h[m_eval]))
        obs_db = br - float(np.average((y1h[m_eval] - p0[m_eval]) ** 2, weights=w1h[m_eval]))

        if k_lbl == "0":
            da_lo = da_hi = db_lo = db_hi = 0.0
        else:
            da_l, db_l = [], []
            for _ in range(N_BOOT):
                sp = rng.choice(sub_pts, size=len(sub_pts), replace=True)
                idx = np.concatenate([pt_idx[p] for p in sp])
                if len(np.unique(y1h[idx])) < 2:
                    continue
                da_l.append(roc_auc_score(y1h[idx], pk[idx], sample_weight=w1h[idx]) - roc_auc_score(y1h[idx], p0[idx], sample_weight=w1h[idx]))
                db_l.append(np.average((y1h[idx] - pk[idx]) ** 2, weights=w1h[idx]) - np.average((y1h[idx] - p0[idx]) ** 2, weights=w1h[idx]))
            da_lo, da_hi = float(np.percentile(da_l, 2.5)), float(np.percentile(da_l, 97.5))
            db_lo, db_hi = float(np.percentile(db_l, 2.5)), float(np.percentile(db_l, 97.5))

        rows.append(dict(
            k_prior_ge6m=k_lbl,
            n_target_episodes=int(target_mask.sum()),
            n_target_patients=int(len(sub_pts)),
            auroc_1h=auc, ipcw_brier_1h=br,
            delta_auroc_vs_0=obs_da, delta_auroc_ci_low=da_lo, delta_auroc_ci_high=da_hi,
            delta_brier_vs_0=obs_db, delta_brier_ci_low=db_lo, delta_brier_ci_high=db_hi,
        ))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(V1_1_DIR / "fixed_target_learning_curves.csv", index=False)
    print("\n=== V1.1 Part 2: Fixed-Target Learning Curves (Identical Targets, n_prior_ge6m >= 5) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
