#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF V1.1 Part 1: Isolate Ordinary PE vs Gamma PriorOnly vs Gamma PosteriorUpdated."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy import optimize
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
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


def fit_ordinary_pe(delta: np.ndarray, last_bin: np.ndarray, events: np.ndarray, X: np.ndarray, l2_reg: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Fit ordinary non-frailty piecewise-exponential survival (exact same bins & L2 reg)."""
    B, P = delta.shape[1], X.shape[1]

    def nll(params: np.ndarray) -> float:
        gamma = params[:B]
        beta = params[B:]
        eta = np.clip(X @ beta, -15.0, 15.0)
        log_lam = gamma[last_bin] + eta
        exp_g = np.exp(np.clip(gamma, -12.0, 8.0))
        Lam = np.exp(eta) * (delta @ exp_g)
        ll = float(np.sum(events * log_lam - Lam))
        pen = l2_reg * float(np.sum(beta ** 2)) + 1e-3 * float(np.sum((gamma - np.mean(gamma)) ** 2))
        return -ll + pen

    res = optimize.minimize(nll, np.zeros(B + P), method="L-BFGS-B", options={"maxiter": 400})
    return res.x[:B], res.x[B:]


def compute_ipcw(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(df))])
    w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
    return y, w


def main() -> None:
    df = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    # Verify strictly density-free covariates
    assert all("density" not in c for c in CONV_COLS), "Density leaked into density-free Arm D/F!"

    coh_levels = sorted(df["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df, df["event_60m"], groups=df["patient"])),
        "leave_one_cohort_out": [(np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0]) for c in coh_levels],
    }

    y1h, w1h = compute_ipcw(df, 3600.0)
    pred_records = []
    iso_rows = []
    boot_rows = []

    rng = np.random.default_rng(SEED)
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in coh_levels}
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in df["patient"].unique()}

    for split_type, splits in split_configs.items():
        p_ord = np.zeros(len(df))
        p_prior = np.zeros(len(df))
        p_post = np.zeros(len(df))

        for tr_idx, te_idx in splits:
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df[CONV_COLS].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df[CONV_COLS].iloc[te_idx]))
            X_all = np.zeros((len(df), len(CONV_COLS)))
            X_all[tr_idx] = X_tr
            X_all[te_idx] = X_te

            tr_df = df.iloc[tr_idx]
            delta_tr, lbin_tr = gf_mod.compute_bin_exposure_matrix(tr_df["remaining_sec"].to_numpy(float), tr_df["terminated"].to_numpy(int))
            ev_tr = tr_df["terminated"].to_numpy(float)

            # 1. Ordinary PE (no frailty)
            g_ord, b_ord = fit_ordinary_pe(delta_tr, lbin_tr, ev_tr, X_tr)
            S_ord = gf_mod.predict_pareto_survival(X_te, g_ord, b_ord, 1e6, np.zeros(len(te_idx)), np.zeros(len(te_idx)))
            p_ord[te_idx] = 1.0 - S_ord[:, 3]

            # 2. Hierarchical Gamma-frailty (same fitted gamma_h, beta_h, a_h)
            _, pt_codes = np.unique(tr_df["patient"].to_numpy(), return_inverse=True)
            g_h, b_h, a_h = gf_mod.fit_gamma_frailty_pe(delta_tr, lbin_tr, ev_tr, X_tr, pt_codes, int(pt_codes.max() + 1))

            # 2a. Population-prior marginalization only (N_prior=0, Lam_prior=0)
            S_prior = gf_mod.predict_pareto_survival(X_te, g_h, b_h, a_h, np.zeros(len(te_idx)), np.zeros(len(te_idx)))
            p_prior[te_idx] = 1.0 - S_prior[:, 3]

            # 2b. Exact same fitted model + sequential posterior updating (strictly offset <= onset)
            N_pr, Lam_pr, _ = gf_mod.compute_strictly_past_frailty(df, X_all, g_h, b_h, a_h)
            S_post = gf_mod.predict_pareto_survival(X_te, g_h, b_h, a_h, N_pr[te_idx], Lam_pr[te_idx])
            p_post[te_idx] = 1.0 - S_post[:, 3]

        for m_name, p_arr in [("Ordinary_PE_NoFrailty", p_ord), ("GammaFrailty_PriorOnly", p_prior), ("GammaFrailty_PosteriorUpdated", p_post)]:
            for i in range(len(df)):
                pred_records.append(dict(split_type=split_type, model=m_name, row_idx=i, patient=df["patient"].iloc[i], cohort=df["cohort"].iloc[i], p_term_1h=float(p_arr[i])))
            for weighting in ["episode_weighted", "patient_weighted"]:
                aucs, brs = [], []
                for c in coh_levels:
                    cm = df["cohort"].to_numpy() == c
                    bw = (1.0 / df.loc[cm, "patient"].map(df.loc[cm, "patient"].value_counts()).to_numpy(float)) if weighting == "patient_weighted" else np.ones(int(cm.sum()))
                    m = cm.copy()
                    w_sub = np.zeros(len(df))
                    w_sub[cm] = w1h[cm] * bw
                    m = w_sub > 0
                    aucs.append(float(roc_auc_score(y1h[m], p_arr[m], sample_weight=w_sub[m])))
                    brs.append(float(np.average((y1h[m] - p_arr[m]) ** 2, weights=w_sub[m])))
                iso_rows.append(dict(split_type=split_type, model=m_name, weighting=weighting, scope="MACRO_3COHORT_MEAN", auroc_1h=float(np.mean(aucs)), ipcw_brier_1h=float(np.mean(brs))))

        # Paired bootstraps isolating: (1) PosteriorUpdated vs PriorOnly, (2) PriorOnly vs OrdinaryPE
        for cname, p_new, p_base in [
            ("PosteriorUpdated_vs_PriorOnly_GenuineAdaptation", p_post, p_prior),
            ("PriorOnly_vs_OrdinaryPE_HierarchicalTraining", p_prior, p_ord),
            ("PosteriorUpdated_vs_OrdinaryPE_Total", p_post, p_ord),
        ]:
            da_c, db_c, obs_da, obs_db = {}, {}, [], []
            for c in coh_levels:
                mc = (df["cohort"].to_numpy() == c) & (w1h > 0)
                obs_da.append(float(roc_auc_score(y1h[mc], p_new[mc], sample_weight=w1h[mc]) - roc_auc_score(y1h[mc], p_base[mc], sample_weight=w1h[mc])))
                obs_db.append(float(np.average((y1h[mc] - p_new[mc]) ** 2, weights=w1h[mc]) - np.average((y1h[mc] - p_base[mc]) ** 2, weights=w1h[mc])))
                da_l, db_l = [], []
                for _ in range(N_BOOT):
                    sp = rng.choice(pts_by_coh[c], size=len(pts_by_coh[c]), replace=True)
                    idx = np.concatenate([pt_to_idx[p] for p in sp])
                    idx = idx[w1h[idx] > 0]
                    if len(np.unique(y1h[idx])) < 2:
                        continue
                    da_l.append(roc_auc_score(y1h[idx], p_new[idx], sample_weight=w1h[idx]) - roc_auc_score(y1h[idx], p_base[idx], sample_weight=w1h[idx]))
                    db_l.append(np.average((y1h[idx] - p_new[idx]) ** 2, weights=w1h[idx]) - np.average((y1h[idx] - p_base[idx]) ** 2, weights=w1h[idx]))
                da_c[c], db_c[c] = da_l, db_l
            nm = min(len(da_c[c]) for c in coh_levels)
            mda = np.mean([da_c[c][:nm] for c in coh_levels], axis=0)
            mdb = np.mean([db_c[c][:nm] for c in coh_levels], axis=0)
            boot_rows.append(dict(
                split_type=split_type, contrast=cname, scope="MACRO_3COHORT_MEAN",
                delta_auroc=float(np.mean(obs_da)), delta_auroc_ci_low=float(np.percentile(mda, 2.5)), delta_auroc_ci_high=float(np.percentile(mda, 97.5)),
                delta_brier=float(np.mean(obs_db)), delta_brier_ci_low=float(np.percentile(mdb, 2.5)), delta_brier_ci_high=float(np.percentile(mdb, 97.5)),
            ))

    pd.DataFrame(pred_records).to_parquet(V1_1_DIR / "isolated_adaptation_predictions.parquet", index=False)
    pd.DataFrame(iso_rows).to_csv(V1_1_DIR / "isolated_adaptation_metrics.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(V1_1_DIR / "isolated_adaptation_contrasts.csv", index=False)

    print("=== V1.1 Part 1: Isolation of Bayesian Adaptation (LOCO Macro) ===")
    print(pd.DataFrame(iso_rows)[(pd.DataFrame(iso_rows)["split_type"] == "leave_one_cohort_out")].to_string(index=False))
    print("\n=== Paired Bootstrap Contrasts (LOCO Macro) ===")
    print(pd.DataFrame(boot_rows)[pd.DataFrame(boot_rows)["split_type"] == "leave_one_cohort_out"].to_string(index=False))


if __name__ == "__main__":
    main()
