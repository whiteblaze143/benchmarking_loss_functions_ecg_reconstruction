#!/home/mithunmanivannan/.venv/bin/python3
"""PERSIST-AF Experiment 1: Hierarchical Bayesian Gamma-Frailty Piecewise-Exponential Survival."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

OUT_DIR = Path(__file__).resolve().parent
# Piecewise-exponential bins in hours after 6-min landmark: [0-5m, 5-15m, 15-30m, 30-60m, 60m+]
BIN_EDGES_H = np.array([0.0, 300.0 / 3600.0, 900.0 / 3600.0, 1800.0 / 3600.0, 3600.0 / 3600.0, 1e6])
HORIZONS_S = [300.0, 900.0, 1800.0, 3600.0]


def compute_bin_exposure_matrix(rem_sec: np.ndarray, term: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (Delta: N x B exposure in hours, last_bin: N int index of event bin)."""
    t_h = np.maximum(rem_sec / 3600.0, 1e-6)
    n = len(t_h)
    B = len(BIN_EDGES_H) - 1
    delta = np.zeros((n, B), dtype=float)
    last_bin = np.zeros(n, dtype=int)
    for b in range(B):
        lo, hi = BIN_EDGES_H[b], BIN_EDGES_H[b + 1]
        exp_b = np.clip(t_h - lo, 0.0, hi - lo)
        delta[:, b] = exp_b
        in_b = (t_h > lo) & (t_h <= hi)
        last_bin[in_b] = b
    last_bin[t_h > BIN_EDGES_H[-2]] = B - 1
    return delta, last_bin


def fit_gamma_frailty_pe(
    delta: np.ndarray,
    last_bin: np.ndarray,
    events: np.ndarray,
    X: np.ndarray,
    pt_codes: np.ndarray,
    n_pts: int,
    l2_reg: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit piecewise-exponential + Gamma(a, a) frailty via exact marginal log-likelihood."""
    B = delta.shape[1]
    P = X.shape[1]

    def nll(params: np.ndarray) -> float:
        gamma = params[:B]
        beta = params[B : B + P]
        a = float(np.exp(np.clip(params[B + P], -3.0, 5.0)))  # Gamma shape=rate=a

        eta = np.clip(X @ beta, -15.0, 15.0) if P > 0 else np.zeros(len(delta))
        # Log hazard at event bin: gamma[last_bin] + eta
        log_lam_ev = gamma[last_bin] + eta
        # Cumulative hazard per episode: exp(eta) * sum_b delta_b * exp(gamma_b)
        exp_gamma = np.exp(np.clip(gamma, -12.0, 8.0))
        Lam_ep = np.exp(eta) * (delta @ exp_gamma)

        # Aggregate per patient
        sum_ev = np.bincount(pt_codes, weights=events, minlength=n_pts)
        sum_Lam = np.bincount(pt_codes, weights=Lam_ep, minlength=n_pts)

        # Exact Gamma-Poisson marginal log-likelihood summed over patients + event terms
        ll_ep = float(np.sum(events * log_lam_ev))
        ll_pt = float(
            np.sum(
                a * np.log(a)
                - special.gammaln(a)
                + special.gammaln(a + sum_ev)
                - (a + sum_ev) * np.log(a + sum_Lam)
            )
        )
        pen = l2_reg * float(np.sum(beta ** 2)) + 1e-3 * float(np.sum((gamma - np.mean(gamma)) ** 2))
        return -(ll_ep + ll_pt) + pen

    init = np.zeros(B + P + 1, dtype=float)
    init[B + P] = 0.5  # a ~ 1.65
    res = optimize.minimize(nll, init, method="L-BFGS-B", options={"maxiter": 400})
    gamma_hat = res.x[:B]
    beta_hat = res.x[B : B + P]
    a_hat = float(np.exp(np.clip(res.x[B + P], -3.0, 5.0)))
    return gamma_hat, beta_hat, a_hat


def compute_strictly_past_frailty(
    df: pd.DataFrame,
    X_all: np.ndarray,
    gamma_hat: np.ndarray,
    beta_hat: np.ndarray,
    a_hat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each episode in df, compute strictly past-only (N_prior, Lam_prior) using
    ONLY prior >=6-min episodes in the same recording with offset_sec <= onset_sec.
    """
    delta_all, _ = compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
    eta = np.clip(X_all @ beta_hat, -15.0, 15.0) if X_all.shape[1] > 0 else np.zeros(len(df))
    exp_gamma = np.exp(np.clip(gamma_hat, -12.0, 8.0))
    Lam_all = np.exp(eta) * (delta_all @ exp_gamma)
    ev_all = df["terminated"].to_numpy(float)

    N_prior = np.zeros(len(df), dtype=float)
    Lam_prior = np.zeros(len(df), dtype=float)
    # Group by (cohort, record) and accumulate strictly causal prior exposure
    for (_, _), g in df.groupby(["cohort", "record"]):
        g_sorted = g.sort_values("onset_sec")
        idxs = g_sorted.index.to_numpy()
        onsets = g_sorted["onset_sec"].to_numpy(float)
        offsets = g_sorted["offset_sec"].to_numpy(float)
        for pos_j in range(len(idxs)):
            cur_on = onsets[pos_j]
            n_p = 0.0
            l_p = 0.0
            for pos_l in range(pos_j):
                if offsets[pos_l] <= cur_on + 1e-6:
                    n_p += ev_all[idxs[pos_l]]
                    l_p += Lam_all[idxs[pos_l]]
            N_prior[idxs[pos_j]] = n_p
            Lam_prior[idxs[pos_j]] = l_p

    z_post_mean = (a_hat + N_prior) / (a_hat + Lam_prior)
    return N_prior, Lam_prior, z_post_mean


def predict_pareto_survival(
    X: np.ndarray,
    gamma_hat: np.ndarray,
    beta_hat: np.ndarray,
    a_hat: float,
    N_prior: np.ndarray,
    Lam_prior: np.ndarray,
) -> np.ndarray:
    """Exact closed-form integral over Gamma(a + N_prior, a + Lam_prior) posterior."""
    eta = np.clip(X @ beta_hat, -15.0, 15.0) if X.shape[1] > 0 else np.zeros(len(X))
    exp_gamma = np.exp(np.clip(gamma_hat, -12.0, 8.0))
    S_out = np.zeros((len(X), len(HORIZONS_S)), dtype=float)
    for k, h_sec in enumerate(HORIZONS_S):
        h_h = h_sec / 3600.0
        # Exposure vector for fixed horizon h_h
        d_h = np.array([max(0.0, min(h_h, BIN_EDGES_H[b + 1]) - BIN_EDGES_H[b]) for b in range(len(BIN_EDGES_H) - 1)])
        Lam_new = np.exp(eta) * float(d_h @ exp_gamma)
        alpha_p = a_hat + N_prior
        beta_p = a_hat + Lam_prior
        S_out[:, k] = (beta_p / (beta_p + Lam_new)) ** alpha_p
    return S_out


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    # Prepare strictly past-only contextual features
    df["rel_density_raw"] = df["w6h_density_fill"] - df["hist_mean_density"].fillna(df["w6h_density_fill"])
    df["has_prior_def_dens"] = (df["n_prior_defined_dens"] >= 1).astype(float)

    arms_bayes = {
        "ArmD_ConvHistory_Pop": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
        ],
        "ArmF_ConvHistory_BayesFrailty": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af",
        ],
        "ArmG_BayesFrailty_AbsDensity": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill",
        ],
        "ArmH_BayesFrailty_RelDensity": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "rel_density_raw", "has_prior_def_dens",
        ],
        "ArmI_BayesFrailty_AbsAndRelDensity": [
            "w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency",
            "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill", "rel_density_raw", "has_prior_def_dens",
        ],
    }

    coh_levels = sorted(df["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "patient_5fold_cv": list(gkf.split(df, df["event_60m"], groups=df["patient"])),
        "leave_one_cohort_out": [(np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0]) for c in coh_levels],
    }

    pred_rows = []
    for split_type, splits in split_configs.items():
        for arm_name, cols in arms_bayes.items():
            use_frailty = ("Frailty" in arm_name)
            S_oof = np.zeros((len(df), 4), dtype=float)
            z_oof = np.ones(len(df), dtype=float)
            n_pr_oof = np.zeros(len(df), dtype=float)
            a_hats = []

            for tr_idx, te_idx in splits:
                imp = SimpleImputer(strategy="median")
                sc = StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
                X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
                X_all = np.zeros((len(df), len(cols)), dtype=float)
                X_all[tr_idx] = X_tr
                X_all[te_idx] = X_te

                tr_df = df.iloc[tr_idx]
                delta_tr, lbin_tr = compute_bin_exposure_matrix(tr_df["remaining_sec"].to_numpy(float), tr_df["terminated"].to_numpy(int))
                _, pt_codes = np.unique(tr_df["patient"].to_numpy(), return_inverse=True)
                n_pts_tr = int(pt_codes.max() + 1)

                gamma_h, beta_h, a_h = fit_gamma_frailty_pe(
                    delta_tr, lbin_tr, tr_df["terminated"].to_numpy(float), X_tr, pt_codes, n_pts_tr
                )
                a_hats.append(a_h)

                if use_frailty:
                    # Strictly past-only frailty updating on ALL episodes (only uses past offsets <= onset_sec in same record)
                    N_pr, Lam_pr, z_m = compute_strictly_past_frailty(df, X_all, gamma_h, beta_h, a_h)
                    S_oof[te_idx] = predict_pareto_survival(X_te, gamma_h, beta_h, a_h, N_pr[te_idx], Lam_pr[te_idx])
                    z_oof[te_idx] = z_m[te_idx]
                    n_pr_oof[te_idx] = N_pr[te_idx]
                else:
                    # Population-only (a -> large, N_prior=0, Lam_prior=0)
                    S_oof[te_idx] = predict_pareto_survival(X_te, gamma_h, beta_h, 1e6, np.zeros(len(te_idx)), np.zeros(len(te_idx)))

            print(f"[{split_type}] {arm_name}: mean Gamma shape a={np.mean(a_hats):.3f}, mean z_post={np.mean(z_oof):.3f}")
            for i in range(len(df)):
                pred_rows.append(
                    dict(
                        split_type=split_type, arm=arm_name, model="BayesianGammaFrailty", row_idx=i,
                        patient=df["patient"].iloc[i], cohort=df["cohort"].iloc[i],
                        z_post_mean=float(z_oof[i]), n_prior_ge6m_term=float(n_pr_oof[i]),
                        s_300=float(S_oof[i, 0]), s_900=float(S_oof[i, 1]),
                        s_1800=float(S_oof[i, 2]), s_3600=float(S_oof[i, 3]),
                        p_term_1h=float(1.0 - S_oof[i, 3]),
                    )
                )

    out_df = pd.DataFrame(pred_rows)
    out_df.to_parquet(OUT_DIR / "patient_adaptation_predictions.parquet", index=False)
    print(f"Saved patient_adaptation_predictions.parquet: {len(out_df)} rows")


if __name__ == "__main__":
    main()
