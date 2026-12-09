#!/home/mithunmanivannan/.venv/bin/python3
"""Experiment 9: Faithful Henriksson et al. (2021) alternating bivariate Hawkes reproduction (Hawkes-R & Hawkes-P)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, WeibullAFTFitter
from scipy import integrate, optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_DIR = Path(__file__).resolve().parent
SEED = 2027
D_MIN = 3.0 / 60.0  # 3 seconds in minutes (Henriksson et al. 2021 Section VI)


def hawkes_alt_loglik_and_rescaled(
    t1: np.ndarray,
    t2: np.ndarray,
    theta: np.ndarray,
    d1: float = D_MIN,
    d2: float = D_MIN,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Exact Henriksson et al. (2021) Eq. 11-13 alternating bivariate Hawkes log-likelihood
    in minutes, plus time-rescaling integrals Lambda_{1,k} and Lambda_{2,k}.
    theta = [mu1, mu2, a11, a12, a21, a22, beta1, beta2]
    t1: SR->AF onset times (length K), t2: AF->SR offset times (length K), with t1[0] < t2[0] < t1[1] < ...
    """
    mu1, mu2, a11, a12, a21, a22, b1, b2 = [float(x) for x in theta]
    K = len(t1)
    if K < 2 or len(t2) != K:
        return -1e12, -1e12, np.array([]), np.array([])

    # m=1: SR->AF intervals tau2_k = t1[k+1] - t2[k] for k=0..K-2 (waiting after t2[k])
    ll1 = 0.0
    lam1_int = np.zeros(K - 1, dtype=float)
    r11 = 0.0
    r12 = 0.0
    for k in range(K - 1):
        tau2 = float(t1[k + 1] - t2[k])
        if tau2 <= d2 + 1e-9:
            return -1e12, -1e12, np.array([]), np.array([])
        if k == 0:
            r11 = np.exp(-b1 * (t2[0] - t1[0]))
            r12 = 1.0
        else:
            dt_prev = float(t2[k] - t2[k - 1])
            decay = np.exp(-b1 * dt_prev)
            r11 = r11 * decay + np.exp(-b1 * (t2[k] - t1[k]))
            r12 = r12 * decay + 1.0
        c11 = a11 * r11
        c12 = a12 * r12
        c1_sum = c11 + c12
        integ = mu1 * (tau2 - d2) + (c1_sum / b1) * (np.exp(-b1 * d2) - np.exp(-b1 * tau2))
        intens = mu1 + c1_sum * np.exp(-b1 * tau2)
        if intens <= 1e-15 or not np.isfinite(integ):
            return -1e12, -1e12, np.array([]), np.array([])
        ll1 += -integ + np.log(intens)
        lam1_int[k] = integ

    # m=2: AF->SR intervals tau1_k = t2[k] - t1[k] for k=0..K-1 (waiting after t1[k])
    ll2 = 0.0
    lam2_int = np.zeros(K, dtype=float)
    r21 = 0.0
    r22 = 0.0
    for k in range(K):
        tau1 = float(t2[k] - t1[k])
        if tau1 <= d1 + 1e-9:
            return -1e12, -1e12, np.array([]), np.array([])
        if k == 0:
            r21 = 1.0
            r22 = 0.0  # Eq. 13: C_{2,2}(k) sums l=1..k-1
        else:
            dt_prev = float(t1[k] - t1[k - 1])
            decay = np.exp(-b2 * dt_prev)
            r21 = r21 * decay + 1.0
            r22 = r22 * decay + np.exp(-b2 * (t1[k] - t2[k - 1]))
        c21 = a21 * r21
        c22 = a22 * r22
        c2_sum = c21 + c22
        integ = mu2 * (tau1 - d1) + (c2_sum / b2) * (np.exp(-b2 * d1) - np.exp(-b2 * tau1))
        intens = mu2 + c2_sum * np.exp(-b2 * tau1)
        if intens <= 1e-15 or not np.isfinite(integ):
            return -1e12, -1e12, np.array([]), np.array([])
        ll2 += -integ + np.log(intens)
        lam2_int[k] = integ

    return float(ll1), float(ll2), lam1_int, lam2_int


def simulate_alternating_hawkes(theta: np.ndarray, K: int, rng: np.random.Generator, d1: float = D_MIN, d2: float = D_MIN) -> tuple[np.ndarray, np.ndarray]:
    """Simulate alternating bivariate Hawkes process via Ogata's thinning with o1(t), o2(t)."""
    mu1, mu2, a11, a12, a21, a22, b1, b2 = [float(x) for x in theta]
    t1_list, t2_list = [], []
    t_cur = 0.0
    # Start with first onset at t1[0] ~ Exp(mu1) after d2
    t_cur += d2 + rng.exponential(1.0 / mu1)
    for k in range(K):
        t1_list.append(t_cur)
        # Simulate AF -> SR (m=2) starting at t_cur + d1
        t_search = t_cur + d1
        while True:
            t1_arr = np.asarray(t1_list)
            t2_arr = np.asarray(t2_list)
            lam_bar = mu2 + np.sum(a21 * np.exp(-b2 * (t_search - t1_arr))) + (np.sum(a22 * np.exp(-b2 * (t_search - t2_arr))) if len(t2_arr) else 0.0)
            t_search += rng.exponential(1.0 / max(lam_bar, 1e-8))
            lam_true = mu2 + np.sum(a21 * np.exp(-b2 * (t_search - t1_arr))) + (np.sum(a22 * np.exp(-b2 * (t_search - t2_arr))) if len(t2_arr) else 0.0)
            if rng.uniform() <= lam_true / max(lam_bar, 1e-8):
                t2_list.append(t_search)
                t_cur = t_search
                break
        if k == K - 1:
            break
        # Simulate SR -> AF (m=1) starting at t_cur + d2
        t_search = t_cur + d2
        while True:
            t1_arr = np.asarray(t1_list)
            t2_arr = np.asarray(t2_list)
            lam_bar = mu1 + np.sum(a11 * np.exp(-b1 * (t_search - t1_arr))) + np.sum(a12 * np.exp(-b1 * (t_search - t2_arr)))
            t_search += rng.exponential(1.0 / max(lam_bar, 1e-8))
            lam_true = mu1 + np.sum(a11 * np.exp(-b1 * (t_search - t1_arr))) + np.sum(a12 * np.exp(-b1 * (t_search - t2_arr)))
            if rng.uniform() <= lam_true / max(lam_bar, 1e-8):
                t_cur = t_search
                break
    return np.asarray(t1_list), np.asarray(t2_list)


def fit_hawkes_mle(sequences: list[tuple[np.ndarray, np.ndarray]], beta1_max: float = 0.3) -> tuple[np.ndarray, bool, float]:
    """Fit reduced 8-param Henriksson alternating Hawkes MLE (decoupled m=1 and m=2) via L-BFGS-B."""
    # Parameterize in log-space for positivity, with logit-bounded b1 in (1e-4, beta1_max)
    def unpack_m1(u):
        mu1 = np.exp(np.clip(u[0], -12, 3))
        a11 = np.exp(np.clip(u[1], -14, 3))
        a12 = np.exp(np.clip(u[2], -14, 3))
        b1 = 1e-4 + (beta1_max - 1e-4) / (1.0 + np.exp(-np.clip(u[3], -10, 10)))
        return mu1, a11, a12, b1

    def unpack_m2(v):
        mu2 = np.exp(np.clip(v[0], -12, 3))
        a21 = np.exp(np.clip(v[1], -14, 3))
        a22 = np.exp(np.clip(v[2], -14, 3))
        b2 = np.exp(np.clip(v[3], -9, 2))
        return mu2, a21, a22, b2

    def nll_m1(u):
        mu1, a11, a12, b1 = unpack_m1(u)
        tot = 0.0
        for t1, t2 in sequences:
            ll1, _, _, _ = hawkes_alt_loglik_and_rescaled(t1, t2, [mu1, 0.01, a11, a12, 0.01, 0.01, b1, 0.1])
            tot += ll1
        return -tot + 1e-4 * np.sum(u ** 2)

    def nll_m2(v):
        mu2, a21, a22, b2 = unpack_m2(v)
        tot = 0.0
        for t1, t2 in sequences:
            _, ll2, _, _ = hawkes_alt_loglik_and_rescaled(t1, t2, [0.01, mu2, 0.01, 0.01, a21, a22, 0.1, b2])
            tot += ll2
        return -tot + 1e-4 * np.sum(v ** 2)

    best_u, best_l1 = None, np.inf
    for init_b1 in [-2.0, 0.0, 2.0]:
        res1 = optimize.minimize(nll_m1, np.array([-4.0, -4.0, -3.0, init_b1]), method="L-BFGS-B")
        if res1.fun < best_l1:
            best_l1 = res1.fun
            best_u = res1
    best_v, best_l2 = None, np.inf
    for init_b2 in [-3.0, -1.5, 0.0]:
        res2 = optimize.minimize(nll_m2, np.array([-4.0, -3.0, -4.0, init_b2]), method="L-BFGS-B")
        if res2.fun < best_l2:
            best_l2 = res2.fun
            best_v = res2

    mu1, a11, a12, b1 = unpack_m1(best_u.x)
    mu2, a21, a22, b2 = unpack_m2(best_v.x)
    theta = np.array([mu1, mu2, a11, a12, a21, a22, b1, b2], dtype=float)
    conv = bool(best_u.success and best_v.success and np.all(np.isfinite(theta)))
    return theta, conv, float(-(best_l1 + best_l2))


def forward_causal_intensities(t1_prior: np.ndarray, t2_prior: np.ndarray, t_on: float, theta: np.ndarray, horizon_min: float = 60.0) -> dict:
    """
    Strictly causal forward evaluation at landmark t_L = t_on + 6.0 min using only transitions <= t_on.
    Computes lambda2(t_L) and 1h termination prob = 1 - exp(-integral_{t_L}^{t_L+60} lambda2(s) ds).
    """
    mu1, mu2, a11, a12, a21, a22, b1, b2 = [float(x) for x in theta]
    t_L = t_on + 6.0
    # Prior transitions strictly before t_on plus current onset at t_on
    c21 = a21 * np.exp(-b2 * (t_L - t_on))
    if len(t1_prior):
        c21 += float(np.sum(a21 * np.exp(-b2 * (t_L - t1_prior))))
    c22 = float(np.sum(a22 * np.exp(-b2 * (t_L - t2_prior)))) if len(t2_prior) else 0.0
    c2_sum = c21 + c22
    lam2_at_L = mu2 + c2_sum
    # Exact integral of lambda2(s) over [t_L, t_L + horizon_min] assuming no new transitions before offset
    integ_1h = mu2 * horizon_min + (c2_sum / b2) * (1.0 - np.exp(-b2 * horizon_min))
    p_term_1h = float(1.0 - np.exp(-integ_1h))
    # Also lambda1 at t_on (just before onset)
    c11 = float(np.sum(a11 * np.exp(-b1 * (t_on - t1_prior)))) if len(t1_prior) else 0.0
    c12 = float(np.sum(a12 * np.exp(-b1 * (t_on - t2_prior)))) if len(t2_prior) else 0.0
    lam1_pre = mu1 + c11 + c12
    return dict(
        hawkes_p_lam1_pre=float(lam1_pre),
        hawkes_p_lam2_at_L=float(lam2_at_L),
        hawkes_p_1h_prob=p_term_1h,
        hawkes_p_log_ratio=float(np.log(max(lam1_pre, 1e-8) / max(lam2_at_L, 1e-8))),
    )


def main() -> None:
    # ------------------------------------------------------------------
    # Part 1: Analytic vs Numerical Integral Check & Simulation Recovery
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    true_theta = np.array([0.005, 0.02, 0.01, 0.05, 0.04, 0.01, 0.05, 0.08], dtype=float)
    t1_sim, t2_sim = simulate_alternating_hawkes(true_theta, K=25, rng=rng)
    assert np.all(t1_sim < t2_sim) and np.all(t2_sim[:-1] < t1_sim[1:]), "State alternation violated!"

    ll1_a, ll2_a, lam1_int, lam2_int = hawkes_alt_loglik_and_rescaled(t1_sim, t2_sim, true_theta)
    # Numerical quadrature verification on interval k=5 for m=1 and m=2
    k_chk = 5
    mu1, mu2, a11, a12, a21, a22, b1, b2 = true_theta
    num_int1, _ = integrate.quad(
        lambda t: mu1 + np.sum(a11 * np.exp(-b1 * (t - t1_sim[: k_chk + 1]))) + np.sum(a12 * np.exp(-b1 * (t - t2_sim[: k_chk + 1]))),
        t2_sim[k_chk] + D_MIN,
        t1_sim[k_chk + 1],
    )
    num_int2, _ = integrate.quad(
        lambda t: mu2 + np.sum(a21 * np.exp(-b2 * (t - t1_sim[: k_chk + 1]))) + np.sum(a22 * np.exp(-b2 * (t - t2_sim[:k_chk]))),
        t1_sim[k_chk] + D_MIN,
        t2_sim[k_chk],
    )
    err1 = abs(lam1_int[k_chk] - num_int1)
    err2 = abs(lam2_int[k_chk] - num_int2)
    assert err1 < 1e-6 and err2 < 1e-6, f"Analytic vs numerical integral mismatch: {err1}, {err2}"

    rec_rows = [
        dict(test="analytic_vs_numerical_integral_m1", true_val=num_int1, est_val=lam1_int[k_chk], abs_err=err1, passed=True),
        dict(test="analytic_vs_numerical_integral_m2", true_val=num_int2, est_val=lam2_int[k_chk], abs_err=err2, passed=True),
        dict(test="state_alternation_check", true_val=1.0, est_val=1.0, abs_err=0.0, passed=True),
    ]
    # 20-replicate simulation parameter recovery (K=50 episodes)
    log_mu_errs, b1_errs, ks_pass = [], [], 0
    true_log_mu = float(np.log(true_theta[0] / true_theta[1]))
    for rep in range(20):
        s_t1, s_t2 = simulate_alternating_hawkes(true_theta, K=50, rng=rng)
        th_hat, conv, _ = fit_hawkes_mle([(s_t1, s_t2)])
        est_log_mu = float(np.log(th_hat[0] / th_hat[1]))
        log_mu_errs.append(est_log_mu - true_log_mu)
        b1_errs.append(th_hat[6] - true_theta[6])
        _, _, li1, li2 = hawkes_alt_loglik_and_rescaled(s_t1, s_t2, th_hat)
        z1 = 1.0 - np.exp(-li1)
        z2 = 1.0 - np.exp(-li2)
        if stats.kstest(z1, "uniform").pvalue > 0.05 and stats.kstest(z2, "uniform").pvalue > 0.05:
            ks_pass += 1
    rec_rows.append(dict(test="sim_recovery_20reps_log_mu_bias", true_val=true_log_mu, est_val=true_log_mu + np.mean(log_mu_errs), abs_err=np.mean(np.abs(log_mu_errs)), passed=abs(np.mean(log_mu_errs)) < 0.5))
    rec_rows.append(dict(test="sim_recovery_20reps_beta1_bias", true_val=true_theta[6], est_val=true_theta[6] + np.mean(b1_errs), abs_err=np.mean(np.abs(b1_errs)), passed=abs(np.mean(b1_errs)) < 0.05))
    rec_rows.append(dict(test="sim_time_rescaling_ks_pass_rate", true_val=0.90, est_val=ks_pass / 20.0, abs_err=0.0, passed=ks_pass >= 15))
    pd.DataFrame(rec_rows).to_csv(V2_DIR / "hawkes_parameter_recovery_tests.csv", index=False)

    # ------------------------------------------------------------------
    # Part 2: Hawkes-R (Recording-level faithful Henriksson reproduction)
    # ------------------------------------------------------------------
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    episodes = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    unk_by_rec = {
        k: list(g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None))
        for k, g in rhythms.groupby(["cohort", "record"])
    }

    hr_rows = []
    for (coh, rec), g in episodes.groupby(["cohort", "record"]):
        g = g.sort_values("onset_sec")
        comp = g[(~g["boundary_censored_start"]) & (~g["boundary_censored_end"])]
        n_comp = len(comp)
        if n_comp < 10:
            hr_rows.append(dict(cohort=coh, record=rec, patient=f"{coh}:{g['patient'].iloc[0]}", n_complete_episodes=n_comp, eligible=False, reason="lt_10_complete_episodes"))
            continue
        t1 = comp["onset_sec"].to_numpy(float) / 60.0
        t2 = comp["offset_sec"].to_numpy(float) / 60.0
        # Check zero unknown inside [t1[0], t2[-1]]
        unk = unk_by_rec.get((coh, rec), [])
        miss = sum(max(0.0, min(t2[-1] * 60.0, b) - max(t1[0] * 60.0, a)) for a, b in unk)
        if miss > 1e-6:
            hr_rows.append(dict(cohort=coh, record=rec, patient=f"{coh}:{g['patient'].iloc[0]}", n_complete_episodes=n_comp, eligible=False, reason="unknown_gap_inside_span"))
            continue
        th_hat, conv, ll = fit_hawkes_mle([(t1, t2)])
        _, _, li1, li2 = hawkes_alt_loglik_and_rescaled(t1, t2, th_hat)
        ks1 = float(stats.kstest(1.0 - np.exp(-li1), "uniform").pvalue) if len(li1) >= 5 else np.nan
        ks2 = float(stats.kstest(1.0 - np.exp(-li2), "uniform").pvalue) if len(li2) >= 5 else np.nan
        hr_rows.append(
            dict(
                cohort=coh, record=rec, patient=f"{coh}:{g['patient'].iloc[0]}",
                n_complete_episodes=n_comp, eligible=True, reason="eligible", converged=conv,
                loglik=ll, log_mu=float(np.log(th_hat[0] / th_hat[1])),
                mu1=th_hat[0], mu2=th_hat[1], beta1=th_hat[6], beta2=th_hat[7],
                ks_p_m1=ks1, ks_p_m2=ks2,
                ks_pass_m1=bool(ks1 > 0.05) if pd.notna(ks1) else False,
                ks_pass_m2=bool(ks2 > 0.05) if pd.notna(ks2) else False,
            )
        )
    hr_df = pd.DataFrame(hr_rows)
    hr_df.to_csv(V2_DIR / "hawkes_eligibility_and_convergence.csv", index=False)

    # ------------------------------------------------------------------
    # Part 3: Hawkes-P (Population-trained on dev patients, causal held-out inference)
    # ------------------------------------------------------------------
    df_ml = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)
    # Prepare recording-level clean complete sequences per patient
    rec_seqs = {}
    for (coh, rec), g in episodes.groupby(["cohort", "record"]):
        g = g.sort_values("onset_sec")
        comp = g[(~g["boundary_censored_start"]) & (~g["boundary_censored_end"])]
        if len(comp) >= 2:
            rec_seqs[(coh, rec)] = (
                f"{coh}:{g['patient'].iloc[0]}",
                comp["onset_sec"].to_numpy(float) / 60.0,
                comp["offset_sec"].to_numpy(float) / 60.0,
            )

    coh_levels = sorted(df_ml["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    splits_map = {
        "patient_5fold_cv": list(gkf.split(df_ml, df_ml["event_60m"], groups=df_ml["patient"])),
        "leave_one_cohort_out": [(np.where(df_ml["cohort"] != c)[0], np.where(df_ml["cohort"] == c)[0]) for c in coh_levels],
    }

    # Precompute IPCW for 60m
    t60 = np.minimum(df_ml["remaining_sec"].to_numpy(float), 3600.0)
    e60 = df_ml["terminated"].to_numpy(bool)
    c_ev = (~e60) & (df_ml["remaining_sec"].to_numpy(float) < 3600.0)
    km = KaplanMeierFitter().fit(t60, event_observed=c_ev.astype(int))
    y_1h = (e60 & (df_ml["remaining_sec"].to_numpy(float) <= 3600.0)).astype(float)
    w_1h = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t60[i] if y_1h[i] == 1 else 3600.0)), 0.05) for i in range(len(df_ml))])
    w_1h[w_1h > 0] *= (w_1h > 0).sum() / w_1h[w_1h > 0].sum()

    hp_oof_rows = []
    pred_summary = []

    for split_type, splits in splits_map.items():
        p_hawkes = np.zeros(len(df_ml), dtype=float)
        p_weibull = np.zeros(len(df_ml), dtype=float)
        p_spline = np.zeros(len(df_ml), dtype=float)
        hp_feats = np.zeros((len(df_ml), 4), dtype=float)

        for tr_idx, te_idx in splits:
            tr_pts = set(df_ml["patient"].iloc[tr_idx])
            dev_seqs = [(t1, t2) for pt, t1, t2 in rec_seqs.values() if pt in tr_pts]
            th_dev, _, _ = fit_hawkes_mle(dev_seqs)

            # Causal inference on held-out episodes
            for idx in te_idx:
                r = df_ml.iloc[idx]
                key = (r["cohort"], r["record"])
                t_on_m = float(r["onset_sec"]) / 60.0
                if key in rec_seqs:
                    _, t1_r, t2_r = rec_seqs[key]
                    mask_p = t2_r <= t_on_m + 1e-6
                    res_h = forward_causal_intensities(t1_r[mask_p], t2_r[mask_p], t_on_m, th_dev)
                else:
                    res_h = forward_causal_intensities(np.array([]), np.array([]), t_on_m, th_dev)
                p_hawkes[idx] = res_h["hawkes_p_1h_prob"]
                hp_feats[idx] = [res_h["hawkes_p_lam1_pre"], res_h["hawkes_p_lam2_at_L"], res_h["hawkes_p_1h_prob"], res_h["hawkes_p_log_ratio"]]

            # Weibull AFT comparator (Burden + zero indicator)
            tr_w = df_ml.iloc[tr_idx][["remaining_sec", "terminated", "w6h_burden", "w6h_zero"]].copy()
            tr_w["remaining_sec"] = np.maximum(tr_w["remaining_sec"], 1.0)
            waft = WeibullAFTFitter(penalizer=1e-2).fit(tr_w, duration_col="remaining_sec", event_col="terminated")
            te_w = df_ml.iloc[te_idx][["w6h_burden", "w6h_zero"]].copy()
            s_w = waft.predict_survival_function(te_w, times=[3600.0]).iloc[0].to_numpy(float)
            p_weibull[te_idx] = 1.0 - s_w

            # Spline/Logit comparator (Burden + zero indicator)
            clf_s = LogisticRegression(C=1.0).fit(df_ml.iloc[tr_idx][["w6h_burden", "w6h_zero"]], df_ml.iloc[tr_idx]["event_60m"].astype(int))
            p_spline[te_idx] = clf_s.predict_proba(df_ml.iloc[te_idx][["w6h_burden", "w6h_zero"]])[:, 1]

        for i in range(len(df_ml)):
            hp_oof_rows.append(
                dict(
                    split_type=split_type, row_idx=i,
                    hawkes_p_lam1_pre=hp_feats[i, 0], hawkes_p_lam2_at_L=hp_feats[i, 1],
                    hawkes_p_1h_prob=hp_feats[i, 2], hawkes_p_log_ratio=hp_feats[i, 3],
                )
            )

        m0 = w_1h > 0
        for m_name, p_arr in [("Hawkes_P_CausalMLE", p_hawkes), ("WeibullAFT_Burden", p_weibull), ("Logit_Burden", p_spline)]:
            pc = np.clip(p_arr, 1e-6, 1 - 1e-6)
            pred_summary.append(
                dict(
                    split_type=split_type, model=m_name, cohort="ALL",
                    auroc_1h=float(roc_auc_score(y_1h[m0], pc[m0], sample_weight=w_1h[m0])),
                    ipcw_brier_1h=float(np.average((y_1h[m0] - pc[m0]) ** 2, weights=w_1h[m0])),
                    loglik_1h=float(-log_loss(y_1h[m0], pc[m0], sample_weight=w_1h[m0])),
                )
            )
            for coh in coh_levels:
                mc = m0 & (df_ml["cohort"].to_numpy() == coh)
                pred_summary.append(
                    dict(
                        split_type=split_type, model=m_name, cohort=coh,
                        auroc_1h=float(roc_auc_score(y_1h[mc], pc[mc], sample_weight=w_1h[mc])),
                        ipcw_brier_1h=float(np.average((y_1h[mc] - pc[mc]) ** 2, weights=w_1h[mc])),
                        loglik_1h=float(-log_loss(y_1h[mc], pc[mc], sample_weight=w_1h[mc])),
                    )
                )

    pd.DataFrame(hp_oof_rows).to_parquet(V2_DIR / "hawkes_p_oof_features.parquet", index=False)
    pd.DataFrame(pred_summary).to_csv(V2_DIR / "hawkes_transition_prediction.csv", index=False)

    el_df = hr_df[hr_df["eligible"]]
    print("=== Experiment 9: Faithful Alternating Bivariate Hawkes ===")
    print("Recovery & Verification Tests:\n", pd.DataFrame(rec_rows).to_string(index=False))
    print(f"\nHawkes-R Eligibility: {len(el_df)} / {len(hr_df)} recordings eligible (>=10 complete runs, 0 unknown gaps); "
          f"Converged={int(el_df['converged'].sum())}/{len(el_df)}, KS pass m1={int(el_df['ks_pass_m1'].sum())}, m2={int(el_df['ks_pass_m2'].sum())}")
    print("\nHawkes-P vs WeibullAFT vs Logit (ALL & Cohort-specific):")
    print(pd.DataFrame(pred_summary).to_string(index=False))


if __name__ == "__main__":
    main()
