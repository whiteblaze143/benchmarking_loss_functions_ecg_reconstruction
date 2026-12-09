#!/home/mithunmanivannan/.venv/bin/python3
"""V2.1 Part B: Corrected Hawkes-R recording-level MLE (no penalty sentinel, strict convergence audit)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V2_1_DIR = Path(__file__).resolve().parent


def hawkes_alt_loglik(
    t1: np.ndarray,
    t2: np.ndarray,
    theta: np.ndarray,
    d1: float = 0.0,
    d2: float = 0.0,
) -> tuple[float, float, np.ndarray, np.ndarray, bool]:
    """Exact Henriksson Eq. 11-13 log-likelihood in minutes. Returns (ll1, ll2, lam1_int, lam2_int, valid)."""
    mu1, mu2, a11, a12, a21, a22, b1, b2 = [float(x) for x in theta]
    K = len(t1)
    if K < 2 or len(t2) != K:
        return np.nan, np.nan, np.array([]), np.array([]), False

    ll1 = 0.0
    lam1_int = np.zeros(K - 1, dtype=float)
    r11 = r12 = 0.0
    for k in range(K - 1):
        tau2 = float(t1[k + 1] - t2[k])
        if tau2 <= d2 + 1e-12:
            return np.nan, np.nan, np.array([]), np.array([]), False
        if k == 0:
            r11 = np.exp(-b1 * (t2[0] - t1[0]))
            r12 = 1.0
        else:
            decay = np.exp(-b1 * float(t2[k] - t2[k - 1]))
            r11 = r11 * decay + np.exp(-b1 * float(t2[k] - t1[k]))
            r12 = r12 * decay + 1.0
        c1_sum = a11 * r11 + a12 * r12
        integ = mu1 * (tau2 - d2) + (c1_sum / b1) * (np.exp(-b1 * d2) - np.exp(-b1 * tau2))
        intens = mu1 + c1_sum * np.exp(-b1 * tau2)
        if intens <= 1e-15 or not np.isfinite(integ):
            return np.nan, np.nan, np.array([]), np.array([]), False
        ll1 += -integ + np.log(intens)
        lam1_int[k] = integ

    ll2 = 0.0
    lam2_int = np.zeros(K, dtype=float)
    r21 = r22 = 0.0
    for k in range(K):
        tau1 = float(t2[k] - t1[k])
        if tau1 <= d1 + 1e-12:
            return np.nan, np.nan, np.array([]), np.array([]), False
        if k == 0:
            r21, r22 = 1.0, 0.0
        else:
            decay = np.exp(-b2 * float(t1[k] - t1[k - 1]))
            r21 = r21 * decay + 1.0
            r22 = r22 * decay + np.exp(-b2 * float(t1[k] - t2[k - 1]))
        c2_sum = a21 * r21 + a22 * r22
        integ = mu2 * (tau1 - d1) + (c2_sum / b2) * (np.exp(-b2 * d1) - np.exp(-b2 * tau1))
        intens = mu2 + c2_sum * np.exp(-b2 * tau1)
        if intens <= 1e-15 or not np.isfinite(integ):
            return np.nan, np.nan, np.array([]), np.array([]), False
        ll2 += -integ + np.log(intens)
        lam2_int[k] = integ

    return float(ll1), float(ll2), lam1_int, lam2_int, True


def fit_hawkes_clean(sequences: list[tuple[np.ndarray, np.ndarray]], d1: float = 0.0, d2: float = 0.0, beta1_max: float = 0.3) -> dict:
    """Fit reduced 8-param Henriksson MLE with strict validity checking (no penalty sentinel)."""
    def unpack_m1(u):
        mu1 = float(np.exp(np.clip(u[0], -12, 3)))
        a11 = float(np.exp(np.clip(u[1], -14, 3)))
        a12 = float(np.exp(np.clip(u[2], -14, 3)))
        b1 = float(1e-4 + (beta1_max - 1e-4) / (1.0 + np.exp(-np.clip(u[3], -10, 10))))
        return mu1, a11, a12, b1

    def unpack_m2(v):
        mu2 = float(np.exp(np.clip(v[0], -12, 3)))
        a21 = float(np.exp(np.clip(v[1], -14, 3)))
        a22 = float(np.exp(np.clip(v[2], -14, 3)))
        b2 = float(np.exp(np.clip(v[3], -9, 2)))
        return mu2, a21, a22, b2

    def nll_m1(u):
        mu1, a11, a12, b1 = unpack_m1(u)
        tot = 0.0
        for t1, t2 in sequences:
            ll1, _, _, _, ok = hawkes_alt_loglik(t1, t2, [mu1, 0.01, a11, a12, 0.01, 0.01, b1, 0.1], d1, d2)
            if not ok:
                return 1e12
            tot += ll1
        return -tot + 1e-5 * float(np.sum(u ** 2))

    def nll_m2(v):
        mu2, a21, a22, b2 = unpack_m2(v)
        tot = 0.0
        for t1, t2 in sequences:
            _, ll2, _, _, ok = hawkes_alt_loglik(t1, t2, [0.01, mu2, 0.01, 0.01, a21, a22, 0.1, b2], d1, d2)
            if not ok:
                return 1e12
            tot += ll2
        return -tot + 1e-5 * float(np.sum(v ** 2))

    # Verify initial support is valid before optimizing
    if nll_m1(np.array([-4.0, -4.0, -3.0, 0.0])) >= 1e11 or nll_m2(np.array([-4.0, -3.0, -4.0, -1.5])) >= 1e11:
        return dict(optimizer_success=False, valid_convergence=False, fail_reason="min_duration_violation")

    best1, best_f1 = None, np.inf
    for b1_init in [-2.0, 0.0, 2.0]:
        r1 = optimize.minimize(nll_m1, np.array([-4.0, -4.0, -3.0, b1_init]), method="L-BFGS-B", bounds=[(-11, 2), (-13, 2), (-13, 2), (-9, 9)])
        if r1.fun < best_f1:
            best_f1, best1 = r1.fun, r1

    best2, best_f2 = None, np.inf
    for b2_init in [-3.0, -1.5, 0.0]:
        r2 = optimize.minimize(nll_m2, np.array([-4.0, -3.0, -4.0, b2_init]), method="L-BFGS-B", bounds=[(-11, 2), (-13, 2), (-13, 2), (-8, 1.8)])
        if r2.fun < best_f2:
            best_f2, best2 = r2.fun, r2

    mu1, a11, a12, b1 = unpack_m1(best1.x)
    mu2, a21, a22, b2 = unpack_m2(best2.x)
    theta = np.array([mu1, mu2, a11, a12, a21, a22, b1, b2], dtype=float)
    opt_ok = bool(best1.success and best2.success)
    grad_ok = bool(np.max(np.abs(best1.jac)) < 1e-2 and np.max(np.abs(best2.jac)) < 1e-2)
    valid_conv = bool(opt_ok and best_f1 < 1e9 and best_f2 < 1e9 and np.all(np.isfinite(theta)))
    boundary_b1 = bool(b1 < 1.5e-4 or b1 > beta1_max - 1e-4)

    return dict(
        theta=theta,
        optimizer_success=opt_ok,
        grad_ok=grad_ok,
        valid_convergence=valid_conv,
        boundary_b1=boundary_b1,
        loglik=float(-(best_f1 + best_f2)),
        mu1=mu1, mu2=mu2, a11=a11, a12=a12, a21=a21, a22=a22, beta1=b1, beta2=b2,
        log_mu=float(np.log(mu1 / mu2)),
        fail_reason="none" if valid_conv else "optimizer_non_convergent",
    )


def main() -> None:
    recordings = pd.read_parquet(FROZEN / "stage1" / "beat_summary.parquet")
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    episodes = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")

    # Reconcile 327 vs 349 recordings
    recs_with_ep = episodes.groupby(["cohort", "record"]).ngroups
    print(f"Canonical recordings: {len(recordings)}, Recordings with >=1 AF run in runs_g0: {recs_with_ep}, Zero-AF recordings: {len(recordings) - recs_with_ep}")

    unk_by_rec = {
        k: list(g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None))
        for k, g in rhythms.groupby(["cohort", "record"])
    }

    rows = []
    for (coh, rec), g in episodes.groupby(["cohort", "record"]):
        g = g.sort_values("onset_sec")
        comp = g[(~g["boundary_censored_start"]) & (~g["boundary_censored_end"])]
        n_comp = len(comp)
        if n_comp < 10:
            rows.append(dict(cohort=coh, record=rec, patient=f"{coh}:{g['patient'].iloc[0]}", n_complete_episodes=n_comp, eligible=False, reason="lt_10_complete_episodes"))
            continue
        t1 = comp["onset_sec"].to_numpy(float) / 60.0
        t2 = comp["offset_sec"].to_numpy(float) / 60.0
        unk = unk_by_rec.get((coh, rec), [])
        miss = sum(max(0.0, min(t2[-1] * 60.0, b) - max(t1[0] * 60.0, a)) for a, b in unk)
        if miss > 1e-6:
            rows.append(dict(cohort=coh, record=rec, patient=f"{coh}:{g['patient'].iloc[0]}", n_complete_episodes=n_comp, eligible=False, reason="unknown_gap_inside_span"))
            continue

        min_af_s = float(np.min(t2 - t1) * 60.0)
        min_sr_s = float(np.min(t1[1:] - t2[:-1]) * 60.0)
        # Fit with d1=d2=0.0 (exact continuous-time g=0 resolution, no artificial 3s exclusion)
        fit = fit_hawkes_clean([(t1, t2)], d1=0.0, d2=0.0)
        if fit["valid_convergence"]:
            _, _, li1, li2, _ = hawkes_alt_loglik(t1, t2, fit["theta"], 0.0, 0.0)
            ks1 = float(stats.kstest(1.0 - np.exp(-li1), "uniform").pvalue)
            ks2 = float(stats.kstest(1.0 - np.exp(-li2), "uniform").pvalue)
        else:
            ks1 = ks2 = np.nan

        rows.append(
            dict(
                cohort=coh, record=rec, patient=f"{coh}:{g['patient'].iloc[0]}",
                n_complete_episodes=n_comp, eligible=True, reason="eligible",
                min_af_sec=min_af_s, min_sr_sec=min_sr_s,
                violates_3s_min=(min_af_s <= 3.0 or min_sr_s <= 3.0),
                optimizer_success=fit["optimizer_success"],
                valid_convergence=fit["valid_convergence"],
                grad_ok=fit["grad_ok"],
                boundary_b1=fit["boundary_b1"],
                loglik=fit.get("loglik", np.nan),
                log_mu=fit.get("log_mu", np.nan),
                mu1=fit.get("mu1", np.nan), mu2=fit.get("mu2", np.nan),
                a11=fit.get("a11", np.nan), a12=fit.get("a12", np.nan),
                a21=fit.get("a21", np.nan), a22=fit.get("a22", np.nan),
                beta1=fit.get("beta1", np.nan), beta2=fit.get("beta2", np.nan),
                ks_p_m1=ks1, ks_p_m2=ks2,
                ks_pass_both=bool(pd.notna(ks1) and pd.notna(ks2) and ks1 > 0.05 and ks2 > 0.05),
            )
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(V2_1_DIR / "hawkes_r_corrected.csv", index=False)

    el = out_df[out_df["eligible"]]
    print("=== V2.1 Part B: Corrected Hawkes-R Audit ===")
    print(f"Eligible: {len(el)} | Violated old 3s min: {int(el['violates_3s_min'].sum())} | "
          f"Valid convergence (d=0): {int(el['valid_convergence'].sum())}/{len(el)} | "
          f"Boundary beta1: {int(el['boundary_b1'].sum())} | KS pass both: {int(el['ks_pass_both'].sum())}/{len(el)}")
    print(el.groupby("cohort")[["eligible", "violates_3s_min", "valid_convergence", "boundary_b1", "ks_pass_both"]].sum().to_string())


if __name__ == "__main__":
    main()
