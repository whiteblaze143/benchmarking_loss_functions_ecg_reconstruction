#!/home/mithunmanivannan/.venv/bin/python3
"""
Spitaler-Aligned Extension — Step 2:
Direct duration-dependence replication (Exponential, Weibull, Weibull Shared-Patient Frailty,
3-df Flexible Parametric Poisson-Spline, and Log-Normal) with left truncation at 6-min entry (360s)
and sensitivity on all known-onset episodes (entry = 0s), plus conditional termination curves
across supported landmarks (and unsupported >=24h flag) for 4-Cohort and 3-Cohort (no Zenodo).
Endpoint: annotated AF-to-non-AF transition (not assumed confirmed sinus conversion).
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, stats
from lifelines import KaplanMeierFitter
import statsmodels.api as sm
from patsy import dmatrix

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
RES = SPIT / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
SPIT_LOCAL = ZDIR / "spitaler_aligned_local"

sys.path.insert(0, str(SPIT / "scripts"))
_m01 = __import__("01_covariate_and_boundary_audit")
collapse_adjacent_intervals = _m01.collapse_adjacent_intervals
extract_full_af_runs = _m01.extract_full_af_runs
build_holter_harmonized_intervals = _m01.build_holter_harmonized_intervals


def fit_exponential_lt(t_hr: np.ndarray, e: np.ndarray, L_hr: np.ndarray):
    exp_time = float(np.sum(np.maximum(t_hr - L_hr, 1e-6)))
    nev = float(np.sum(e))
    lam = max(nev / exp_time, 1e-8)
    ll = nev * np.log(lam) - lam * exp_time
    return {"shape_k": 1.0, "scale_hr": 1.0 / lam, "theta_frailty": 0.0, "ll": float(ll), "aic": float(2.0 - 2.0 * ll), "converged": True}


def fit_weibull_lt(t_hr: np.ndarray, e: np.ndarray, L_hr: np.ndarray):
    L_pos = np.maximum(L_hr, 0.0)
    has_L = L_hr > 0.0
    log_t = np.log(np.maximum(t_hr, 1e-6))

    def nll(params):
        k = np.exp(np.clip(params[0], -3.0, 3.0))
        lam = np.exp(np.clip(params[1], -8.0, 8.0))
        dH = (t_hr / lam) ** k - np.where(has_L, (L_pos / lam) ** k, 0.0)
        ll_ev = np.sum(e * (np.log(k) - k * np.log(lam) + (k - 1.0) * log_t))
        return -(ll_ev - np.sum(dH))

    best = None
    for x0 in ([0.0, 0.0], [-0.25, -0.5], [0.2, 0.5]):
        res = optimize.minimize(nll, x0, method="BFGS")
        if best is None or res.fun < best.fun:
            best = res
    k = float(np.exp(np.clip(best.x[0], -3.0, 3.0)))
    lam = float(np.exp(np.clip(best.x[1], -8.0, 8.0)))
    ll = float(-best.fun)
    return {"shape_k": k, "scale_hr": lam, "theta_frailty": 0.0, "ll": ll, "aic": float(4.0 - 2.0 * ll), "converged": bool(best.success or np.isfinite(ll))}


def fit_weibull_frailty_lt(t_hr: np.ndarray, e: np.ndarray, L_hr: np.ndarray, pt_codes: np.ndarray):
    """Exact closed-form left-truncated shared-Gamma-frailty Weibull survival likelihood."""
    L_pos = np.maximum(L_hr, 0.0)
    has_L = L_hr > 0.0
    log_t = np.log(np.maximum(t_hr, 1e-6))
    n_pts = int(pt_codes.max()) + 1
    d_p = np.bincount(pt_codes, weights=e, minlength=n_pts).astype(int)
    max_d = int(d_p.max())

    def nll(params):
        k = np.exp(np.clip(params[0], -3.0, 3.0))
        lam = np.exp(np.clip(params[1], -8.0, 8.0))
        theta = np.exp(np.clip(params[2], -8.0, 4.0))
        dH = (t_hr / lam) ** k - np.where(has_L, (L_pos / lam) ** k, 0.0)
        dH_p = np.bincount(pt_codes, weights=dH, minlength=n_pts)
        ll_ev = float(np.sum(e * (np.log(k) - k * np.log(lam) + (k - 1.0) * log_t)))
        # Gamma marginal sum_{m=0}^{d_p-1} log(1 + m * theta) vectorized via lookup
        m_lut = np.zeros(max_d + 1)
        if max_d > 0:
            m_lut[1:] = np.cumsum(np.log(1.0 + np.arange(max_d) * theta))
        ll_fr = float(np.sum(m_lut[d_p] - (1.0 / theta + d_p) * np.log1p(theta * dH_p)))
        return -(ll_ev + ll_fr)

    best = None
    for x0 in ([-0.25, -0.5, -0.5], [0.0, 0.0, 0.0], [-0.3, 0.2, -1.5]):
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=[(-3.0, 3.0), (-8.0, 8.0), (-8.0, 4.0)])
        if best is None or res.fun < best.fun:
            best = res
    if not best.success:
        res2 = optimize.minimize(nll, best.x, method="Nelder-Mead", options={"maxiter": 1000})
        if res2.fun < best.fun:
            best = res2
    k = float(np.exp(np.clip(best.x[0], -3.0, 3.0)))
    lam = float(np.exp(np.clip(best.x[1], -8.0, 8.0)))
    theta = float(np.exp(np.clip(best.x[2], -8.0, 4.0)))
    ll = float(-best.fun)
    return {"shape_k": k, "scale_hr": lam, "theta_frailty": theta, "ll": ll, "aic": float(6.0 - 2.0 * ll), "converged": bool(np.isfinite(ll))}


def fit_lognormal_lt(t_hr: np.ndarray, e: np.ndarray, L_hr: np.ndarray):
    has_L = L_hr > 0.0
    lt = np.log(np.maximum(t_hr, 1e-6))
    lL = np.log(np.maximum(L_hr, 1e-6))

    def nll(params):
        mu = float(np.clip(params[0], -10.0, 10.0))
        sig = float(np.exp(np.clip(params[1], -3.0, 3.0)))
        ll_ev = np.sum(e * (stats.norm.logpdf((lt - mu) / sig) - np.log(sig) - lt))
        ll_ce = np.sum((1.0 - e) * stats.norm.logsf((lt - mu) / sig))
        ll_tr = np.sum(np.where(has_L, stats.norm.logsf((lL - mu) / sig), 0.0))
        return -(ll_ev + ll_ce - ll_tr)

    best = None
    for x0 in ([0.0, 0.5], [-0.5, 0.2], [0.5, 0.8]):
        res = optimize.minimize(nll, x0, method="BFGS")
        if best is None or res.fun < best.fun:
            best = res
    mu = float(best.x[0])
    sig = float(np.exp(np.clip(best.x[1], -3.0, 3.0)))
    ll = float(-best.fun)
    return {"shape_k": np.nan, "scale_hr": float(np.exp(mu)), "mu_lognorm": mu, "sigma_lognorm": sig, "theta_frailty": 0.0, "ll": ll, "aic": float(4.0 - 2.0 * ll), "converged": bool(best.success or np.isfinite(ll))}


def fit_flex_spline_poisson(t_hr: np.ndarray, e: np.ndarray, L_hr: np.ndarray):
    """Flexible parametric survival via 3-df natural cubic spline on log(t) over fine piecewise intervals."""
    cuts = np.array([1e-4, 0.05, 0.1, 0.1667, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 12.0, 24.0, 200.0])
    mids = 0.5 * (cuts[:-1] + cuts[1:])
    ev_cnt = np.zeros(len(mids))
    exp_hr = np.zeros(len(mids))
    for k in range(len(mids)):
        a, b = cuts[k], cuts[k + 1]
        lo = np.maximum(L_hr, a)
        hi = np.minimum(t_hr, b)
        dt = np.maximum(hi - lo, 0.0)
        exp_hr[k] = float(np.sum(dt))
        ev_cnt[k] = float(np.sum((e == 1) & (t_hr > a) & (t_hr <= b)))
    keep = exp_hr > 1e-8
    log_m = np.log(mids[keep])
    X_sp = np.asarray(dmatrix("cr(x, df=3)", {"x": log_m}, return_type="dataframe"), dtype=float)
    glm = sm.GLM(ev_cnt[keep], X_sp, family=sm.families.Poisson(), offset=np.log(exp_hr[keep])).fit(maxiter=200)
    # Approximate event log-likelihood at episode level
    rates = np.clip(glm.predict(X_sp, offset=np.zeros(int(keep.sum()))), 1e-8, 1e4)
    cum_r = np.zeros(len(mids))
    cum_r[keep] = rates
    ll = 0.0
    for ti, ei, Li in zip(t_hr, e, L_hr):
        for k in range(len(mids)):
            a, b = cuts[k], cuts[k + 1]
            dt = max(min(ti, b) - max(Li, a), 0.0)
            ll -= cum_r[k] * dt
            if ei == 1 and ti > a and ti <= b:
                ll += np.log(max(cum_r[k], 1e-8))
    return {"glm": glm, "cuts": cuts, "mids": mids, "keep": keep, "cum_r": cum_r, "ll": float(ll), "aic": float(8.0 - 2.0 * ll), "converged": bool(glm.converged)}


def cond_prob_from_H(H_fn, t0_hr: float, delta_hr: float) -> float:
    return float(1.0 - np.exp(-(H_fn(t0_hr + delta_hr) - H_fn(t0_hr))))


def build_all_known_onset_runs() -> pd.DataFrame:
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    iv_four = pd.concat(
        [ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]],
        ignore_index=True,
    )
    rows = []
    for (coh, pt, rec), g_raw in iv_four.groupby(["cohort", "patient", "record"], sort=True):
        g = collapse_adjacent_intervals(g_raw)
        runs = extract_full_af_runs(g)
        for r in runs:
            if r["pre_rhythm"] == "nonAF" and r["dur_sec"] > 0.0:
                rows.append({
                    "cohort": coh,
                    "patient_id": f"{coh}:{pt}",
                    "dur_sec": float(r["dur_sec"]),
                    "terminated": int(r["post_rhythm"] == "nonAF"),
                })
    return pd.DataFrame(rows)


def main():
    print("Step 2: Spitaler duration-dependence replication...", flush=True)
    enriched = pd.read_parquet(SPIT_LOCAL / "spitaler_enriched_manifest.parquet")
    all_known = build_all_known_onset_runs()

    pop_specs = [
        ("4Cohort_Landmark6m_n734", enriched, 360.0 / 3600.0),
        ("3Cohort_NoZenodo_Landmark6m_n618", enriched[enriched["cohort"] != "ZENODO"].copy(), 360.0 / 3600.0),
        ("4Cohort_AllKnownOnset_Entry0s", all_known, 0.0),
        ("3Cohort_NoZenodo_AllKnownOnset_Entry0s", all_known[all_known["cohort"] != "ZENODO"].copy(), 0.0),
    ]

    rng = np.random.default_rng(2026)
    model_rows = []
    curve_rows = []
    landmarks_min = [6, 15, 30, 60, 120, 240, 1440]

    for pop_name, df_p, L_val in pop_specs:
        t_hr = np.maximum(df_p["dur_sec"].to_numpy(float) / 3600.0, L_val + 1e-4)
        e = df_p["terminated"].to_numpy(int)
        L_arr = np.full(len(df_p), L_val, dtype=float)
        _, pt_codes = np.unique(df_p["patient_id"].to_numpy(), return_inverse=True)

        m_exp = fit_exponential_lt(t_hr, e, L_arr)
        m_wei = fit_weibull_lt(t_hr, e, L_arr)
        m_fr = fit_weibull_frailty_lt(t_hr, e, L_arr, pt_codes)
        m_ln = fit_lognormal_lt(t_hr, e, L_arr)
        m_sp = fit_flex_spline_poisson(t_hr, e, L_arr)

        # Patient-cluster bootstrap for Weibull k (500 reps) and Shared-Frailty (k, theta) (200 reps) on primary 6m populations
        n_boot_w = 500 if L_val > 0 else 200
        n_boot_f = 200 if L_val > 0 else 100
        uniq_pts = np.unique(pt_codes)
        pt_idx_list = [np.where(pt_codes == u)[0] for u in uniq_pts]
        wk_boot, fk_boot, fth_boot = [], [], []
        for b in range(n_boot_w):
            draw = rng.integers(0, len(pt_idx_list), size=len(pt_idx_list))
            idx_cat = np.concatenate([pt_idx_list[j] for j in draw])
            rw = fit_weibull_lt(t_hr[idx_cat], e[idx_cat], L_arr[idx_cat])
            if np.isfinite(rw["shape_k"]):
                wk_boot.append(rw["shape_k"])
            if b < n_boot_f:
                pt_b = np.concatenate([np.full(len(pt_idx_list[j]), k_b) for k_b, j in enumerate(draw)])
                rf = fit_weibull_frailty_lt(t_hr[idx_cat], e[idx_cat], L_arr[idx_cat], pt_b)
                if np.isfinite(rf["shape_k"]):
                    fk_boot.append(rf["shape_k"])
                    fth_boot.append(rf["theta_frailty"])

        for mname, md, k_b, th_b in [
            ("Exponential", m_exp, [], []),
            ("Weibull", m_wei, wk_boot, []),
            ("Weibull_SharedFrailty", m_fr, fk_boot, fth_boot),
            ("LogNormal", m_ln, [], []),
            ("Flexible_3df_PoissonSpline", m_sp, [], []),
        ]:
            model_rows.append({
                "population": pop_name,
                "model": mname,
                "entry_hr": L_val,
                "n_episodes": len(df_p),
                "n_patients": len(uniq_pts),
                "n_events": int(e.sum()),
                "shape_k": md.get("shape_k", np.nan),
                "shape_k_boot_lo": float(np.percentile(k_b, 2.5)) if len(k_b) >= 20 else np.nan,
                "shape_k_boot_hi": float(np.percentile(k_b, 97.5)) if len(k_b) >= 20 else np.nan,
                "scale_hr": md.get("scale_hr", np.nan),
                "theta_frailty": md.get("theta_frailty", np.nan),
                "theta_boot_lo": float(np.percentile(th_b, 2.5)) if len(th_b) >= 20 else np.nan,
                "theta_boot_hi": float(np.percentile(th_b, 97.5)) if len(th_b) >= 20 else np.nan,
                "loglik": md["ll"],
                "aic": md["aic"],
                "converged": md["converged"],
                "endpoint_definition": "annotated_AF_to_nonAF_transition",
            })

        # Conditional termination probabilities at supported landmarks on primary 6m populations
        if L_val > 0:
            H_exp = lambda x, lam=1.0 / m_exp["scale_hr"]: lam * x
            H_wei = lambda x, k=m_wei["shape_k"], lam=m_wei["scale_hr"]: (x / lam) ** k
            # Frailty marginal survival at t0 is S(t0) = (1 + theta * H(t0))^(-1/theta)
            S_fr = lambda x, k=m_fr["shape_k"], lam=m_fr["scale_hr"], th=m_fr["theta_frailty"]: (1.0 + th * ((x / lam) ** k)) ** (-1.0 / th)
            mu_ln, sig_ln = m_ln["mu_lognorm"], m_ln["sigma_lognorm"]
            S_ln = lambda x: float(stats.norm.sf((np.log(max(x, 1e-6)) - mu_ln) / sig_ln))

            for lm_m in landmarks_min:
                t0_hr = lm_m / 60.0
                at_risk = t_hr > t0_hr + 1e-9
                n_ar = int(np.sum(at_risk))
                n_pt_ar = int(df_p.loc[at_risk, "patient_id"].nunique())
                n_ev_1h = int(np.sum(at_risk & (e == 1) & (t_hr <= t0_hr + 1.0)))
                n_ev_24h = int(np.sum(at_risk & (e == 1) & (t_hr <= t0_hr + 24.0)))
                supported_1h = (n_ar >= 20) and (n_pt_ar >= 10) and (n_ev_1h >= 5)
                supported_24h = (n_ar >= 20) and (n_pt_ar >= 10) and (n_ev_24h >= 5) and (float(np.max(t_hr)) >= t0_hr + 24.0)

                # Nonparametric KM at landmark t0_hr for next 1h
                km_p1h = np.nan
                if n_ar >= 10:
                    rem = t_hr[at_risk] - t0_hr
                    kmf = KaplanMeierFitter().fit(rem, event_observed=e[at_risk])
                    km_p1h = float(1.0 - kmf.predict(1.0))

                curve_rows.append({
                    "population": pop_name,
                    "landmark_min": lm_m,
                    "n_at_risk": n_ar,
                    "n_patients_at_risk": n_pt_ar,
                    "n_events_next_1h": n_ev_1h,
                    "n_events_next_24h": n_ev_24h,
                    "support_flag_1h": "SUPPORTED" if supported_1h else "INSUFFICIENT_SUPPORT",
                    "support_flag_24h": "SUPPORTED" if supported_24h else "UNSUPPORTED_HORIZON_OR_SAMPLE",
                    "km_cond_term_1h": km_p1h if supported_1h else np.nan,
                    "exp_cond_term_1h": cond_prob_from_H(H_exp, t0_hr, 1.0) if supported_1h else np.nan,
                    "weibull_cond_term_1h": cond_prob_from_H(H_wei, t0_hr, 1.0) if supported_1h else np.nan,
                    "frailty_weibull_cond_term_1h": float(1.0 - S_fr(t0_hr + 1.0) / S_fr(t0_hr)) if supported_1h else np.nan,
                    "lognormal_cond_term_1h": float(1.0 - S_ln(t0_hr + 1.0) / max(S_ln(t0_hr), 1e-12)) if supported_1h else np.nan,
                })

    mod_df = pd.DataFrame(model_rows)
    cur_df = pd.DataFrame(curve_rows)
    mod_df.to_csv(RES / "duration_dependence_models.csv", index=False)
    cur_df.to_csv(RES / "conditional_termination_curves.csv", index=False)

    print("\n=== DURATION DEPENDENCE MODELS ===")
    print(mod_df[["population", "model", "n_episodes", "n_events", "shape_k", "shape_k_boot_lo", "shape_k_boot_hi", "theta_frailty", "aic"]].to_string(index=False))
    print("\n=== CONDITIONAL TERMINATION CURVES (4-COHORT) ===")
    print(cur_df[cur_df["population"] == "4Cohort_Landmark6m_n734"].to_string(index=False))


if __name__ == "__main__":
    main()
