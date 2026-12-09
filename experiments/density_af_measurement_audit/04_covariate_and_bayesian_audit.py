#!/home/mithunmanivannan/.venv/bin/python3
"""
Experiment 8 & 9: Covariate Temporal-Provenance Audit & Bayesian Gamma-Frailty Audit.
Outputs:
  - covariate_temporal_provenance.csv
  - bayesian_likelihood_and_update_audit.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")

CONV_COLS = iso_mod.CONV_COLS


def ipcw_brier(y: np.ndarray, p_event: np.ndarray, w: np.ndarray) -> float:
    mask = w > 0
    return float(np.average((y[mask] - p_event[mask]) ** 2, weights=w[mask]))


def weighted_auc(y: np.ndarray, p_event: np.ndarray, w: np.ndarray) -> float:
    mask = w > 0
    return float(roc_auc_score(y[mask], p_event[mask], sample_weight=w[mask]))


def main():
    df = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    print(f"Loaded personalized_episodes.parquet: {df.shape}")

    # =========================================================================
    # EXPERIMENT 8: Covariate & Temporal-Provenance Audit
    # =========================================================================
    print("\n--- Running Experiment 8: Covariate & Temporal-Provenance Audit ---")
    cov_specs = [
        # (col, group, cutoff, uses_density, unit, notes)
        ("w6h_burden", "conv_history", "<= onset_sec", False, "fraction [0,1]", "6h pre-onset AF duration / known obs duration"),
        ("w6h_zero", "conv_history", "<= onset_sec", False, "binary {0,1}", "1 if w6h_af_sec == 0"),
        ("w6h_log_runs", "conv_history", "<= onset_sec", False, "log(1+count)", "log1p of AF runs in 6h pre-onset"),
        ("w6h_log_recency", "conv_history", "<= onset_sec", False, "log(1+sec)", "log1p of time since last AF offset in 6h window"),
        ("w6h_longest_share_fill", "conv_history", "<= onset_sec", False, "fraction [0,1]", "longest_sec / af_sec (0 if no AF)"),
        ("log_exact_last_dur", "conv_history", "<= onset_sec", False, "log(1+sec)", "log1p of exact last AF episode duration"),
        ("has_prior_af", "conv_history", "<= onset_sec", False, "binary {0,1}", "1 if any prior AF before onset_sec"),
        ("w6h_density", "density", "<= onset_sec", True, "fraction (0,1]", "Exact Charitos density in 6h pre-onset; NaN if b in {0,1}"),
        ("w6h_density_fill", "density", "<= onset_sec", True, "fraction [0,1]", "w6h_density with 0-fill when b==0, 1-fill when b==1"),
        ("hist_mean_density", "density_rel", "<= onset_sec (past-only)", True, "fraction (0,1]", "Mean of prior defined w6h_density in recording"),
        ("w30m_density_fill", "density_multiscale", "<= onset_sec", True, "fraction [0,1]", "30m pre-onset density filled"),
        ("w1h_density_fill", "density_multiscale", "<= onset_sec", True, "fraction [0,1]", "1h pre-onset density filled"),
        ("ord_last1_dur", "ordered_history", "<= onset_sec", False, "seconds", "Most recent prior AF episode duration"),
        ("ord_last2_dur", "ordered_history", "<= onset_sec", False, "seconds", "Second most recent prior AF episode duration"),
        ("ord_last_gap", "ordered_history", "<= onset_sec", False, "seconds", "Gap between last AF offset and current onset"),
        ("ord_dur_trend", "ordered_history", "<= onset_sec", False, "ratio/log", "Trend in prior AF durations"),
        ("n_prior_complete_ep", "patient_history", "<= onset_sec", False, "count", "Prior completed AF episodes in recording"),
        ("n_prior_ge6m", "patient_history", "<= onset_sec", False, "count", "Prior >=6m AF episodes in recording"),
        ("n_prior_ge6m_term", "patient_history", "<= onset_sec", False, "count", "Prior terminated >=6m AF episodes"),
        ("prior_known_obs_hours", "patient_history", "<= onset_sec", False, "hours", "Known-rhythm observation hours before onset"),
        ("hist_term_rate_per_h", "patient_history", "<= onset_sec", False, "events/hour", "Empirical prior termination rate"),
        ("hist_init_rate_per_h", "patient_history", "<= onset_sec", False, "events/hour", "Empirical prior AF initiation rate"),
        ("hist_mean_burden", "patient_history", "<= onset_sec", False, "fraction", "Past-only mean 6h burden"),
        ("sqi_bsqi", "ecg_landmark", "(onset, onset+360s]", False, "fraction [0,1]", "Beat-agreement SQI in 6-min landmark window"),
        ("sqi_pass", "ecg_landmark", "(onset, onset+360s]", False, "bool", "bSQI >= 0.80 pass flag"),
        ("vent_rate_bpm", "ecg_landmark", "(onset, onset+360s]", False, "bpm", "Median ventricular rate in 6-min landmark window"),
        ("rr_iqr_over_med", "ecg_landmark", "(onset, onset+360s]", False, "ratio", "RR IQR / median RR"),
        ("rr_rmssd_ms", "ecg_landmark", "(onset, onset+360s]", False, "ms", "RR RMSSD in 6-min landmark window"),
        ("rr_sampen", "ecg_landmark", "(onset, onset+360s]", False, "nats", "RR sample entropy"),
        ("afr_hz", "ecg_landmark", "(onset, onset+360s]", False, "Hz", "Atrial fibrillatory rate (QRS-cancelled)"),
        ("org_index", "ecg_landmark", "(onset, onset+360s]", False, "fraction", "Spectral organization index"),
        ("spec_decay", "ecg_landmark", "(onset, onset+360s]", False, "ratio", "Spectral decay"),
        ("fwave_env_mv", "ecg_landmark", "(onset, onset+360s]", False, "mV", "f-wave envelope amplitude"),
        ("fwave_sampen", "ecg_landmark", "(onset, onset+360s]", False, "nats", "f-wave sample entropy"),
    ]

    cov_rows = []
    for col, grp, cutoff, uses_dens, unit, notes in cov_specs:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.dtype == bool:
            s = s.astype(float)
        miss = int(s.isna().sum())
        valid = s.dropna()
        cov_rows.append({
            "covariate": col,
            "group": grp,
            "temporal_cutoff": cutoff,
            "uses_density": uses_dens,
            "unit": unit,
            "n_total": len(df),
            "n_missing": miss,
            "missing_pct": 100.0 * miss / len(df),
            "mean": float(valid.mean()) if len(valid) else np.nan,
            "sd": float(valid.std(ddof=1)) if len(valid) > 1 else np.nan,
            "median": float(valid.median()) if len(valid) else np.nan,
            "q25": float(valid.quantile(0.25)) if len(valid) else np.nan,
            "q75": float(valid.quantile(0.75)) if len(valid) else np.nan,
            "min": float(valid.min()) if len(valid) else np.nan,
            "max": float(valid.max()) if len(valid) else np.nan,
            "notes": notes,
        })

    # Verify hist_mean_density is strictly past-only
    recomp_hist_mean = np.full(len(df), np.nan)
    for (_, _), g in df.groupby(["cohort", "record"]):
        g_s = g.sort_values("onset_sec")
        idxs = g_s.index.to_numpy()
        dens_vals = g_s["w6h_density"].to_numpy(float)
        offsets = g_s["offset_sec"].to_numpy(float)
        onsets = g_s["onset_sec"].to_numpy(float)
        for j in range(len(idxs)):
            prior_vals = [dens_vals[l] for l in range(j) if offsets[l] <= onsets[j] + 1e-6 and not np.isnan(dens_vals[l])]
            if prior_vals:
                recomp_hist_mean[idxs[j]] = float(np.mean(prior_vals))
    mask_both = (~np.isnan(df["hist_mean_density"])) & (~np.isnan(recomp_hist_mean))
    max_hist_diff = float(np.max(np.abs(df.loc[mask_both, "hist_mean_density"] - recomp_hist_mean[mask_both]))) if mask_both.any() else 0.0
    print(f"Verified hist_mean_density strictly past-only max diff vs recomputed: {max_hist_diff:.3e}")

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(OUT_DIR / "covariate_temporal_provenance.csv", index=False)

    # =========================================================================
    # EXPERIMENT 9: Bayesian Gamma-Frailty & Update-Rule Audit
    # =========================================================================
    print("\n--- Running Experiment 9: Bayesian Gamma-Frailty & Update-Rule Audit ---")
    audit_rows = []

    # 9a. Check patient vs record multiplicity
    pts_gt1_rec = int((df.groupby("patient")["record"].nunique() > 1).sum())
    print(f"Patients with >1 record in personalized_episodes: {pts_gt1_rec} / {df['patient'].nunique()}")

    # 9b. Numerical quadrature verification of Pareto survival formula
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_full = sc.fit_transform(imp.fit_transform(df[CONV_COLS]))
    delta_all, last_bin_all = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
    ev_all = df["terminated"].to_numpy(int)
    pt_codes, pt_uniques = pd.factorize(df["patient"])
    gamma_hat, beta_hat, a_hat = gf_mod.fit_gamma_frailty_pe(delta_all, last_bin_all, ev_all, X_full, pt_codes, len(pt_uniques))
    N_prior, Lam_prior, _ = gf_mod.compute_strictly_past_frailty(df, X_full, gamma_hat, beta_hat, a_hat)
    S_closed = gf_mod.predict_pareto_survival(X_full, gamma_hat, beta_hat, a_hat, N_prior, Lam_prior)

    # Independent scipy.integrate.quad check on 25 representative episodes at 60m horizon
    eta_full = np.clip(X_full @ beta_hat, -15.0, 15.0)
    exp_g = np.exp(np.clip(gamma_hat, -12.0, 8.0))
    d_1h = np.array([max(0.0, min(1.0, gf_mod.BIN_EDGES_H[b + 1]) - gf_mod.BIN_EDGES_H[b]) for b in range(len(gf_mod.BIN_EDGES_H) - 1)])
    Lam_1h = np.exp(eta_full) * float(d_1h @ exp_g)
    quad_diffs = []
    for i in np.linspace(0, len(df) - 1, 25, dtype=int):
        al = a_hat + N_prior[i]
        be = a_hat + Lam_prior[i]
        l_new = Lam_1h[i]
        def integrand(z):
            return np.exp(-z * l_new) * (be ** al) / np.math.gamma(al) * (z ** (al - 1.0)) * np.exp(-be * z) if al < 170 else 0.0
        # Use log-pdf via scipy.stats.gamma(a=al, scale=1/be)
        dist = stats.gamma(a=al, scale=1.0 / be)
        val, _ = integrate.quad(lambda z: np.exp(-z * l_new) * dist.pdf(z), 0.0, np.inf, epsabs=1e-10, epsrel=1e-10)
        quad_diffs.append(abs(val - S_closed[i, 3]))
    max_quad_diff = float(np.max(quad_diffs))
    print(f"Max |Pareto closed-form - numerical Gamma quadrature| (25 episodes, 1h): {max_quad_diff:.3e}")
    audit_rows.append({
        "audit_check": "pareto_vs_gamma_quadrature_max_diff",
        "split": "full_fit",
        "scope": "25_episodes_1h",
        "n_episodes": len(df),
        "auroc": np.nan,
        "ipcw_brier": np.nan,
        "max_abs_diff": max_quad_diff,
        "notes": f"a_hat={a_hat:.4f}; verified shape-rate Gamma(a+N, a+Lam) exact integral",
    })

    # 9c. Update-rule variations in LOCO and 5-fold patient CV
    coh_levels = sorted(df["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    split_configs = {
        "leave_one_cohort_out": [(np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0]) for c in coh_levels],
        "patient_5fold_cv": list(gkf.split(df, df["event_60m"], groups=df["patient"])),
    }
    y1h, w1h = iso_mod.compute_ipcw(df, 3600.0)

    def eval_update_rule(rule_name: str, group_cols: list[str], max_k_prior: int | None):
        for split_type, splits in split_configs.items():
            p_ord = np.zeros(len(df))
            p_prior = np.zeros(len(df))
            p_post = np.zeros(len(df))
            for tr_idx, te_idx in splits:
                imp_s = SimpleImputer(strategy="median")
                sc_s = StandardScaler()
                X_tr = sc_s.fit_transform(imp_s.fit_transform(df[CONV_COLS].iloc[tr_idx]))
                X_te = sc_s.transform(imp_s.transform(df[CONV_COLS].iloc[te_idx]))
                X_all_s = np.zeros((len(df), len(CONV_COLS)))
                X_all_s[tr_idx] = X_tr
                X_all_s[te_idx] = X_te

                d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(int))
                ev_tr = df["terminated"].iloc[tr_idx].to_numpy(int)
                pt_tr, pt_u = pd.factorize(df["patient"].iloc[tr_idx])

                g_ord, b_ord = iso_mod.fit_ordinary_pe(d_tr, lb_tr, ev_tr, X_tr)
                g_gf, b_gf, a_gf = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))

                # Compute causal prior exposure under specified rule
                delta_s, _ = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
                eta_s = np.clip(X_all_s @ b_gf, -15.0, 15.0)
                exp_g_s = np.exp(np.clip(g_gf, -12.0, 8.0))
                Lam_s = np.exp(eta_s) * (delta_s @ exp_g_s)
                ev_s = df["terminated"].to_numpy(float)

                Np = np.zeros(len(df))
                Lp = np.zeros(len(df))
                for _, grp in df.groupby(group_cols):
                    gs = grp.sort_values("onset_sec")
                    idxs = gs.index.to_numpy()
                    ons = gs["onset_sec"].to_numpy(float)
                    offs = gs["offset_sec"].to_numpy(float)
                    for j in range(len(idxs)):
                        valid_priors = [l for l in range(j) if offs[l] <= ons[j] + 1e-6]
                        if max_k_prior is not None:
                            valid_priors = valid_priors[-max_k_prior:]
                        Np[idxs[j]] = sum(ev_s[idxs[l]] for l in valid_priors)
                        Lp[idxs[j]] = sum(Lam_s[idxs[l]] for l in valid_priors)

                # Ordinary PE prediction
                d_1h_v = np.array([max(0.0, min(1.0, gf_mod.BIN_EDGES_H[b + 1]) - gf_mod.BIN_EDGES_H[b]) for b in range(len(gf_mod.BIN_EDGES_H) - 1)])
                S_ord_te = np.exp(-np.exp(np.clip(X_te @ b_ord, -15.0, 15.0)) * float(d_1h_v @ np.exp(np.clip(g_ord, -12.0, 8.0))))
                p_ord[te_idx] = 1.0 - S_ord_te
                p_prior[te_idx] = 1.0 - gf_mod.predict_pareto_survival(X_te, g_gf, b_gf, a_gf, np.zeros(len(te_idx)), np.zeros(len(te_idx)))[:, 3]
                p_post[te_idx] = 1.0 - gf_mod.predict_pareto_survival(X_te, g_gf, b_gf, a_gf, Np[te_idx], Lp[te_idx])[:, 3]

            # Macro average across cohorts for LOCO, overall for 5fold
            if split_type == "leave_one_cohort_out":
                aucs_post = [weighted_auc(y1h[df["cohort"] == c], p_post[df["cohort"] == c], w1h[df["cohort"] == c]) for c in coh_levels]
                brs_post = [ipcw_brier(y1h[df["cohort"] == c], p_post[df["cohort"] == c], w1h[df["cohort"] == c]) for c in coh_levels]
                aucs_ord = [weighted_auc(y1h[df["cohort"] == c], p_ord[df["cohort"] == c], w1h[df["cohort"] == c]) for c in coh_levels]
                brs_ord = [ipcw_brier(y1h[df["cohort"] == c], p_ord[df["cohort"] == c], w1h[df["cohort"] == c]) for c in coh_levels]
                auc_m, br_m = float(np.mean(aucs_post)), float(np.mean(brs_post))
                d_auc = auc_m - float(np.mean(aucs_ord))
                d_br = br_m - float(np.mean(brs_ord))
            else:
                auc_m = weighted_auc(y1h, p_post, w1h)
                br_m = ipcw_brier(y1h, p_post, w1h)
                d_auc = auc_m - weighted_auc(y1h, p_ord, w1h)
                d_br = br_m - ipcw_brier(y1h, p_ord, w1h)

            print(f"{rule_name:28s} | {split_type:20s} | AUROC={auc_m:.4f} (d={d_auc:+.4f}) | Brier={br_m:.4f} (d={d_br:+.4f})")
            audit_rows.append({
                "audit_check": rule_name,
                "split": split_type,
                "scope": "618_episodes_1h",
                "n_episodes": len(df),
                "auroc": auc_m,
                "ipcw_brier": br_m,
                "max_abs_diff": d_auc,
                "notes": f"delta_vs_ordinary_AUROC={d_auc:+.4f}, delta_Brier={d_br:+.4f}",
            })

    eval_update_rule("baseline_record_all_ge6m", ["cohort", "record"], None)
    eval_update_rule("patient_level_all_ge6m", ["cohort", "patient"], None)
    eval_update_rule("record_last_5_ge6m", ["cohort", "record"], 5)
    eval_update_rule("record_last_1_ge6m", ["cohort", "record"], 1)

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(OUT_DIR / "bayesian_likelihood_and_update_audit.csv", index=False)
    print("Saved covariate_temporal_provenance.csv and bayesian_likelihood_and_update_audit.csv.")


if __name__ == "__main__":
    main()
