#!/data/mithunmanivannan/codex_artifacts/af_survivalpfn/env/bin/python
"""
T-CAIREM AF Episode Termination Benchmark — Stage 3 (Part 2):
Genuine Pretrained SurvivalPFN Benchmark (M23), Context-Size Sensitivity, and
Chronological Personalized Context Evaluation.
"""
import hashlib
import os
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from survivalpfn import SurvivalEstimator

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments/af_termination_survival_benchmark/results"
CKPT = Path(os.environ.get("SURVIVALPFN_CKPT", "/data/mithunmanivannan/codex_artifacts/af_survivalpfn/survivalpfn_v0.1.pt"))
HORIZONS = np.array([300.0, 900.0, 1800.0, 3600.0], dtype=np.float32)
HORIZON = 3600.0


def km_censoring_weights(t_sec: np.ndarray, ev: np.ndarray, horizon: float = HORIZON):
    # Pure numpy Kaplan-Meier for censoring distribution G(t)
    t_c = np.minimum(t_sec, horizon)
    c_ev = (1 - ev).astype(int)
    uniq_t = np.sort(np.unique(t_c[c_ev == 1]))
    s_vals = {}
    s_cur = 1.0
    for ut in uniq_t:
        at_risk = np.sum(t_c >= ut)
        d_c = np.sum((t_c == ut) & (c_ev == 1))
        if at_risk > 0:
            s_cur *= (1.0 - d_c / at_risk)
        s_vals[ut] = s_cur

    def predict_g(tv: float) -> float:
        past = [ut for ut in uniq_t if ut <= tv]
        return max(0.05, s_vals[past[-1]]) if past else 1.0

    known = ((ev == 1) & (t_sec <= horizon)) | (t_sec >= horizon - 1e-6)
    y_h = ((ev == 1) & (t_sec <= horizon)).astype(float)
    w = np.zeros(len(t_sec), dtype=float)
    for i in range(len(t_sec)):
        if known[i]:
            te = min(float(t_sec[i]), horizon) if (ev[i] == 1 and t_sec[i] <= horizon) else horizon
            w[i] = 1.0 / predict_g(te)
    return y_h, w


def score_ipcw(y_h: np.ndarray, w: np.ndarray, p_pred: np.ndarray):
    m = w > 0
    if m.sum() < 10 or len(np.unique(y_h[m])) < 2:
        return np.nan, np.nan
    pc = np.clip(p_pred[m], 1e-4, 1.0 - 1e-4)
    return float(roc_auc_score(y_h[m], pc, sample_weight=w[m])), float(np.average((y_h[m] - pc) ** 2, weights=w[m]))


def estimate_eb(s_arr: np.ndarray, n_arr: np.ndarray):
    m = n_arr > 0
    rates = s_arr[m] / n_arr[m] if m.any() else np.array([0.5])
    mu = float(np.clip(np.mean(rates), 0.05, 0.95))
    v = float(np.var(rates, ddof=1)) if len(rates) > 1 else 0.05
    conc = max(0.5, min(20.0, mu * (1.0 - mu) / max(v, 1e-4) - 1.0))
    return conc * mu, conc * (1.0 - mu)


def main():
    ckpt_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    man = pd.read_parquet(RES / "canonical_episode_manifest.parquet").reset_index(drop=True)
    cohs = sorted(man["cohort"].unique())
    est = SurvivalEstimator(model_path=str(CKPT), device="cuda")

    arms = {
        "A1_Burden": ["w6h_burden", "w6h_zero"],
        "A2_Burden_Density": ["w6h_burden", "w6h_zero", "w6h_density_fill"],
        "A3_ConvHistory": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"],
        "A4_ConvHistory_Density": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill"],
        "A5_ConvHistory_Pers": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m"],
        "A6_Pers_Density": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m", "w6h_density_fill"],
        "A8_Pers_VentECG": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m", "vent_rate_bpm", "median_rr_ms", "rr_rmssd_ms", "rr_sampen", "rr_iqr_over_med", "sqi_pass_f"],
        "A9_VentECG_Density": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m", "vent_rate_bpm", "median_rr_ms", "rr_rmssd_ms", "rr_sampen", "rr_iqr_over_med", "sqi_pass_f", "w6h_density_fill"],
    }

    ablation_arms = {
        "A5_Pers_NonRedundant": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m"],
        "A5_Pers_Compact_ResEB": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "eb_prior_prob_60m"],
        "A5_Pers_EB_Only": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "eb_prior_prob_60m"],
    }

    gkf = GroupKFold(n_splits=5)
    splits = {
        "LOCO": [(np.where(man["cohort"] != c)[0], np.where(man["cohort"] == c)[0]) for c in cohs],
        "Patient_5Fold": list(gkf.split(man, man["event_60m"], groups=man["patient"])),
    }

    t_all = man["remaining_sec"].to_numpy(np.float32)
    e_all = man["terminated"].to_numpy(np.float32)
    y_h_all, w_all = km_censoring_weights(t_all, e_all)
    w_coh = w_all.copy()
    for c in cohs:
        cm = man["cohort"].values == c
        _, w_coh[cm] = km_censoring_weights(t_all[cm], e_all[cm])

    b_rows, coh_rows, ab_rows, oof_chunks = [], [], [], []
    all_arm_items = [(k, v, False) for k, v in arms.items()] + [(k, v, True) for k, v in ablation_arms.items()]
    for sp_nm, sp_list in splits.items():
        for arm_nm, cols, is_ab in all_arm_items:
            t0 = time.perf_counter()
            p_oof = np.zeros(len(man), dtype=float)
            for tr_i, te_i in sp_list:
                d_tr, d_te = man.iloc[tr_i].copy(), man.iloc[te_i].copy()
                if "eb_prior_prob_60m" in cols:
                    a_eb, b_eb = estimate_eb(d_tr["f4_n_prior_term_60m"].values, d_tr["f4_n_prior_resolved_60m"].values)
                    d_tr["eb_prior_prob_60m"] = (a_eb + d_tr["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_tr["f4_n_prior_resolved_60m"].values)
                    d_te["eb_prior_prob_60m"] = (a_eb + d_te["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_te["f4_n_prior_resolved_60m"].values)
                imp, sc = SimpleImputer(strategy="median"), StandardScaler()
                X_tr = sc.fit_transform(imp.fit_transform(d_tr[cols])).astype(np.float32)
                X_te = sc.transform(imp.transform(d_te[cols])).astype(np.float32)
                est.fit(X=X_tr, T=t_all[tr_i], delta=e_all[tr_i])
                s_mat = est.S(X_te, HORIZONS)
                p_oof[te_i] = np.clip(1.0 - s_mat[:, 3], 1e-4, 1.0 - 1e-4)

            oof_chunks.append(pd.DataFrame({
                "validation": sp_nm,
                "model": "M23_SurvivalPFN",
                "arm": arm_nm,
                "row_idx": np.arange(len(man), dtype=int),
                "p_pred": p_oof,
            }))
            auc_p, bri_p = score_ipcw(y_h_all, w_all, p_oof)
            c_aucs, c_bris = [], []
            for c in cohs:
                cm = man["cohort"].values == c
                ca, cb = score_ipcw(y_h_all[cm], w_coh[cm], p_oof[cm])
                c_aucs.append(ca); c_bris.append(cb)
                if not is_ab:
                    coh_rows.append({
                        "validation": sp_nm, "cohort": c, "model": "M23_SurvivalPFN", "arm": arm_nm,
                        "n_episodes": int(cm.sum()), "n_patients": int(man.loc[cm, "patient"].nunique()),
                        "auroc_60m": ca, "brier_60m": cb,
                    })
            if not is_ab:
                b_rows.append({
                    "validation": sp_nm, "model": "M23_SurvivalPFN", "arm": arm_nm,
                    "n_episodes": len(man), "n_patients": int(man["patient"].nunique()),
                    "auroc_60m_pooled": auc_p, "brier_60m_pooled": bri_p,
                    "macro_auroc_60m": float(np.nanmean(c_aucs)), "macro_brier_60m": float(np.nanmean(c_bris)),
                    "wall_seconds": time.perf_counter() - t0, "ckpt_sha256_prefix": ckpt_sha[:16],
                })
                print(f"SurvivalPFN {sp_nm} | {arm_nm}: macro_auroc={np.nanmean(c_aucs):.4f}, macro_brier={np.nanmean(c_bris):.4f}", flush=True)
            else:
                ab_rows.append({
                    "validation": sp_nm, "model": "M23_SurvivalPFN", "arm": arm_nm,
                    "n_features": len(cols),
                    "macro_auroc_60m": float(np.nanmean(c_aucs)), "macro_brier_60m": float(np.nanmean(c_bris)),
                    "auroc_60m_pooled": auc_p, "brier_60m_pooled": bri_p,
                })

    pd.DataFrame(b_rows).to_csv(RES / "survivalpfn_benchmark.csv", index=False)
    pd.DataFrame(coh_rows).to_csv(RES / "survivalpfn_cohort_performance.csv", index=False)
    pd.DataFrame(ab_rows).to_csv(RES / "survivalpfn_ablation_performance.csv", index=False)
    pd.concat(oof_chunks, ignore_index=True).to_parquet(RES / "oof_predictions_survivalpfn.parquet", index=False)

    # Context-size sensitivity (64, 128, 256, 512, full) across seeds 17, 42, 73 on A3 & A4 (LOCO)
    max_fold_train_n = max(len(tr_i) for tr_i, _ in splits["LOCO"])
    fold_train_sizes = {c: int(np.sum(man["cohort"] != c)) for c in cohs}
    ctx_rows = []
    for arm_nm in ["A3_ConvHistory", "A4_ConvHistory_Density"]:
        cols = arms[arm_nm]
        for ctx_sz in [64, 128, 256, 512, "full"]:
            seeds = [17] if ctx_sz == "full" else [17, 42, 73]
            for sd in seeds:
                rng = np.random.default_rng(sd)
                p_oof = np.zeros(len(man), dtype=float)
                used_n = []
                for tr_i, te_i in splits["LOCO"]:
                    if ctx_sz != "full" and len(tr_i) > int(ctx_sz):
                        sel = rng.choice(tr_i, size=int(ctx_sz), replace=False)
                    else:
                        sel = tr_i
                    used_n.append(len(sel))
                    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
                    X_tr = sc.fit_transform(imp.fit_transform(man.iloc[sel][cols])).astype(np.float32)
                    X_te = sc.transform(imp.transform(man.iloc[te_i][cols])).astype(np.float32)
                    est.fit(X=X_tr, T=t_all[sel], delta=e_all[sel])
                    p_oof[te_i] = np.clip(1.0 - est.S(X_te, HORIZONS)[:, 3], 1e-4, 1.0 - 1e-4)
                c_aucs, c_bris = [], []
                for c in cohs:
                    cm = man["cohort"].values == c
                    ca, cb = score_ipcw(y_h_all[cm], w_coh[cm], p_oof[cm])
                    c_aucs.append(ca); c_bris.append(cb)
                note = (
                    f"context_size={ctx_sz} >= max_fold_train_n={max_fold_train_n}; equals full available LOCO training context "
                    f"(held-out train sizes: IRIDIA={fold_train_sizes['IRIDIA']}, LTAFDB={fold_train_sizes['LTAFDB']}, SHDB={fold_train_sizes['SHDB']})"
                    if (ctx_sz == "full" or int(ctx_sz) >= max_fold_train_n)
                    else f"subsampled to <= {ctx_sz} episodes per LOCO training fold"
                )
                ctx_rows.append({
                    "arm": arm_nm, "context_size": str(ctx_sz), "seed": sd,
                    "max_fold_train_n": int(max_fold_train_n),
                    "actual_mean_train_n": float(np.mean(used_n)),
                    "macro_auroc_60m": float(np.nanmean(c_aucs)), "macro_brier_60m": float(np.nanmean(c_bris)),
                    "note": note,
                })
    pd.DataFrame(ctx_rows).to_csv(RES / "survivalpfn_context_sensitivity.csv", index=False)
    print("Saved survivalpfn_benchmark.csv, OOFs, and survivalpfn_context_sensitivity.csv")


if __name__ == "__main__":
    main()
