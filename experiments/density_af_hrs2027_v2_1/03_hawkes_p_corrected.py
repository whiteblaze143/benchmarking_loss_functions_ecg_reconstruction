#!/home/mithunmanivannan/.venv/bin/python3
"""V2.1 Part C: Corrected Hawkes-P with separate per-fold MLE, full fold audit, and Arms H/I re-evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V2_1_DIR))
from importlib import import_module
hr_mod = import_module("02_hawkes_r_corrected")

SEED = 2027
N_BOOT = 1000
BIN_EDGES = [0.0, 300.0, 900.0, 1800.0, 3600.0]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def forward_causal_intensities(t1_prior: np.ndarray, t2_prior: np.ndarray, t_on: float, theta: np.ndarray, horizon_min: float = 60.0) -> dict:
    mu1, mu2, a11, a12, a21, a22, b1, b2 = [float(x) for x in theta]
    t_L = t_on + 6.0
    c21 = a21 * np.exp(-b2 * (t_L - t_on))
    if len(t1_prior):
        c21 += float(np.sum(a21 * np.exp(-b2 * (t_L - t1_prior))))
    c22 = float(np.sum(a22 * np.exp(-b2 * (t_L - t2_prior)))) if len(t2_prior) else 0.0
    c2_sum = c21 + c22
    lam2_at_L = mu2 + c2_sum
    integ_1h = mu2 * horizon_min + (c2_sum / b2) * (1.0 - np.exp(-b2 * horizon_min))
    p_term_1h = float(1.0 - np.exp(-integ_1h))
    c11 = float(np.sum(a11 * np.exp(-b1 * (t_on - t1_prior)))) if len(t1_prior) else 0.0
    c12 = float(np.sum(a12 * np.exp(-b1 * (t_on - t2_prior)))) if len(t2_prior) else 0.0
    lam1_pre = mu1 + c11 + c12
    return dict(
        hawkes_p_lam1_pre=float(lam1_pre),
        hawkes_p_lam2_at_L=float(lam2_at_L),
        hawkes_p_1h_prob=p_term_1h,
        hawkes_p_log_ratio=float(np.log(max(lam1_pre, 1e-8) / max(lam2_at_L, 1e-8))),
        n_prior_transitions=int(len(t1_prior) + len(t2_prior)),
    )


def compute_ipcw(df: pd.DataFrame, horizon: float = 3600.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.minimum(df["remaining_sec"].to_numpy(float), horizon)
    e = df["terminated"].to_numpy(bool)
    c_ev = (~e) & (df["remaining_sec"].to_numpy(float) < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (df["remaining_sec"].to_numpy(float) <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(df))])
    w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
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


def main() -> None:
    episodes = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    df_ml = pd.read_parquet(V1_DIR / "ml_benchmark_dataset.parquet").reset_index(drop=True)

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
    split_configs = {
        "patient_5fold_cv": [(f"fold_{k}", tr, te) for k, (tr, te) in enumerate(gkf.split(df_ml, df_ml["event_60m"], groups=df_ml["patient"]))],
        "leave_one_cohort_out": [(c, np.where(df_ml["cohort"] != c)[0], np.where(df_ml["cohort"] == c)[0]) for c in coh_levels],
    }

    fold_audit_rows = []
    hp_pred_rows = []
    direct_eval_rows = []
    y1h, w1h = compute_ipcw(df_ml, 3600.0)
    m0 = w1h > 0

    for split_type, splits in split_configs.items():
        hp_feats = np.zeros((len(df_ml), 4), dtype=float)
        p_direct = np.zeros(len(df_ml), dtype=float)

        for fold_id, tr_idx, te_idx in splits:
            tr_pts = sorted(df_ml["patient"].iloc[tr_idx].unique().tolist())
            te_pts = sorted(df_ml["patient"].iloc[te_idx].unique().tolist())
            assert len(set(tr_pts) & set(te_pts)) == 0, "Patient overlap in Hawkes-P!"
            tr_set = set(tr_pts)
            dev_seqs = [(t1, t2) for pt, t1, t2 in rec_seqs.values() if pt in tr_set]

            fit = hr_mod.fit_hawkes_clean(dev_seqs, d1=0.0, d2=0.0)
            assert fit["valid_convergence"], f"Hawkes-P failed to converge on {split_type}/{fold_id}!"
            th = fit["theta"]

            fold_preds = []
            for idx in te_idx:
                r = df_ml.iloc[idx]
                key = (r["cohort"], r["record"])
                t_on_m = float(r["onset_sec"]) / 60.0
                if key in rec_seqs:
                    _, t1_r, t2_r = rec_seqs[key]
                    mask_p = t2_r <= t_on_m + 1e-6
                    res_h = forward_causal_intensities(t1_r[mask_p], t2_r[mask_p], t_on_m, th)
                else:
                    res_h = forward_causal_intensities(np.array([]), np.array([]), t_on_m, th)
                p_direct[idx] = res_h["hawkes_p_1h_prob"]
                hp_feats[idx] = [res_h["hawkes_p_lam1_pre"], res_h["hawkes_p_lam2_at_L"], res_h["hawkes_p_1h_prob"], res_h["hawkes_p_log_ratio"]]
                fold_preds.append((idx, res_h["hawkes_p_1h_prob"]))
                hp_pred_rows.append(
                    dict(
                        split_type=split_type, fold_id=fold_id, row_idx=int(idx),
                        run_id=r["run_id"], cohort=r["cohort"], patient=r["patient"],
                        onset_sec=float(r["onset_sec"]),
                        n_prior_transitions=res_h["n_prior_transitions"],
                        hawkes_p_lam1_pre=res_h["hawkes_p_lam1_pre"],
                        hawkes_p_lam2_at_L=res_h["hawkes_p_lam2_at_L"],
                        hawkes_p_1h_prob=res_h["hawkes_p_1h_prob"],
                        hawkes_p_log_ratio=res_h["hawkes_p_log_ratio"],
                    )
                )

            pred_hash = sha256_str(",".join(f"{i}:{p:.8f}" for i, p in fold_preds))
            fold_audit_rows.append(
                dict(
                    split_type=split_type, fold_id=fold_id,
                    n_train_patients=len(tr_pts), train_patients_hash=sha256_str(",".join(tr_pts)),
                    n_test_patients=len(te_pts), test_patients_hash=sha256_str(",".join(te_pts)),
                    n_dev_sequences=len(dev_seqs),
                    optimizer_success=fit["optimizer_success"], valid_convergence=fit["valid_convergence"],
                    train_loglik=fit["loglik"],
                    mu1=fit["mu1"], mu2=fit["mu2"], a11=fit["a11"], a12=fit["a12"],
                    a21=fit["a21"], a22=fit["a22"], beta1=fit["beta1"], beta2=fit["beta2"],
                    log_mu=fit["log_mu"], prediction_file_hash=pred_hash,
                )
            )

        # Direct Hawkes-P evaluation (within-cohort & macro & pooled)
        pc = np.clip(p_direct, 1e-6, 1 - 1e-6)
        coh_aucs, coh_brs = [], []
        for coh in coh_levels:
            mc = m0 & (df_ml["cohort"].to_numpy() == coh)
            auc_c = float(roc_auc_score(y1h[mc], pc[mc], sample_weight=w1h[mc]))
            br_c = float(np.average((y1h[mc] - pc[mc]) ** 2, weights=w1h[mc]))
            coh_aucs.append(auc_c)
            coh_brs.append(br_c)
            direct_eval_rows.append(dict(split_type=split_type, model="Hawkes_P_Direct", arm="HawkesP_Direct", cohort=coh, auroc_1h=auc_c, ipcw_brier_1h=br_c))
        direct_eval_rows.append(dict(split_type=split_type, model="Hawkes_P_Direct", arm="HawkesP_Direct", cohort="MACRO_3COHORT_MEAN", auroc_1h=float(np.mean(coh_aucs)), ipcw_brier_1h=float(np.mean(coh_brs))))
        direct_eval_rows.append(dict(split_type=split_type, model="Hawkes_P_Direct", arm="HawkesP_Direct", cohort="SUPPLEMENTARY_POOLED", auroc_1h=float(roc_auc_score(y1h[m0], pc[m0], sample_weight=w1h[m0])), ipcw_brier_1h=float(np.average((y1h[m0] - pc[m0]) ** 2, weights=w1h[m0]))))

    pd.DataFrame(fold_audit_rows).to_csv(V2_1_DIR / "hawkes_p_fold_audit.csv", index=False)
    pd.DataFrame(hp_pred_rows).to_parquet(V2_1_DIR / "hawkes_p_corrected_predictions.parquet", index=False)
    pd.DataFrame(direct_eval_rows).to_csv(V2_1_DIR / "hawkes_p_direct_eval.csv", index=False)

    print("=== V2.1 Part C: Corrected Hawkes-P Fold Audit ===")
    print(pd.DataFrame(fold_audit_rows)[["split_type", "fold_id", "n_train_patients", "n_test_patients", "valid_convergence", "train_loglik", "mu1", "mu2", "beta1", "beta2", "prediction_file_hash"]].to_string(index=False))
    print("\n=== Direct Hawkes-P Conditional Probability Evaluation ===")
    print(pd.DataFrame(direct_eval_rows).to_string(index=False))


if __name__ == "__main__":
    main()
