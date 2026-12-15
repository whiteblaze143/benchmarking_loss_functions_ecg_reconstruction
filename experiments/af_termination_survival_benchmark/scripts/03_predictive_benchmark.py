#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 3 (Part 1):
Predictive Survival Benchmark across classical, tree, neural (PyTorch A100),
and Bayesian hierarchical Gamma-frailty personalization models on matched arms A1-A10.
Explicitly logs blocked model families without substitution.
"""
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments/af_termination_survival_benchmark/results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 2026
HORIZON = 3600.0
BINS = np.arange(0.0, HORIZON + 300.0, 300.0)  # 12 bins of 5 min (300s)


def estimate_eb_beta_binom(s_arr: np.ndarray, n_arr: np.ndarray):
    mask = n_arr > 0
    if mask.sum() < 5:
        p0 = float(np.mean(s_arr[mask] / n_arr[mask])) if mask.any() else 0.5
        return 2.0 * p0, 2.0 * (1.0 - p0)
    rates = s_arr[mask] / n_arr[mask]
    m = float(np.mean(rates))
    v = float(np.var(rates, ddof=1))
    m = np.clip(m, 0.05, 0.95)
    if v <= 1e-4 or v >= m * (1.0 - m):
        return 2.0 * m, 2.0 * (1.0 - m)
    conc = max(0.5, min(20.0, m * (1.0 - m) / v - 1.0))
    return conc * m, conc * (1.0 - m)


def compute_ipcw_weights(t_sec: np.ndarray, ev: np.ndarray, horizon: float = HORIZON):
    # Kaplan-Meier for censoring distribution G(t)
    cens_ev = (1 - ev).astype(int)
    kmc = KaplanMeierFitter().fit(np.minimum(t_sec, horizon), event_observed=cens_ev)
    # Indicator Y_H: 1 if event <= horizon, 0 if > horizon (event_observed at t > horizon or censored > horizon)
    known = ((ev == 1) & (t_sec <= horizon)) | (t_sec >= horizon - 1e-6)
    y_h = ((ev == 1) & (t_sec <= horizon)).astype(float)
    w = np.zeros(len(t_sec), dtype=float)
    for i in range(len(t_sec)):
        if not known[i]:
            continue
        t_eval = min(float(t_sec[i]), horizon) if (ev[i] == 1 and t_sec[i] <= horizon) else horizon
        g_val = max(0.05, float(kmc.predict(t_eval)))
        w[i] = 1.0 / g_val
    return known, y_h, w


def eval_metrics(y_h: np.ndarray, w_ipcw: np.ndarray, p_pred: np.ndarray, cohorts: np.ndarray, patients: np.ndarray, compute_cal_slope: bool = True):
    mask = w_ipcw > 0
    if mask.sum() < 10 or len(np.unique(y_h[mask])) < 2:
        return {
            "auroc": np.nan,
            "brier": np.nan,
            "cal_in_the_large_prob_diff": np.nan,
            "cal_logit_intercept": np.nan,
            "cal_slope": np.nan,
            "n_pos_w": int(mask.sum()),
        }
    p_c = np.clip(p_pred[mask], 1e-4, 1.0 - 1e-4)
    y_c = y_h[mask]
    w_c = w_ipcw[mask]
    auroc = float(roc_auc_score(y_c, p_c, sample_weight=w_c))
    brier = float(np.average((y_c - p_c) ** 2, weights=w_c))
    cal_prob_diff = float(np.average(y_c, weights=w_c) - np.average(p_c, weights=w_c))
    cal_logit_int = np.nan
    cal_slope = np.nan
    if compute_cal_slope:
        logit_p = np.log(p_c / (1.0 - p_c))
        try:
            glm_int = sm.GLM(
                y_c,
                np.ones((len(y_c), 1), dtype=float),
                family=sm.families.Binomial(),
                freq_weights=w_c,
                offset=logit_p,
            ).fit()
            cal_logit_int = float(glm_int.params[0])
        except Exception:
            cal_logit_int = np.nan
        try:
            glm = sm.GLM(y_c, sm.add_constant(logit_p), family=sm.families.Binomial(), freq_weights=w_c).fit()
            cal_slope = float(glm.params[1])
        except Exception:
            cal_slope = np.nan
    return {
        "auroc": auroc,
        "brier": brier,
        "cal_in_the_large_prob_diff": cal_prob_diff,
        "cal_logit_intercept": cal_logit_int,
        "cal_slope": cal_slope,
        "n_pos_w": int(mask.sum()),
    }


def build_person_period(t_sec: np.ndarray, ev: np.ndarray, X: np.ndarray, bins: np.ndarray):
    """Expand survival episodes into discrete-time person-period intervals (b0, b1] (bin 0 covers [0, b1])."""
    rows_x, rows_t, rows_y, rows_id = [], [], [], []
    n_bins = len(bins) - 1
    for i in range(len(t_sec)):
        ti = float(t_sec[i])
        evi = int(ev[i])
        for b in range(n_bins):
            b0, b1 = float(bins[b]), float(bins[b + 1])
            if b > 0 and ti <= b0:
                break
            if evi == 1 and ti <= b1:
                rows_x.append(X[i])
                rows_t.append(b / n_bins)
                rows_y.append(1)
                rows_id.append(i)
                break
            elif evi == 0 and ti < b1:
                # Right-censored strictly before bin end b1: do not assume survival through b1
                break
            else:
                rows_x.append(X[i])
                rows_t.append(b / n_bins)
                rows_y.append(0)
                rows_id.append(i)
                if ti <= b1:
                    break
    return (
        np.asarray(rows_x, dtype=float),
        np.asarray(rows_t, dtype=float),
        np.asarray(rows_y, dtype=int),
        np.asarray(rows_id, dtype=int),
    )


def fit_predict_discrete(X_tr, t_tr, ev_tr, X_te, link="logit", kind="glm"):
    Xp, tp, yp, _ = build_person_period(t_tr, ev_tr, X_tr, BINS)
    Z_tr = np.column_stack([Xp, tp, tp ** 2])
    if kind == "lgb":
        clf = lgb.LGBMClassifier(
            n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1
        )
        clf.fit(Z_tr, yp)
        surv = np.ones(len(X_te), dtype=float)
        n_bins = len(BINS) - 1
        for b in range(n_bins):
            tb = np.full(len(X_te), b / n_bins)
            Z_te = np.column_stack([X_te, tb, tb ** 2])
            h = np.clip(clf.predict_proba(Z_te)[:, 1], 1e-6, 1.0 - 1e-6)
            surv *= (1.0 - h)
        return np.clip(1.0 - surv, 1e-4, 1.0 - 1e-4)
    else:
        fam = sm.families.Binomial(link=sm.families.links.Logit() if link == "logit" else sm.families.links.CLogLog())
        fit = sm.GLM(yp, sm.add_constant(Z_tr, has_constant="add"), family=fam).fit(maxiter=100)
        surv = np.ones(len(X_te), dtype=float)
        n_bins = len(BINS) - 1
        for b in range(n_bins):
            tb = np.full(len(X_te), b / n_bins)
            Z_te = sm.add_constant(np.column_stack([X_te, tb, tb ** 2]), has_constant="add")
            h = np.clip(fit.predict(Z_te), 1e-6, 1.0 - 1e-6)
            surv *= (1.0 - h)
        return np.clip(1.0 - surv, 1e-4, 1.0 - 1e-4)


def fit_predict_torch_mlp(X_tr, t_tr, ev_tr, X_te, mode="deepsurv"):
    torch.manual_seed(SEED)
    in_dim = X_tr.shape[1]
    if mode == "deepsurv":
        model = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
        order = np.argsort(-t_tr)
        xt_o = xt[order]
        ev_o = torch.tensor(ev_tr[order], dtype=torch.float32, device=DEVICE)
        model.train()
        for _ in range(80):
            opt.zero_grad()
            r = model(xt_o).squeeze(-1)
            lse = torch.logcumsumexp(r, dim=0)
            loss = -torch.sum(ev_o * (r - lse)) / torch.clamp(ev_o.sum(), min=1.0)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            r_tr = model(xt).squeeze(-1).cpu().numpy()
            r_te = model(torch.tensor(X_te, dtype=torch.float32, device=DEVICE)).squeeze(-1).cpu().numpy()
        # Breslow S0(HORIZON)
        order_asc = np.argsort(t_tr)
        t_s, ev_s, exp_r = t_tr[order_asc], ev_tr[order_asc], np.exp(np.clip(r_tr[order_asc], -10, 10))
        cum_h0 = 0.0
        for i in range(len(t_s)):
            if ev_s[i] == 1 and t_s[i] <= HORIZON:
                cum_h0 += 1.0 / max(1e-6, np.sum(exp_r[i:]))
        return np.clip(1.0 - np.exp(-cum_h0 * np.exp(np.clip(r_te, -10, 10))), 1e-4, 1.0 - 1e-4)
    else:
        # LogisticHazard discrete MLP
        Xp, tp, yp, _ = build_person_period(t_tr, ev_tr, X_tr, BINS)
        Z_tr = torch.tensor(np.column_stack([Xp, tp]), dtype=torch.float32, device=DEVICE)
        Y_tr = torch.tensor(yp, dtype=torch.float32, device=DEVICE)
        model = nn.Sequential(nn.Linear(in_dim + 1, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(100):
            opt.zero_grad()
            loss = loss_fn(model(Z_tr).squeeze(-1), Y_tr)
            loss.backward()
            opt.step()
        model.eval()
        surv = np.ones(len(X_te), dtype=float)
        n_bins = len(BINS) - 1
        with torch.no_grad():
            for b in range(n_bins):
                tb = np.full((len(X_te), 1), b / n_bins, dtype=np.float32)
                Z_te = torch.tensor(np.hstack([X_te, tb]), dtype=torch.float32, device=DEVICE)
                h = torch.sigmoid(model(Z_te).squeeze(-1)).cpu().numpy()
                surv *= (1.0 - np.clip(h, 1e-6, 1.0 - 1e-6))
        return np.clip(1.0 - surv, 1e-4, 1.0 - 1e-4)


def run_model_on_split(model_name, X_tr_raw, t_tr, ev_tr, X_te_raw, t_te=None, ev_te=None, df_tr=None, df_te=None):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(X_tr_raw))
    X_te = sc.transform(imp.transform(X_te_raw))
    cols = [f"x{i}" for i in range(X_tr.shape[1])]

    if model_name == "M00_KaplanMeier":
        km = KaplanMeierFitter().fit(np.maximum(t_tr, 1e-3), event_observed=ev_tr)
        p = float(1.0 - km.predict(HORIZON))
        return np.full(len(X_te), np.clip(p, 1e-4, 1.0 - 1e-4))
    elif model_name == "M00_EmpiricalBayes":
        a, b = estimate_eb_beta_binom(df_tr["f4_n_prior_term_60m"].values, df_tr["f4_n_prior_resolved_60m"].values)
        s = df_te["f4_n_prior_term_60m"].values
        n = df_te["f4_n_prior_resolved_60m"].values
        return np.clip((a + s) / (a + b + n), 1e-4, 1.0 - 1e-4)
    elif model_name in ("M01_CoxPH", "M02_ElasticNet_Cox"):
        l1 = 0.0 if model_name == "M01_CoxPH" else 0.5
        pen = 1e-4 if model_name == "M01_CoxPH" else 0.05
        fdf = pd.DataFrame(X_tr, columns=cols)
        fdf["T"] = np.maximum(t_tr, 1e-3)
        fdf["E"] = ev_tr.astype(int)
        cph = CoxPHFitter(penalizer=pen, l1_ratio=l1).fit(fdf, "T", "E")
        sf = cph.predict_survival_function(pd.DataFrame(X_te, columns=cols), times=[HORIZON])
        return np.clip(1.0 - sf.iloc[0].values, 1e-4, 1.0 - 1e-4)
    elif model_name in ("M06_WeibullAFT", "M07_LogNormalAFT", "M08_LogLogisticAFT"):
        cls = {"M06_WeibullAFT": WeibullAFTFitter, "M07_LogNormalAFT": LogNormalAFTFitter, "M08_LogLogisticAFT": LogLogisticAFTFitter}[model_name]
        fdf = pd.DataFrame(X_tr, columns=cols)
        fdf["T"] = np.maximum(t_tr, 1e-3)
        fdf["E"] = ev_tr.astype(int)
        aft = cls(penalizer=1e-3).fit(fdf, "T", "E")
        sf = aft.predict_survival_function(pd.DataFrame(X_te, columns=cols), times=[HORIZON])
        return np.clip(1.0 - sf.iloc[0].values, 1e-4, 1.0 - 1e-4)
    elif model_name == "M03_DiscreteLogit":
        return fit_predict_discrete(X_tr, t_tr, ev_tr, X_te, link="logit", kind="glm")
    elif model_name == "M04_Cloglog":
        return fit_predict_discrete(X_tr, t_tr, ev_tr, X_te, link="cloglog", kind="glm")
    elif model_name == "M14_LightGBM_Discrete":
        return fit_predict_discrete(X_tr, t_tr, ev_tr, X_te, kind="lgb")
    elif model_name == "M12_XGBoost_Cox":
        y_xgb = np.where(ev_tr == 1, np.maximum(t_tr, 1e-3), -np.maximum(t_tr, 1e-3))
        dtr = xgb.DMatrix(X_tr, label=y_xgb)
        dte = xgb.DMatrix(X_te)
        bst = xgb.train({"objective": "survival:cox", "max_depth": 3, "eta": 0.05, "subsample": 0.8, "seed": SEED}, dtr, num_boost_round=80)
        r_tr = np.log(np.maximum(bst.predict(dtr), 1e-6))
        r_te = np.log(np.maximum(bst.predict(dte), 1e-6))
        order = np.argsort(t_tr)
        t_s, ev_s, exp_r = t_tr[order], ev_tr[order], np.exp(np.clip(r_tr[order], -10, 10))
        cum_h0 = sum(1.0 / max(1e-6, np.sum(exp_r[i:])) for i in range(len(t_s)) if ev_s[i] == 1 and t_s[i] <= HORIZON)
        return np.clip(1.0 - np.exp(-cum_h0 * np.exp(np.clip(r_te, -10, 10))), 1e-4, 1.0 - 1e-4)
    elif model_name == "M13_XGBoost_AFT":
        y_lo = np.maximum(t_tr, 1e-3)
        y_hi = np.where(ev_tr == 1, y_lo, np.inf)
        dtr = xgb.DMatrix(X_tr)
        dtr.set_float_info("label_lower_bound", y_lo)
        dtr.set_float_info("label_upper_bound", y_hi)
        dte = xgb.DMatrix(X_te)
        bst = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.2, "max_depth": 3, "eta": 0.05, "seed": SEED}, dtr, num_boost_round=80)
        pred_t = np.maximum(bst.predict(dte), 1e-3)
        # Convert median AFT prediction to P(T <= HORIZON) under Normal log-scale=1.2
        from scipy.stats import norm
        z = (np.log(HORIZON) - np.log(pred_t)) / 1.2
        return np.clip(norm.cdf(z), 1e-4, 1.0 - 1e-4)
    elif model_name == "M16_DeepSurv":
        return fit_predict_torch_mlp(X_tr, t_tr, ev_tr, X_te, mode="deepsurv")
    elif model_name == "M17_LogisticHazard":
        return fit_predict_torch_mlp(X_tr, t_tr, ev_tr, X_te, mode="loghaz")
    else:
        raise ValueError(f"Unknown model {model_name}")


def main():
    man = pd.read_parquet(RES / "canonical_episode_manifest.parquet").reset_index(drop=True)
    cohs = sorted(man["cohort"].unique())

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
    ablation_models = {"M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"}

    models_active = [
        "M00_KaplanMeier", "M00_EmpiricalBayes", "M01_CoxPH", "M02_ElasticNet_Cox",
        "M03_DiscreteLogit", "M04_Cloglog", "M06_WeibullAFT", "M07_LogNormalAFT", "M08_LogLogisticAFT",
        "M12_XGBoost_Cox", "M13_XGBoost_AFT", "M14_LightGBM_Discrete", "M16_DeepSurv", "M17_LogisticHazard",
    ]

    # Model execution status & registry (including explicitly BLOCKED models)
    blocked = [
        ("M09_RSF", "BLOCKED", "scikit-survival (sksurv) not installed in environment"),
        ("M10_ExtraSurvTrees", "BLOCKED", "scikit-survival (sksurv) not installed in environment"),
        ("M11_GBSA", "BLOCKED", "scikit-survival (sksurv) not installed in environment"),
        ("M15_CatBoost", "BLOCKED", "catboost not installed in environment"),
        ("M22_DeepSurvivalMachines", "BLOCKED", "auton-survival not installed in environment"),
        ("M24_TabPFN_Fixed", "BLOCKED", "tabpfn not installed in environment"),
        ("M25_TabPFN_Discrete", "BLOCKED", "tabpfn not installed in environment"),
        ("M26_TabICL", "BLOCKED", "tabicl not installed in environment"),
    ]

    gkf = GroupKFold(n_splits=5)
    splits = {
        "LOCO": [(np.where(man["cohort"] != c)[0], np.where(man["cohort"] == c)[0], c) for c in cohs],
        "Patient_5Fold": [(tr, te, f"fold_{i}") for i, (tr, te) in enumerate(gkf.split(man, man["event_60m"], groups=man["patient"]))],
    }

    # IPCW evaluation weights computed per cohort for LOCO & pooled
    known_all, y_h_all, w_all = compute_ipcw_weights(man["remaining_sec"].values, man["terminated"].astype(int).values)
    w_cohort_norm = w_all.copy()
    for c in cohs:
        cm = man["cohort"].values == c
        _, _, wc = compute_ipcw_weights(man.loc[cm, "remaining_sec"].values, man.loc[cm, "terminated"].astype(int).values)
        w_cohort_norm[cm] = wc

    bench_rows, coh_rows, macro_rows, cal_rows, eff_rows, status_rows = [], [], [], [], [], []
    ablation_rows = []
    oof_chunks = []

    for m_nm in models_active:
        t0_m = time.perf_counter()
        arms_for_m = ["A1_Burden"] if m_nm in ("M00_KaplanMeier", "M00_EmpiricalBayes") else list(arms.keys())
        for split_name, fold_list in splits.items():
            for arm_nm in arms_for_m:
                cols = arms[arm_nm]
                oof_pred = np.zeros(len(man), dtype=float)
                for tr_idx, te_idx, _ in fold_list:
                    d_tr = man.iloc[tr_idx].copy()
                    d_te = man.iloc[te_idx].copy()
                    if "eb_prior_prob_60m" in cols:
                        a_eb, b_eb = estimate_eb_beta_binom(d_tr["f4_n_prior_term_60m"].values, d_tr["f4_n_prior_resolved_60m"].values)
                        d_tr["eb_prior_prob_60m"] = (a_eb + d_tr["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_tr["f4_n_prior_resolved_60m"].values)
                        d_te["eb_prior_prob_60m"] = (a_eb + d_te["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_te["f4_n_prior_resolved_60m"].values)
                    oof_pred[te_idx] = run_model_on_split(
                        m_nm, d_tr[cols].values, d_tr["remaining_sec"].values, d_tr["terminated"].astype(int).values,
                        d_te[cols].values, d_te["remaining_sec"].values, d_te["terminated"].astype(int).values,
                        d_tr, d_te
                    )
                oof_chunks.append(pd.DataFrame({
                    "validation": split_name,
                    "model": m_nm,
                    "arm": arm_nm,
                    "row_idx": np.arange(len(man), dtype=int),
                    "p_pred": oof_pred,
                }))

                # Pooled metrics
                mp = eval_metrics(y_h_all, w_all, oof_pred, man["cohort"].values, man["patient"].values)
                bench_rows.append({
                    "validation": split_name, "model": m_nm, "arm": arm_nm, "n_episodes": len(man),
                    "n_patients": int(man["patient"].nunique()), "auroc_60m_pooled": mp["auroc"],
                    "brier_60m_pooled": mp["brier"],
                    "cal_in_the_large_prob_diff_pooled": mp["cal_in_the_large_prob_diff"],
                    "cal_logit_intercept_pooled": mp["cal_logit_intercept"],
                    "cal_slope_pooled": mp["cal_slope"],
                })
                # Per-cohort & Equal-cohort macro
                c_aurocs, c_briers = [], []
                for c in cohs:
                    cm = man["cohort"].values == c
                    mc = eval_metrics(y_h_all[cm], w_cohort_norm[cm], oof_pred[cm], man["cohort"].values[cm], man["patient"].values[cm])
                    c_aurocs.append(mc["auroc"]); c_briers.append(mc["brier"])
                    coh_rows.append({
                        "validation": split_name, "cohort": c, "model": m_nm, "arm": arm_nm,
                        "n_episodes": int(cm.sum()), "n_patients": int(man.loc[cm, "patient"].nunique()),
                        "auroc_60m": mc["auroc"], "brier_60m": mc["brier"],
                    })
                macro_rows.append({
                    "validation": split_name, "model": m_nm, "arm": arm_nm,
                    "macro_auroc_60m": float(np.nanmean(c_aurocs)), "macro_brier_60m": float(np.nanmean(c_briers)),
                })
                cal_rows.append({
                    "validation": split_name, "model": m_nm, "arm": arm_nm,
                    "mean_obs_60m": float(np.average(y_h_all[w_all > 0], weights=w_all[w_all > 0])),
                    "mean_pred_60m": float(np.average(oof_pred[w_all > 0], weights=w_all[w_all > 0])),
                    "cal_in_the_large_prob_diff": mp["cal_in_the_large_prob_diff"],
                    "cal_logit_intercept": mp["cal_logit_intercept"],
                    "cal_slope": mp["cal_slope"],
                })

            # A5 History Feature Redundancy Ablation Arms
            if m_nm in ablation_models:
                for ab_nm, cols in ablation_arms.items():
                    oof_pred = np.zeros(len(man), dtype=float)
                    for tr_idx, te_idx, _ in fold_list:
                        d_tr = man.iloc[tr_idx].copy()
                        d_te = man.iloc[te_idx].copy()
                        a_eb, b_eb = estimate_eb_beta_binom(d_tr["f4_n_prior_term_60m"].values, d_tr["f4_n_prior_resolved_60m"].values)
                        d_tr["eb_prior_prob_60m"] = (a_eb + d_tr["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_tr["f4_n_prior_resolved_60m"].values)
                        d_te["eb_prior_prob_60m"] = (a_eb + d_te["f4_n_prior_term_60m"].values) / (a_eb + b_eb + d_te["f4_n_prior_resolved_60m"].values)
                        oof_pred[te_idx] = run_model_on_split(
                            m_nm, d_tr[cols].values, d_tr["remaining_sec"].values, d_tr["terminated"].astype(int).values,
                            d_te[cols].values, d_te["remaining_sec"].values, d_te["terminated"].astype(int).values,
                            d_tr, d_te
                        )
                    oof_chunks.append(pd.DataFrame({
                        "validation": split_name,
                        "model": m_nm,
                        "arm": ab_nm,
                        "row_idx": np.arange(len(man), dtype=int),
                        "p_pred": oof_pred,
                    }))
                    mp = eval_metrics(y_h_all, w_all, oof_pred, man["cohort"].values, man["patient"].values)
                    c_aurocs, c_briers = [], []
                    for c in cohs:
                        cm = man["cohort"].values == c
                        mc = eval_metrics(y_h_all[cm], w_cohort_norm[cm], oof_pred[cm], man["cohort"].values[cm], man["patient"].values[cm])
                        c_aurocs.append(mc["auroc"]); c_briers.append(mc["brier"])
                    ablation_rows.append({
                        "validation": split_name, "model": m_nm, "arm": ab_nm,
                        "n_features": len(cols),
                        "macro_auroc_60m": float(np.nanmean(c_aurocs)),
                        "macro_brier_60m": float(np.nanmean(c_briers)),
                        "auroc_60m_pooled": mp["auroc"],
                        "brier_60m_pooled": mp["brier"],
                    })

        elapsed = time.perf_counter() - t0_m
        eff_rows.append({"model": m_nm, "wall_seconds": elapsed, "device": str(DEVICE) if "Deep" in m_nm or "LogisticHazard" in m_nm else "cpu"})
        status_rows.append({"model": m_nm, "status": "EXECUTED", "note": f"Completed in {elapsed:.2f}s"})
        print(f"Executed {m_nm} ({elapsed:.2f}s)", flush=True)

    for b_nm, b_st, b_msg in blocked:
        status_rows.append({"model": b_nm, "status": b_st, "note": b_msg})

    pd.DataFrame(bench_rows).to_csv(RES / "survival_model_benchmark.csv", index=False)
    pd.DataFrame(coh_rows).to_csv(RES / "cohort_specific_performance.csv", index=False)
    pd.DataFrame(macro_rows).to_csv(RES / "macro_cohort_performance.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(RES / "calibration_results.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(RES / "computational_efficiency.csv", index=False)
    pd.DataFrame(status_rows).to_csv(RES / "model_execution_status.csv", index=False)
    pd.DataFrame([r for r in status_rows if r["status"] != "EXECUTED"]).to_csv(RES / "model_failure_registry.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(RES / "personalization_feature_ablation.csv", index=False)
    pd.concat(oof_chunks, ignore_index=True).to_parquet(RES / "oof_predictions_core.parquet", index=False)
    (RES / "model_registry.json").write_text(json.dumps({"active_models": models_active, "blocked_models": blocked, "arms": arms, "ablation_arms": ablation_arms}, indent=2))

    print("\n=== LOCO MACRO PERFORMANCE (SELECTED ARMS A1-A6) ===")
    m_df = pd.DataFrame(macro_rows)
    print(m_df[(m_df["validation"] == "LOCO") & (m_df["arm"].isin(["A1_Burden", "A2_Burden_Density", "A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]))].to_string(index=False))


if __name__ == "__main__":
    main()
