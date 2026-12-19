#!/home/mithunmanivannan/.venv/bin/python3
"""
Shared modeling, Empirical Bayes prior, IPCW metric, calibration, C-index/IBS,
and patient-clustered bootstrap utilities for the Four-Cohort AF Termination Extension.
"""
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    import xgboost as xgb
except ImportError:
    xgb = None
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
from lifelines.utils import concordance_index
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

warnings.filterwarnings("ignore")

HORIZON = 3600.0
BINS = np.arange(0.0, HORIZON + 300.0, 300.0)  # 12 bins of 5 min
EVAL_HORIZONS = [300.0, 900.0, 1800.0, 3600.0]

LOCKED_ARMS = {
    "A1_Burden": ["w6h_burden", "w6h_zero"],
    "A2_Burden_Density": ["w6h_burden", "w6h_zero", "w6h_density_fill"],
    "A3_ConvHistory": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"],
    "A4_ConvHistory_Density": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "w6h_density_fill"],
    "A5_ConvHistory_Pers": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m"],
    "A6_Pers_Density": ["w6h_burden", "w6h_zero", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af", "f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m", "w6h_density_fill"],
}

FEATURE_FAMILIES = {
    "B": ["w6h_burden", "w6h_zero"],
    "C": ["w6h_log_runs"],
    "R": ["w6h_log_recency"],
    "D": ["log_exact_last_dur", "has_prior_af"],
    "L": ["w6h_longest_share_fill"],
    "T": ["f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m", "eb_prior_prob_60m"],
    "F": ["w6h_density_fill"],
}
FAMILY_ORDER = ["B", "C", "R", "D", "L", "T", "F"]


def estimate_eb_beta_binom(s_arr: np.ndarray, n_arr: np.ndarray):
    mask = n_arr > 0
    if mask.sum() < 5:
        p0 = float(np.mean(s_arr[mask] / n_arr[mask])) if mask.any() else 0.5
        p0 = float(np.clip(p0, 0.05, 0.95))
        return 2.0 * p0, 2.0 * (1.0 - p0)
    rates = s_arr[mask] / n_arr[mask]
    m = float(np.clip(np.mean(rates), 0.05, 0.95))
    v = float(np.var(rates, ddof=1))
    if v <= 1e-4 or v >= m * (1.0 - m):
        return 2.0 * m, 2.0 * (1.0 - m)
    conc = max(0.5, min(20.0, m * (1.0 - m) / v - 1.0))
    return conc * m, conc * (1.0 - m)


def add_eb_prior_column(df_tr: pd.DataFrame, df_te: pd.DataFrame | None = None):
    """Fit Empirical Bayes Beta-Binomial prior strictly on df_tr and return transformed copies."""
    a0, b0 = estimate_eb_beta_binom(
        df_tr["f4_n_prior_term_60m"].to_numpy(dtype=float),
        df_tr["f4_n_prior_resolved_60m"].to_numpy(dtype=float),
    )
    out_tr = df_tr.copy()
    out_tr["eb_prior_prob_60m"] = np.clip(
        (a0 + out_tr["f4_n_prior_term_60m"].to_numpy(dtype=float))
        / (a0 + b0 + out_tr["f4_n_prior_resolved_60m"].to_numpy(dtype=float)),
        1e-4, 1.0 - 1e-4,
    )
    if df_te is None:
        return out_tr, None, (a0, b0)
    out_te = df_te.copy()
    out_te["eb_prior_prob_60m"] = np.clip(
        (a0 + out_te["f4_n_prior_term_60m"].to_numpy(dtype=float))
        / (a0 + b0 + out_te["f4_n_prior_resolved_60m"].to_numpy(dtype=float)),
        1e-4, 1.0 - 1e-4,
    )
    return out_tr, out_te, (a0, b0)


_IPCW_CACHE = {}


def compute_ipcw_weights(t_sec: np.ndarray, ev: np.ndarray, horizon: float = HORIZON):
    t_arr = np.asarray(t_sec, dtype=float)
    e_arr = np.asarray(ev, dtype=int)
    key = (t_arr.tobytes(), e_arr.tobytes(), float(horizon))
    cached = _IPCW_CACHE.get(key)
    if cached is not None:
        return cached
    cens_ev = (1 - e_arr).astype(int)
    known = ((e_arr == 1) & (t_arr <= horizon)) | (t_arr >= horizon - 1e-6)
    y_h = ((e_arr == 1) & (t_arr <= horizon)).astype(float)
    if np.sum(cens_ev) == 0:
        w = np.where(known, 1.0, 0.0)
        res = (known, y_h, w)
        if len(_IPCW_CACHE) < 512:
            _IPCW_CACHE[key] = res
        return res
    kmc = KaplanMeierFitter().fit(np.minimum(t_arr, horizon), event_observed=cens_ev)
    t_evals = np.where((e_arr == 1) & (t_arr <= horizon), np.minimum(t_arr, horizon), horizon)
    w = np.zeros(len(t_arr), dtype=float)
    if np.any(known):
        uniq_t, inv = np.unique(t_evals[known], return_inverse=True)
        g_vals = np.maximum(0.05, np.asarray(kmc.survival_function_at_times(uniq_t).to_numpy(), dtype=float))
        w[known] = 1.0 / g_vals[inv]
    res = (known, y_h, w)
    if len(_IPCW_CACHE) < 512:
        _IPCW_CACHE[key] = res
    return res


def fast_weighted_auroc_brier(y_c: np.ndarray, w_c: np.ndarray, p_c: np.ndarray):
    if len(y_c) < 5:
        return np.nan, np.nan
    pos_mask = y_c > 0.5
    tot_pos = float(np.sum(w_c[pos_mask]))
    tot_neg = float(np.sum(w_c[~pos_mask]))
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return np.nan, np.nan
    brier = float(np.average((y_c - p_c) ** 2, weights=w_c))
    order = np.argsort(-p_c, kind="mergesort")
    p_s = p_c[order]
    wp = np.where(y_c[order] > 0.5, w_c[order], 0.0)
    wn = np.where(y_c[order] <= 0.5, w_c[order], 0.0)
    tie_ends = np.r_[np.flatnonzero(np.diff(p_s) != 0), len(p_s) - 1]
    tp_cum = np.cumsum(wp)[tie_ends]
    fp_cum = np.cumsum(wn)[tie_ends]
    auc = float(np.trapezoid(np.r_[0.0, tp_cum], np.r_[0.0, fp_cum]) / (tot_pos * tot_neg))
    return auc, brier


def eval_cal_full(y_h: np.ndarray, w_ipcw: np.ndarray, p_pred: np.ndarray):
    mask = w_ipcw > 0
    if mask.sum() < 5 or len(np.unique(y_h[mask])) < 2:
        return {
            "mean_obs_60m": np.nan,
            "mean_pred_60m": np.nan,
            "cal_in_the_large_prob_diff": np.nan,
            "cal_logit_intercept": np.nan,
            "cal_slope": np.nan,
            "ece_10bin": np.nan,
        }
    y_c = y_h[mask]
    w_c = w_ipcw[mask]
    p_c = np.clip(p_pred[mask], 1e-4, 1.0 - 1e-4)
    mean_obs = float(np.average(y_c, weights=w_c))
    mean_pred = float(np.average(p_c, weights=w_c))
    cal_prob_diff = float(mean_obs - mean_pred)
    logit_p = np.log(p_c / (1.0 - p_c))
    try:
        glm_int = sm.GLM(y_c, np.ones((len(y_c), 1), dtype=float), family=sm.families.Binomial(), freq_weights=w_c, offset=logit_p).fit()
        cal_logit_int = float(glm_int.params[0])
    except Exception:
        cal_logit_int = np.nan
    try:
        glm = sm.GLM(y_c, sm.add_constant(logit_p), family=sm.families.Binomial(), freq_weights=w_c).fit()
        cal_slope = float(glm.params[1])
    except Exception:
        cal_slope = np.nan
    # Weighted 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    tot_w = float(np.sum(w_c))
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p_c >= b0) & (p_c < b1 if b1 < 1.0 else p_c <= b1)
        if np.any(m):
            wb = float(np.sum(w_c[m]))
            ece += (wb / tot_w) * abs(float(np.average(y_c[m], weights=w_c[m])) - float(np.average(p_c[m], weights=w_c[m])))
    return {
        "mean_obs_60m": mean_obs,
        "mean_pred_60m": mean_pred,
        "cal_in_the_large_prob_diff": cal_prob_diff,
        "cal_logit_intercept": cal_logit_int,
        "cal_slope": cal_slope,
        "ece_10bin": float(ece),
    }


def compute_harrell_c_and_ibs(t_sec: np.ndarray, ev: np.ndarray, surv_curves: np.ndarray, eval_times: list[float] | None = None):
    """Compute Harrell C-index using 60m predicted event prob and IPCW Integrated Brier Score across bin times."""
    p60 = np.clip(1.0 - surv_curves[:, -1], 1e-6, 1.0 - 1e-6)
    try:
        c_idx = float(concordance_index(np.maximum(t_sec, 1e-3), -p60, ev.astype(int)))
    except Exception:
        c_idx = np.nan
    if eval_times is None:
        eval_times = np.linspace(300.0, HORIZON, surv_curves.shape[1])
    briers = []
    for k, h in enumerate(eval_times):
        _, yh, w = compute_ipcw_weights(t_sec, ev, horizon=float(h))
        m = w > 0
        if m.sum() >= 5 and len(np.unique(yh[m])) >= 2:
            pk = np.clip(1.0 - surv_curves[:, k], 1e-4, 1.0 - 1e-4)
            briers.append(float(np.average((yh[m] - pk[m]) ** 2, weights=w[m])))
    ibs = float(np.mean(briers)) if briers else np.nan
    return c_idx, ibs


def build_person_period(t_sec: np.ndarray, ev: np.ndarray, X: np.ndarray, bins: np.ndarray = BINS):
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
                rows_x.append(X[i]); rows_t.append(b / n_bins); rows_y.append(1); rows_id.append(i)
                break
            elif evi == 0 and ti < b1:
                break
            else:
                rows_x.append(X[i]); rows_t.append(b / n_bins); rows_y.append(0); rows_id.append(i)
                if ti <= b1:
                    break
    return (
        np.asarray(rows_x, dtype=float),
        np.asarray(rows_t, dtype=float),
        np.asarray(rows_y, dtype=int),
        np.asarray(rows_id, dtype=int),
    )


def fit_model_state(
    model_name: str,
    df_tr: pd.DataFrame,
    cols: list[str],
    seed: int = 2026,
    device: str = "cuda",
    horizon: float = HORIZON,
):
    """Fit preprocessor, Empirical Bayes prior, and model strictly on df_tr; returns reusable state dict."""
    tr_eb, _, eb_params = add_eb_prior_column(df_tr)
    X_tr_raw = tr_eb[cols].to_numpy(dtype=float) if len(cols) > 0 else np.zeros((len(tr_eb), 0))
    t_tr = np.maximum(tr_eb["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev_tr = tr_eb["terminated"].to_numpy(dtype=int)

    if len(cols) > 0:
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(X_tr_raw))
    else:
        imp, sc = None, None
        X_tr = np.zeros((len(tr_eb), 0), dtype=float)

    n_bins = int(round(horizon / 300.0)) if horizon >= 300.0 else 12
    bins = np.linspace(0.0, horizon, n_bins + 1)
    state = {
        "model_name": model_name,
        "cols": list(cols),
        "eb_params": eb_params,
        "imp": imp,
        "sc": sc,
        "bins": bins,
        "horizon": float(horizon),
        "seed": int(seed),
    }

    if model_name == "M00_KaplanMeier":
        km = KaplanMeierFitter().fit(t_tr, event_observed=ev_tr)
        state["km_vals"] = np.array([float(km.predict(t)) for t in bins[1:]], dtype=float)
        return state

    if model_name == "M00_EmpiricalBayes":
        return state

    fnames = [f"x{i}" for i in range(X_tr.shape[1])]
    if model_name in ("M01_CoxPH", "M02_ElasticNet_Cox", "M06_WeibullAFT"):
        kept_idx = [j for j in range(X_tr.shape[1]) if np.std(X_tr[:, j]) > 1e-8]
        if len(kept_idx) == 0:
            km = KaplanMeierFitter().fit(t_tr, event_observed=ev_tr)
            state["fallback_km"] = np.array([float(km.predict(t)) for t in bins[1:]], dtype=float)
            return state
        kept_fnames = [f"x{j}" for j in kept_idx]
        fdf = pd.DataFrame(X_tr[:, kept_idx], columns=kept_fnames)
        fdf["T"] = t_tr
        fdf["E"] = ev_tr
        if model_name in ("M01_CoxPH", "M02_ElasticNet_Cox"):
            l1 = 0.0 if model_name == "M01_CoxPH" else 0.5
            pen = 1e-4 if model_name == "M01_CoxPH" else 0.05
            cph = None
            for p_try in ([pen, 1e-2, 1e-1] if pen < 1e-2 else [pen, 0.2]):
                try:
                    cph = CoxPHFitter(penalizer=p_try, l1_ratio=l1).fit(fdf, "T", "E")
                    break
                except Exception:
                    continue
            if cph is None:
                cph = CoxPHFitter(penalizer=0.5, l1_ratio=0.0).fit(fdf, "T", "E")
            state["model"] = cph
        else:
            aft = None
            for p_try in [1e-3, 1e-2, 1e-1, 0.5]:
                try:
                    aft = WeibullAFTFitter(penalizer=p_try).fit(fdf, "T", "E")
                    break
                except Exception:
                    continue
            state["model"] = aft
        state["kept_idx"] = kept_idx
        state["fnames"] = kept_fnames
        return state

    if model_name in ("M03_DiscreteLogit", "M03_RegDiscreteLogit", "M04_Cloglog", "M14_LightGBM_Discrete"):
        Xp, tp, yp, _ = build_person_period(t_tr, ev_tr, X_tr, bins)
        Z_tr = np.column_stack([Xp, tp, tp ** 2])
        if model_name == "M14_LightGBM_Discrete":
            clf = lgb.LGBMClassifier(
                n_estimators=80, max_depth=3, num_leaves=7, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1,
            )
            clf.fit(Z_tr, yp)
            state["model"] = clf
        elif model_name == "M03_RegDiscreteLogit":
            clf = LogisticRegression(C=10.0, penalty="l2", solver="lbfgs", max_iter=500, random_state=seed)
            clf.fit(Z_tr, yp)
            state["model"] = clf
        else:
            fam = sm.families.Binomial(
                link=sm.families.links.Logit() if model_name == "M03_DiscreteLogit" else sm.families.links.CLogLog()
            )
            fit = sm.GLM(yp, sm.add_constant(Z_tr, has_constant="add"), family=fam).fit(maxiter=100)
            state["model"] = fit
        return state

    if model_name == "M12_XGBoost_Cox":
        y_xgb = np.where(ev_tr == 1, t_tr, -t_tr)
        dtr = xgb.DMatrix(X_tr, label=y_xgb)
        bst = xgb.train(
            {"objective": "survival:cox", "max_depth": 3, "eta": 0.05, "subsample": 0.8, "seed": seed, "nthread": 1},
            dtr, num_boost_round=80,
        )
        r_tr = np.log(np.maximum(bst.predict(dtr), 1e-6))
        order = np.argsort(t_tr)
        t_s, ev_s, exp_r = t_tr[order], ev_tr[order], np.exp(np.clip(r_tr[order], -10, 10))
        cum_h0_bins = []
        for b1 in bins[1:]:
            ch = sum(1.0 / max(1e-6, np.sum(exp_r[i:])) for i in range(len(t_s)) if ev_s[i] == 1 and t_s[i] <= b1)
            cum_h0_bins.append(ch)
        state["model"] = bst
        state["cum_h0_bins"] = np.array(cum_h0_bins, dtype=float)
        return state

    if model_name in ("M16_DeepSurv", "M17_LogisticHazard"):
        dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        torch.manual_seed(seed)
        in_dim = X_tr.shape[1]
        if model_name == "M16_DeepSurv":
            model = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            xt = torch.tensor(X_tr, dtype=torch.float32, device=dev)
            order = np.argsort(-t_tr)
            xt_o = xt[order]
            ev_o = torch.tensor(ev_tr[order], dtype=torch.float32, device=dev)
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
            order_asc = np.argsort(t_tr)
            t_s, ev_s, exp_r = t_tr[order_asc], ev_tr[order_asc], np.exp(np.clip(r_tr[order_asc], -10, 10))
            cum_h0_bins = [
                sum(1.0 / max(1e-6, np.sum(exp_r[i:])) for i in range(len(t_s)) if ev_s[i] == 1 and t_s[i] <= b1)
                for b1 in bins[1:]
            ]
            state["model"] = model
            state["device"] = str(dev)
            state["cum_h0_bins"] = np.array(cum_h0_bins, dtype=float)
            return state
        else:
            Xp, tp, yp, _ = build_person_period(t_tr, ev_tr, X_tr, bins)
            Z_tr = torch.tensor(np.column_stack([Xp, tp]), dtype=torch.float32, device=dev)
            Y_tr = torch.tensor(yp, dtype=torch.float32, device=dev)
            model = nn.Sequential(nn.Linear(in_dim + 1, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            loss_fn = nn.BCEWithLogitsLoss()
            model.train()
            for _ in range(100):
                opt.zero_grad()
                loss = loss_fn(model(Z_tr).squeeze(-1), Y_tr)
                loss.backward()
                opt.step()
            model.eval()
            state["model"] = model
            state["device"] = str(dev)
            return state

    raise ValueError(f"Unknown model {model_name}")


def predict_model_state(state: dict, df_te: pd.DataFrame):
    """Return (p_horizon, surv_curves [n x n_bins]) using strictly training-fitted state."""
    a0, b0 = state["eb_params"]
    te_eb = df_te.copy()
    te_eb["eb_prior_prob_60m"] = np.clip(
        (a0 + te_eb["f4_n_prior_term_60m"].to_numpy(dtype=float))
        / (a0 + b0 + te_eb["f4_n_prior_resolved_60m"].to_numpy(dtype=float)),
        1e-4, 1.0 - 1e-4,
    )
    cols = state["cols"]
    bins = state["bins"]
    n_bins = len(bins) - 1
    n_te = len(te_eb)

    if len(cols) > 0:
        X_te = state["sc"].transform(state["imp"].transform(te_eb[cols].to_numpy(dtype=float)))
    else:
        X_te = np.zeros((n_te, 0), dtype=float)

    mname = state["model_name"]
    if mname == "M00_KaplanMeier":
        surv = np.tile(np.clip(state["km_vals"], 1e-4, 1.0 - 1e-4), (n_te, 1))
        return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), surv

    if mname == "M00_EmpiricalBayes":
        p = te_eb["eb_prior_prob_60m"].to_numpy(dtype=float)
        surv = np.tile((1.0 - p)[:, None], (1, n_bins))
        return p, surv

    if mname in ("M01_CoxPH", "M02_ElasticNet_Cox", "M06_WeibullAFT"):
        if "fallback_km" in state:
            surv = np.tile(np.clip(state["fallback_km"], 1e-4, 1.0 - 1e-4), (n_te, 1))
            return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), surv
        X_sub = X_te[:, state["kept_idx"]]
        sf = state["model"].predict_survival_function(pd.DataFrame(X_sub, columns=state["fnames"]), times=bins[1:])
        surv = np.clip(sf.to_numpy().T, 1e-4, 1.0 - 1e-4)
        return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), surv

    if mname in ("M03_DiscreteLogit", "M03_RegDiscreteLogit", "M04_Cloglog", "M14_LightGBM_Discrete"):
        surv = np.ones((n_te, n_bins), dtype=float)
        cur = np.ones(n_te, dtype=float)
        for b in range(n_bins):
            tb = np.full(n_te, b / n_bins)
            Z_te = np.column_stack([X_te, tb, tb ** 2])
            if mname == "M14_LightGBM_Discrete":
                h = state["model"].predict_proba(Z_te)[:, 1]
            elif mname == "M03_RegDiscreteLogit":
                h = state["model"].predict_proba(Z_te)[:, 1]
            else:
                h = state["model"].predict(sm.add_constant(Z_te, has_constant="add"))
            cur = cur * (1.0 - np.clip(h, 1e-6, 1.0 - 1e-6))
            surv[:, b] = cur
        return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), np.clip(surv, 1e-4, 1.0 - 1e-4)

    if mname == "M12_XGBoost_Cox":
        dte = xgb.DMatrix(X_te)
        r_te = np.log(np.maximum(state["model"].predict(dte), 1e-6))
        exp_r = np.exp(np.clip(r_te, -10, 10))[:, None]
        surv = np.exp(-exp_r * state["cum_h0_bins"][None, :])
        return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), np.clip(surv, 1e-4, 1.0 - 1e-4)

    if mname == "M16_DeepSurv":
        dev = torch.device(state["device"])
        with torch.no_grad():
            r_te = state["model"](torch.tensor(X_te, dtype=torch.float32, device=dev)).squeeze(-1).cpu().numpy()
        exp_r = np.exp(np.clip(r_te, -10, 10))[:, None]
        surv = np.exp(-exp_r * state["cum_h0_bins"][None, :])
        return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), np.clip(surv, 1e-4, 1.0 - 1e-4)

    if mname == "M17_LogisticHazard":
        dev = torch.device(state["device"])
        surv = np.ones((n_te, n_bins), dtype=float)
        cur = np.ones(n_te, dtype=float)
        with torch.no_grad():
            for b in range(n_bins):
                tb = np.full((n_te, 1), b / n_bins, dtype=np.float32)
                Z_te = torch.tensor(np.hstack([X_te, tb]), dtype=torch.float32, device=dev)
                h = torch.sigmoid(state["model"](Z_te).squeeze(-1)).cpu().numpy()
                cur = cur * (1.0 - np.clip(h, 1e-6, 1.0 - 1e-6))
                surv[:, b] = cur
        return np.clip(1.0 - surv[:, -1], 1e-4, 1.0 - 1e-4), np.clip(surv, 1e-4, 1.0 - 1e-4)

    raise ValueError(f"Unknown model {mname}")


def patient_bootstrap_ci(
    patients: np.ndarray,
    y_h: np.ndarray,
    w_ipcw: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 2026,
):
    """Patient-clustered bootstrap for single model metrics and optional paired delta (p_b - p_a)."""
    valid = w_ipcw > 0
    pts_all = patients[valid]
    y_v, w_v, pa_v = y_h[valid], w_ipcw[valid], np.clip(p_a[valid], 1e-4, 1.0 - 1e-4)
    pb_v = np.clip(p_b[valid], 1e-4, 1.0 - 1e-4) if p_b is not None else None

    uniq_pts = np.unique(pts_all)
    pt_idx = [np.flatnonzero(pts_all == u) for u in uniq_pts]
    n_pts = len(uniq_pts)

    auc_a0, bri_a0 = fast_weighted_auroc_brier(y_v, w_v, pa_v)
    cal0 = eval_cal_full(y_v, w_v, pa_v)
    if pb_v is not None:
        auc_b0, bri_b0 = fast_weighted_auroc_brier(y_v, w_v, pb_v)
        d_auc0 = auc_b0 - auc_a0
        d_bri0 = bri_b0 - bri_a0
    else:
        auc_b0 = bri_b0 = d_auc0 = d_bri0 = np.nan

    rng = np.random.default_rng(seed)
    boot_auc_a, boot_bri_a = [], []
    boot_d_auc, boot_d_bri = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, n_pts, size=n_pts)
        idx = np.concatenate([pt_idx[j] for j in draw])
        yb, wb = y_v[idx], w_v[idx]
        aa, ba = fast_weighted_auroc_brier(yb, wb, pa_v[idx])
        if np.isfinite(aa):
            boot_auc_a.append(aa)
            boot_bri_a.append(ba)
            if pb_v is not None:
                ab, bb = fast_weighted_auroc_brier(yb, wb, pb_v[idx])
                if np.isfinite(ab):
                    boot_d_auc.append(ab - aa)
                    boot_d_bri.append(bb - ba)

    res = {
        "auroc": auc_a0,
        "auroc_ci_lo": float(np.percentile(boot_auc_a, 2.5)) if boot_auc_a else np.nan,
        "auroc_ci_hi": float(np.percentile(boot_auc_a, 97.5)) if boot_auc_a else np.nan,
        "brier": bri_a0,
        "brier_ci_lo": float(np.percentile(boot_bri_a, 2.5)) if boot_bri_a else np.nan,
        "brier_ci_hi": float(np.percentile(boot_bri_a, 97.5)) if boot_bri_a else np.nan,
        "n_valid_boot": len(boot_auc_a),
        **cal0,
    }
    if pb_v is not None:
        res.update({
            "auroc_b": auc_b0,
            "brier_b": bri_b0,
            "delta_auroc": d_auc0,
            "delta_auroc_ci_lo": float(np.percentile(boot_d_auc, 2.5)) if boot_d_auc else np.nan,
            "delta_auroc_ci_hi": float(np.percentile(boot_d_auc, 97.5)) if boot_d_auc else np.nan,
            "delta_brier": d_bri0,
            "delta_brier_ci_lo": float(np.percentile(boot_d_bri, 2.5)) if boot_d_bri else np.nan,
            "delta_brier_ci_hi": float(np.percentile(boot_d_bri, 97.5)) if boot_d_bri else np.nan,
            "p_boot_delta_auroc_gt0": float(np.mean(np.array(boot_d_auc) > 0.0)) if boot_d_auc else np.nan,
        })
    return res
