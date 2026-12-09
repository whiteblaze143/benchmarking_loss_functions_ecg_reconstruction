#!/home/mithunmanivannan/.venv/bin/python3
"""
DYNAMIC-PERSIST-AF: Recency-Weighted Bayesian Gamma-Frailty Survival (Arms A-G).
Tests whether discounting historical AF episode likelihoods by episode age improves
probabilistic termination prediction over static Bayesian frailty, and whether
AF density provides conditional/incremental value after dynamic adaptation.

Outputs in experiments/dynamic_persist_af/:
  - dynamic_persist_af_metrics.csv
  - dynamic_persist_af_contrasts.csv
  - dynamic_persist_af_cohort_metrics.csv
  - dynamic_persist_af_halflife_sweep.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy import optimize, special
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
OUT_DIR = ROOT / "experiments/dynamic_persist_af"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")

CONV_COLS = iso_mod.CONV_COLS
SEED = 2027
N_BOOT = 1000
HALFLIFE_GRID_H = [1.0, 3.0, 6.0, 12.0, 24.0, 48.0, np.inf]


def compute_ipcw_split(rem_sec: np.ndarray, terminated: np.ndarray, horizon: float = 3600.0):
    t = np.minimum(rem_sec, horizon)
    e = terminated.astype(bool)
    c_ev = (~e) & (rem_sec < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (rem_sec <= horizon)).astype(float)
    w = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t[i] if y[i] == 1 else horizon)), 0.05) for i in range(len(t))])
    if (w > 0).sum() > 0:
        w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
    return y, w


def ipcw_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    return float(np.average((y[m] - p[m]) ** 2, weights=w[m]))


def weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    if len(np.unique(y[m])) < 2:
        return np.nan
    return float(roc_auc_score(y[m], p[m], sample_weight=w[m]))


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    m = w > 0
    p_c = np.clip(p[m], 1e-5, 1.0 - 1e-5)
    logit_p = np.log(p_c / (1.0 - p_c))
    try:
        lr_s = LogisticRegression(C=1e6, max_iter=300)
        lr_s.fit(logit_p[:, None], y[m], sample_weight=w[m])
        slope = float(lr_s.coef_[0, 0])
        intercept = float(lr_s.intercept_[0])
        return intercept, slope
    except Exception:
        return np.nan, np.nan


def compute_recency_weighted_frailty(
    df: pd.DataFrame,
    X_all: np.ndarray,
    gamma_hat: np.ndarray,
    beta_hat: np.ndarray,
    a_hat: float,
    halflife_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Recency-weighted Gamma(a + sum w*ev, a + sum w*Lam) using strictly past
    episodes in the same record with offset_sec <= onset_sec.
    w_ik = exp(-(onset_j - offset_k) / tau), tau = halflife / ln(2).
    """
    delta_all, _ = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
    eta = np.clip(X_all @ beta_hat, -15.0, 15.0) if X_all.shape[1] > 0 else np.zeros(len(df))
    Lam_all = np.exp(eta) * (delta_all @ np.exp(np.clip(gamma_hat, -12.0, 8.0)))
    ev_all = df["terminated"].to_numpy(float)

    N_w = np.zeros(len(df), dtype=float)
    Lam_w = np.zeros(len(df), dtype=float)
    tau_sec = (halflife_hours * 3600.0 / np.log(2.0)) if np.isfinite(halflife_hours) else np.inf

    for (_, _), g in df.groupby(["cohort", "record"]):
        gs = g.sort_values("onset_sec")
        idxs = gs.index.to_numpy()
        onsets = gs["onset_sec"].to_numpy(float)
        offsets = gs["offset_sec"].to_numpy(float)
        for j in range(len(idxs)):
            cur_on = onsets[j]
            n_sum, l_sum = 0.0, 0.0
            for k in range(j):
                if offsets[k] <= cur_on + 1e-6:
                    dt = max(0.0, cur_on - offsets[k])
                    w_ik = 1.0 if np.isinf(tau_sec) else float(np.exp(-dt / tau_sec))
                    n_sum += w_ik * ev_all[idxs[k]]
                    l_sum += w_ik * Lam_all[idxs[k]]
            N_w[idxs[j]] = n_sum
            Lam_w[idxs[j]] = l_sum

    z_dyn = (a_hat + N_w) / (a_hat + Lam_w)
    return N_w, Lam_w, z_dyn


def select_dev_halflife(
    df_tr: pd.DataFrame,
    X_tr: np.ndarray,
    g_gf: np.ndarray,
    b_gf: np.ndarray,
    a_gf: float,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    d_1h: np.ndarray,
) -> float:
    """Select halflife via in-sample development-set IPCW Brier (no held-out cohort access)."""
    df_tr_r = df_tr.reset_index(drop=True)
    eta_tr = np.clip(X_tr @ b_gf, -15.0, 15.0)
    Lam_new_tr = np.exp(eta_tr) * float(d_1h @ np.exp(np.clip(g_gf, -12.0, 8.0)))

    best_hl, best_brier = 6.0, np.inf
    for hl in HALFLIFE_GRID_H:
        Nw, Lw, _ = compute_recency_weighted_frailty(df_tr_r, X_tr, g_gf, b_gf, a_gf, hl)
        p_all = 1.0 - ((a_gf + Lw) / (a_gf + Lw + Lam_new_tr)) ** (a_gf + Nw)
        br = ipcw_brier(y_tr, p_all, w_tr)
        if br < best_brier:
            best_brier = br
            best_hl = hl
    return best_hl


def run_split_evaluation(df: pd.DataFrame, split_type: str, splits: list):
    coh_levels = sorted(df["cohort"].unique().tolist())
    d_1h = np.array([max(0.0, min(1.0, gf_mod.BIN_EDGES_H[k + 1]) - gf_mod.BIN_EDGES_H[k]) for k in range(len(gf_mod.BIN_EDGES_H) - 1)])

    arm_names = [
        "ArmA_Ordinary_PE",
        "ArmB_Static_PriorOnly",
        "ArmC_Static_Posterior",
        "ArmD_Dynamic_DevelopmentSelectedHL",
        "ArmD6h_Dynamic_Fixed6h",
        "ArmE_Dynamic_AbsDensity",
        "ArmF_Dynamic_RelDensity",
        "ArmG_Dynamic_DensPropInteract",
    ]
    preds = {a: np.zeros(len(df)) for a in arm_names}
    y_eval, w_eval = np.zeros(len(df)), np.zeros(len(df))
    selected_hls = []

    for tr_idx, te_idx in splits:
        y_tr, w_tr = compute_ipcw_split(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(bool), 3600.0)
        y_te, w_te = compute_ipcw_split(df["remaining_sec"].iloc[te_idx].to_numpy(float), df["terminated"].iloc[te_idx].to_numpy(bool), 3600.0)
        y_eval[te_idx], w_eval[te_idx] = y_te, w_te

        d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(int))
        ev_tr = df["terminated"].iloc[tr_idx].to_numpy(int)
        pt_tr, pt_u = pd.factorize(df["patient"].iloc[tr_idx])

        # Base CONV_COLS preprocessing
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(df[CONV_COLS].iloc[tr_idx]))
        X_te = sc.transform(imp.transform(df[CONV_COLS].iloc[te_idx]))
        X_all = sc.transform(imp.transform(df[CONV_COLS]))

        # Arm A: Ordinary PE
        g_ord, b_ord = iso_mod.fit_ordinary_pe(d_tr, lb_tr, ev_tr, X_tr)
        preds["ArmA_Ordinary_PE"][te_idx] = 1.0 - np.exp(-np.exp(np.clip(X_te @ b_ord, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(g_ord, -12.0, 8.0))))

        # Base Gamma Frailty fit (shared parameters for B, C, D, D6h)
        g_gf, b_gf, a_gf = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))
        Lam_new_te = np.exp(np.clip(X_te @ b_gf, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(g_gf, -12.0, 8.0)))

        # Arm B: Prior-only
        preds["ArmB_Static_PriorOnly"][te_idx] = 1.0 - (a_gf / (a_gf + Lam_new_te)) ** a_gf

        # Arm C: Static posterior
        Np_c, Lp_c, _ = gf_mod.compute_strictly_past_frailty(df, X_all, g_gf, b_gf, a_gf)
        preds["ArmC_Static_Posterior"][te_idx] = 1.0 - ((a_gf + Lp_c[te_idx]) / (a_gf + Lp_c[te_idx] + Lam_new_te)) ** (a_gf + Np_c[te_idx])

        # In-sample development-set half-life selection (no held-out cohort access)
        hl_dev = select_dev_halflife(df.iloc[tr_idx], X_tr, g_gf, b_gf, a_gf, y_tr, w_tr, d_1h)
        selected_hls.append(hl_dev)

        # Arm D (Development-Selected HL) & Arm D6h (Fixed 6h)
        Np_d, Lp_d, z_dyn = compute_recency_weighted_frailty(df, X_all, g_gf, b_gf, a_gf, hl_dev)
        preds["ArmD_Dynamic_DevelopmentSelectedHL"][te_idx] = 1.0 - ((a_gf + Lp_d[te_idx]) / (a_gf + Lp_d[te_idx] + Lam_new_te)) ** (a_gf + Np_d[te_idx])

        Np_6, Lp_6, _ = compute_recency_weighted_frailty(df, X_all, g_gf, b_gf, a_gf, 6.0)
        preds["ArmD6h_Dynamic_Fixed6h"][te_idx] = 1.0 - ((a_gf + Lp_6[te_idx]) / (a_gf + Lp_6[te_idx] + Lam_new_te)) ** (a_gf + Np_6[te_idx])

        # Arm E: D + Absolute Density
        cols_E = CONV_COLS + ["w6h_density_fill"]
        impE, scE = SimpleImputer(strategy="median"), StandardScaler()
        XE_tr = scE.fit_transform(impE.fit_transform(df[cols_E].iloc[tr_idx]))
        XE_te = scE.transform(impE.transform(df[cols_E].iloc[te_idx]))
        XE_all = scE.transform(impE.transform(df[cols_E]))
        gE, bE, aE = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, XE_tr, pt_tr, len(pt_u))
        Np_E, Lp_E, _ = compute_recency_weighted_frailty(df, XE_all, gE, bE, aE, hl_dev)
        Lam_E = np.exp(np.clip(XE_te @ bE, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(gE, -12.0, 8.0)))
        preds["ArmE_Dynamic_AbsDensity"][te_idx] = 1.0 - ((aE + Lp_E[te_idx]) / (aE + Lp_E[te_idx] + Lam_E)) ** (aE + Np_E[te_idx])

        # Arm F: D + Relative Density
        cols_F = CONV_COLS + ["rel_density_raw", "has_prior_def_dens"]
        impF, scF = SimpleImputer(strategy="median"), StandardScaler()
        XF_tr = scF.fit_transform(impF.fit_transform(df[cols_F].iloc[tr_idx]))
        XF_te = scF.transform(impF.transform(df[cols_F].iloc[te_idx]))
        XF_all = scF.transform(impF.transform(df[cols_F]))
        gF, bF, aF = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, XF_tr, pt_tr, len(pt_u))
        Np_F, Lp_F, _ = compute_recency_weighted_frailty(df, XF_all, gF, bF, aF, hl_dev)
        Lam_F = np.exp(np.clip(XF_te @ bF, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(gF, -12.0, 8.0)))
        preds["ArmF_Dynamic_RelDensity"][te_idx] = 1.0 - ((aF + Lp_F[te_idx]) / (aF + Lp_F[te_idx] + Lam_F)) ** (aF + Np_F[te_idx])

        # Arm G: D + Regularized Density x Dynamic Propensity Interaction
        df_g = df.copy()
        df_g["log_z_dyn"] = np.log(np.clip(z_dyn, 0.05, 20.0))
        df_g["rel_dens_x_log_z_dyn"] = df_g["rel_density_raw"] * df_g["log_z_dyn"]
        cols_G = CONV_COLS + ["rel_density_raw", "has_prior_def_dens", "rel_dens_x_log_z_dyn"]
        impG, scG = SimpleImputer(strategy="median"), StandardScaler()
        XG_tr = scG.fit_transform(impG.fit_transform(df_g[cols_G].iloc[tr_idx]))
        XG_te = scG.transform(impG.transform(df_g[cols_G].iloc[te_idx]))
        XG_all = scG.transform(impG.transform(df_g[cols_G]))
        # Stronger L2 regularization (l2_reg=0.1) on interaction model
        gG, bG, aG = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, XG_tr, pt_tr, len(pt_u), l2_reg=0.1)
        Np_G, Lp_G, _ = compute_recency_weighted_frailty(df, XG_all, gG, bG, aG, hl_dev)
        Lam_G = np.exp(np.clip(XG_te @ bG, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(gG, -12.0, 8.0)))
        preds["ArmG_Dynamic_DensPropInteract"][te_idx] = 1.0 - ((aG + Lp_G[te_idx]) / (aG + Lp_G[te_idx] + Lam_G)) ** (aG + Np_G[te_idx])

    print(f"[{split_type}] Development-selected half-lives (h): {selected_hls}")

    # Compute metrics
    metric_rows, cohort_rows = [], []
    for arm in arm_names:
        p = preds[arm]
        if split_type == "leave_one_cohort_out":
            ew_aucs = [weighted_auc(y_eval[df["cohort"] == c], p[df["cohort"] == c], w_eval[df["cohort"] == c]) for c in coh_levels]
            ew_brs = [ipcw_brier(y_eval[df["cohort"] == c], p[df["cohort"] == c], w_eval[df["cohort"] == c]) for c in coh_levels]
            pw_aucs, pw_brs = [], []
            for i, c in enumerate(coh_levels):
                m = (df["cohort"].values == c) & (w_eval > 0)
                sub = pd.DataFrame({"pt": df["patient"].values[m], "y": y_eval[m], "p": p[m], "w": w_eval[m]})
                pw = sub["w"] / np.maximum(sub.groupby("pt")["w"].transform("sum"), 1e-12)
                pw_aucs.append(float(roc_auc_score(sub["y"], sub["p"], sample_weight=pw)))
                pw_brs.append(float(np.average((sub["y"] - sub["p"]) ** 2, weights=pw)))
                cal_i, cal_s = calibration_intercept_slope(y_eval[df["cohort"] == c], p[df["cohort"] == c], w_eval[df["cohort"] == c])
                cohort_rows.append({
                    "split_type": split_type, "cohort": c, "arm": arm,
                    "n_episodes": int((df["cohort"] == c).sum()),
                    "auroc_ew": ew_aucs[i], "brier_ew": ew_brs[i],
                    "auroc_pw": pw_aucs[i], "brier_pw": pw_brs[i],
                    "cal_intercept": cal_i, "cal_slope": cal_s,
                })
            ew_a, ew_b = float(np.mean(ew_aucs)), float(np.mean(ew_brs))
            pw_a, pw_b = float(np.mean(pw_aucs)), float(np.mean(pw_brs))
        else:
            ew_a, ew_b = weighted_auc(y_eval, p, w_eval), ipcw_brier(y_eval, p, w_eval)
            m = w_eval > 0
            sub = pd.DataFrame({"pt": df["patient"].values[m], "y": y_eval[m], "p": p[m], "w": w_eval[m]})
            pw = sub["w"] / np.maximum(sub.groupby("pt")["w"].transform("sum"), 1e-12)
            pw_a = float(roc_auc_score(sub["y"], sub["p"], sample_weight=pw))
            pw_b = float(np.average((sub["y"] - sub["p"]) ** 2, weights=pw))

        metric_rows.append({
            "split_type": split_type, "arm": arm,
            "auroc_ew": ew_a, "ipcw_brier_ew": ew_b,
            "auroc_pw": pw_a, "ipcw_brier_pw": pw_b,
            "selected_hls": str(selected_hls),
        })

    # Paired patient-bootstrap contrasts
    rng = np.random.default_rng(SEED)
    pts_by_coh = {c: df.loc[df["cohort"] == c, "patient"].unique() for c in coh_levels}
    pt_to_idx = {p: np.where(df["patient"].to_numpy() == p)[0] for p in df["patient"].unique()}
    contrasts = [
        ("ArmD_Dynamic_DevelopmentSelectedHL", "ArmC_Static_Posterior", "Dynamic_vs_Static"),
        ("ArmD6h_Dynamic_Fixed6h", "ArmC_Static_Posterior", "Dynamic6h_vs_Static"),
        ("ArmD_Dynamic_DevelopmentSelectedHL", "ArmA_Ordinary_PE", "Dynamic_vs_Ordinary"),
        ("ArmE_Dynamic_AbsDensity", "ArmD_Dynamic_DevelopmentSelectedHL", "DynamicAbsDens_vs_Dynamic"),
        ("ArmF_Dynamic_RelDensity", "ArmD_Dynamic_DevelopmentSelectedHL", "DynamicRelDens_vs_Dynamic"),
        ("ArmG_Dynamic_DensPropInteract", "ArmD_Dynamic_DevelopmentSelectedHL", "DynamicInteract_vs_Dynamic"),
    ]
    cont_rows = []
    for a1, a2, cname in contrasts:
        p1, p2 = preds[a1], preds[a2]
        d_aucs, d_brs = [], []
        for _ in range(N_BOOT):
            b_idx = []
            for c in coh_levels:
                for pt in rng.choice(pts_by_coh[c], size=len(pts_by_coh[c]), replace=True):
                    b_idx.extend(pt_to_idx[pt])
            b_idx = np.array(b_idx, dtype=int)
            if split_type == "leave_one_cohort_out":
                ca, cb = [], []
                for c in coh_levels:
                    mc = b_idx[df["cohort"].values[b_idx] == c]
                    if len(mc) > 5 and len(np.unique(y_eval[mc][w_eval[mc] > 0])) == 2:
                        ca.append(weighted_auc(y_eval[mc], p1[mc], w_eval[mc]) - weighted_auc(y_eval[mc], p2[mc], w_eval[mc]))
                        cb.append(ipcw_brier(y_eval[mc], p1[mc], w_eval[mc]) - ipcw_brier(y_eval[mc], p2[mc], w_eval[mc]))
                if len(ca) == len(coh_levels):
                    d_aucs.append(np.mean(ca))
                    d_brs.append(np.mean(cb))
            else:
                if len(np.unique(y_eval[b_idx][w_eval[b_idx] > 0])) == 2:
                    d_aucs.append(weighted_auc(y_eval[b_idx], p1[b_idx], w_eval[b_idx]) - weighted_auc(y_eval[b_idx], p2[b_idx], w_eval[b_idx]))
                    d_brs.append(ipcw_brier(y_eval[b_idx], p1[b_idx], w_eval[b_idx]) - ipcw_brier(y_eval[b_idx], p2[b_idx], w_eval[b_idx]))
        m1 = [x for x in metric_rows if x["arm"] == a1][0]
        m2 = [x for x in metric_rows if x["arm"] == a2][0]
        cont_rows.append({
            "split_type": split_type, "contrast": cname,
            "delta_auroc": m1["auroc_ew"] - m2["auroc_ew"],
            "ci95_auroc_lo": float(np.percentile(d_aucs, 2.5)), "ci95_auroc_hi": float(np.percentile(d_aucs, 97.5)),
            "delta_brier": m1["ipcw_brier_ew"] - m2["ipcw_brier_ew"],
            "ci95_brier_lo": float(np.percentile(d_brs, 2.5)), "ci95_brier_hi": float(np.percentile(d_brs, 97.5)),
        })
    return metric_rows, cont_rows, cohort_rows


def main():
    df = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    df["rel_density_raw"] = df["w6h_density_fill"] - df["hist_mean_density"].fillna(df["w6h_density_fill"])
    df["has_prior_def_dens"] = (df["n_prior_defined_dens"] >= 1).astype(float)

    coh_levels = sorted(df["cohort"].unique().tolist())
    gkf = GroupKFold(n_splits=5)
    loco_splits = [(np.where(df["cohort"] != c)[0], np.where(df["cohort"] == c)[0]) for c in coh_levels]
    cv5_splits = list(gkf.split(df, df["event_60m"], groups=df["patient"]))

    all_metrics, all_contrasts, all_cohorts = [], [], []
    for stype, sp in [("leave_one_cohort_out", loco_splits), ("patient_5fold_cv", cv5_splits)]:
        mr, cr, chr_ = run_split_evaluation(df, stype, sp)
        all_metrics.extend(mr)
        all_contrasts.extend(cr)
        all_cohorts.extend(chr_)

    # Half-life sensitivity sweep in LOCO (for interpretability)
    hl_rows = []
    d_1h = np.array([max(0.0, min(1.0, gf_mod.BIN_EDGES_H[k + 1]) - gf_mod.BIN_EDGES_H[k]) for k in range(len(gf_mod.BIN_EDGES_H) - 1)])
    for hl in HALFLIFE_GRID_H:
        p_hl = np.zeros(len(df))
        y_ev, w_ev = np.zeros(len(df)), np.zeros(len(df))
        for tr_idx, te_idx in loco_splits:
            y_te, w_te = compute_ipcw_split(df["remaining_sec"].iloc[te_idx].to_numpy(float), df["terminated"].iloc[te_idx].to_numpy(bool), 3600.0)
            y_ev[te_idx], w_ev[te_idx] = y_te, w_te
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df[CONV_COLS].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df[CONV_COLS].iloc[te_idx]))
            X_all = sc.transform(imp.transform(df[CONV_COLS]))
            d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(int))
            ev_tr = df["terminated"].iloc[tr_idx].to_numpy(int)
            pt_tr, pt_u = pd.factorize(df["patient"].iloc[tr_idx])
            g_gf, b_gf, a_gf = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))
            Np, Lp, _ = compute_recency_weighted_frailty(df, X_all, g_gf, b_gf, a_gf, hl)
            Lam_new = np.exp(np.clip(X_te @ b_gf, -15.0, 15.0)) * float(d_1h @ np.exp(np.clip(g_gf, -12.0, 8.0)))
            p_hl[te_idx] = 1.0 - ((a_gf + Lp[te_idx]) / (a_gf + Lp[te_idx] + Lam_new)) ** (a_gf + Np[te_idx])
        hl_rows.append({
            "halflife_hours": hl if np.isfinite(hl) else 9999.0,
            "loco_macro_auroc": float(np.mean([weighted_auc(y_ev[df["cohort"] == c], p_hl[df["cohort"] == c], w_ev[df["cohort"] == c]) for c in coh_levels])),
            "loco_macro_brier": float(np.mean([ipcw_brier(y_ev[df["cohort"] == c], p_hl[df["cohort"] == c], w_ev[df["cohort"] == c]) for c in coh_levels])),
        })

    pd.DataFrame(all_metrics).to_csv(OUT_DIR / "dynamic_persist_af_metrics.csv", index=False)
    pd.DataFrame(all_contrasts).to_csv(OUT_DIR / "dynamic_persist_af_contrasts.csv", index=False)
    pd.DataFrame(all_cohorts).to_csv(OUT_DIR / "dynamic_persist_af_cohort_metrics.csv", index=False)
    pd.DataFrame(hl_rows).to_csv(OUT_DIR / "dynamic_persist_af_halflife_sweep.csv", index=False)

    print("\n=== DYNAMIC-PERSIST-AF METRICS ===")
    print(pd.DataFrame(all_metrics).to_string(index=False))
    print("\n=== DYNAMIC-PERSIST-AF CONTRASTS ===")
    print(pd.DataFrame(all_contrasts).to_string(index=False))
    print("\n=== HALF-LIFE SWEEP (LOCO) ===")
    print(pd.DataFrame(hl_rows).to_string(index=False))


if __name__ == "__main__":
    main()
