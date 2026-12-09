#!/home/mithunmanivannan/.venv/bin/python3
"""
V1.1 P1 & P2: Corrected Specification Curve with:
  - Separate overall-survival vs 1-h truncated Cox estimands (with 95% CIs & p-values)
  - Separate AF+AFL (rhythm_native == 'AFL') vs AF+all_organized_atrial
  - Confirmed sinus restricted to LTAFDB+SHDB (identifiable sinus labels)
  - Non-overlapping sustained termination (30s, 60s, 300s) with zero leakage
  - Training-only IPCW vs held-out evaluation IPCW
  - Optimizer convergence checks (finite NLL, success flag)
  - Equal-cohort macro AND pooled patient-weighted AUROC & IPCW Brier + density-ablation Brier
  - Genuine identical-target-episode common-support comparison
Outputs in experiments/density_af_measurement_audit_v1_1/:
  - measurement_specification_corrected.csv
  - identical_target_common_support_v1_1.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy import optimize, special
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
AUDIT_V1_1 = ROOT / "experiments/density_af_measurement_audit_v1_1"

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
sys.path.insert(0, str(AUDIT_V1_1))
from density_fast import exact_density
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")
sust_mod = import_module("01_correct_sustained_termination")

CONV_COLS = iso_mod.CONV_COLS


def fit_ordinary_pe_checked(delta, last_bin, events, X, l2_reg=1e-2):
    B, P = delta.shape[1], X.shape[1]
    def nll(params):
        gamma, beta = params[:B], params[B:]
        eta = np.clip(X @ beta, -15.0, 15.0)
        log_lam = gamma[last_bin] + eta
        Lam = np.exp(eta) * (delta @ np.exp(np.clip(gamma, -12.0, 8.0)))
        ll = float(np.sum(events * log_lam - Lam))
        pen = l2_reg * float(np.sum(beta ** 2)) + 1e-3 * float(np.sum((gamma - np.mean(gamma)) ** 2))
        return -ll + pen
    res = optimize.minimize(nll, np.zeros(B + P), method="L-BFGS-B", options={"maxiter": 400})
    ok = bool(res.success) and np.isfinite(res.fun)
    return res.x[:B], res.x[B:], ok


def fit_gamma_frailty_pe_checked(delta, last_bin, events, X, pt_codes, n_pts, l2_reg=1e-2):
    B, P = delta.shape[1], X.shape[1]
    def nll(params):
        gamma, beta = params[:B], params[B : B + P]
        a = float(np.exp(np.clip(params[B + P], -3.0, 5.0)))
        eta = np.clip(X @ beta, -15.0, 15.0) if P > 0 else np.zeros(len(delta))
        log_lam_ev = gamma[last_bin] + eta
        Lam_ep = np.exp(eta) * (delta @ np.exp(np.clip(gamma, -12.0, 8.0)))
        sum_ev = np.bincount(pt_codes, weights=events, minlength=n_pts)
        sum_Lam = np.bincount(pt_codes, weights=Lam_ep, minlength=n_pts)
        ll_ep = float(np.sum(events * log_lam_ev))
        ll_pt = float(np.sum(a * np.log(a) - special.gammaln(a) + special.gammaln(a + sum_ev) - (a + sum_ev) * np.log(a + sum_Lam)))
        pen = l2_reg * float(np.sum(beta ** 2)) + 1e-3 * float(np.sum((gamma - np.mean(gamma)) ** 2))
        return -(ll_ep + ll_pt) + pen
    init = np.zeros(B + P + 1)
    init[B + P] = 0.5
    res = optimize.minimize(nll, init, method="L-BFGS-B", options={"maxiter": 400})
    ok = bool(res.success) and np.isfinite(res.fun)
    return res.x[:B], res.x[B : B + P], float(np.exp(np.clip(res.x[B + P], -3.0, 5.0))), ok


def fit_mundlak_cox(df: pd.DataFrame, time_col: str, event_col: str):
    d = df.dropna(subset=[time_col, event_col, "w6h_density", "w6h_burden"]).copy()
    d = d[d[time_col] > 0].copy()
    if len(d) < 30 or d[event_col].sum() < 10 or d["patient"].nunique() < 10:
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()) if len(d) else 0,
                "hr_w": np.nan, "ci_w_lo": np.nan, "ci_w_hi": np.nan, "p_w": np.nan,
                "hr_b": np.nan, "ci_b_lo": np.nan, "ci_b_hi": np.nan, "p_b": np.nan, "p_diff": np.nan}
    pt = d.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    d["d_W"] = (d["w6h_density"] - pt["w6h_density"]) * 10.0
    d["d_B"] = pt["w6h_density"] * 10.0
    d["b_W"] = (d["w6h_burden"] - pt["w6h_burden"]) * 10.0
    d["b_B"] = pt["w6h_burden"] * 10.0
    if d["d_W"].std() < 1e-8 or d["d_B"].std() < 1e-8:
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()),
                "hr_w": np.nan, "ci_w_lo": np.nan, "ci_w_hi": np.nan, "p_w": np.nan,
                "hr_b": np.nan, "ci_b_lo": np.nan, "ci_b_hi": np.nan, "p_b": np.nan, "p_diff": np.nan}
    try:
        mod = PHReg(d[time_col].values, d[["d_W", "d_B", "b_W", "b_B"]].values,
                    status=d[event_col].astype(int).values, strata=d["cohort"].values, ties="efron")
        res = mod.fit(groups=d["patient"].values)
        b, cov = res.params, res.cov_params()
        se_w, se_b = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        vd = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        return {
            "n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()),
            "hr_w": float(np.exp(b[0])), "ci_w_lo": float(np.exp(b[0] - 1.96 * se_w)), "ci_w_hi": float(np.exp(b[0] + 1.96 * se_w)),
            "p_w": float(2 * norm.sf(abs(b[0] / se_w))) if se_w > 0 else np.nan,
            "hr_b": float(np.exp(b[1])), "ci_b_lo": float(np.exp(b[1] - 1.96 * se_b)), "ci_b_hi": float(np.exp(b[1] + 1.96 * se_b)),
            "p_b": float(2 * norm.sf(abs(b[1] / se_b))) if se_b > 0 else np.nan,
            "p_diff": float(2 * norm.sf(abs((b[0] - b[1]) / np.sqrt(vd)))) if vd > 0 else np.nan,
        }
    except Exception:
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()),
                "hr_w": np.nan, "ci_w_lo": np.nan, "ci_w_hi": np.nan, "p_w": np.nan,
                "hr_b": np.nan, "ci_b_lo": np.nan, "ci_b_hi": np.nan, "p_b": np.nan, "p_diff": np.nan}


def eval_loco_checked(df: pd.DataFrame, horizon_sec: float = 3600.0, causal_conf_col: str = "offset_sec"):
    df = df.reset_index(drop=True)
    if len(df) < 50 or df["cohort"].nunique() < 2:
        return {}
    if "rel_density_raw" not in df.columns:
        df["rel_density_raw"] = df["w6h_density_fill"] - df["hist_mean_density"].fillna(df["w6h_density_fill"])
    if "has_prior_def_dens" not in df.columns:
        df["has_prior_def_dens"] = (df["n_prior_defined_dens"] >= 1).astype(float)

    coh_levels = sorted(df["cohort"].unique().tolist())
    h_h = horizon_sec / 3600.0
    d_h = np.array([max(0.0, min(h_h, gf_mod.BIN_EDGES_H[b + 1]) - gf_mod.BIN_EDGES_H[b]) for b in range(len(gf_mod.BIN_EDGES_H) - 1)])

    arms = {"conv": CONV_COLS, "abs_dens": CONV_COLS + ["w6h_density_fill"], "rel_dens": CONV_COLS + ["rel_density_raw", "has_prior_def_dens"]}
    preds = {k: np.zeros(len(df)) for k in ["ord", "prior", "conv", "abs_dens", "rel_dens"]}
    y_eval, w_eval = np.zeros(len(df)), np.zeros(len(df))
    all_opt_ok = True

    for c in coh_levels:
        tr_idx = np.where(df["cohort"] != c)[0]
        te_idx = np.where(df["cohort"] == c)[0]
        y_te, w_te = sust_mod.compute_ipcw_split(df["remaining_sec"].iloc[te_idx].to_numpy(float), df["terminated"].iloc[te_idx].to_numpy(bool), horizon_sec)
        y_eval[te_idx], w_eval[te_idx] = y_te, w_te

        d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(int))
        ev_tr = df["terminated"].iloc[tr_idx].to_numpy(int)
        pt_tr, pt_u = pd.factorize(df["patient"].iloc[tr_idx])

        for arm_name, cols in arms.items():
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
            X_all = np.zeros((len(df), len(cols)))
            X_all[tr_idx], X_all[te_idx] = X_tr, X_te

            g_gf, b_gf, a_gf, ok_gf = fit_gamma_frailty_pe_checked(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))
            all_opt_ok = all_opt_ok and ok_gf

            delta_s, _ = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(int))
            eta_s = np.clip(X_all @ b_gf, -15.0, 15.0)
            Lam_s = np.exp(eta_s) * (delta_s @ np.exp(np.clip(g_gf, -12.0, 8.0)))
            ev_s = df["terminated"].to_numpy(float)
            Np, Lp = np.zeros(len(df)), np.zeros(len(df))
            for _, grp in df.groupby(["cohort", "record"]):
                gs = grp.sort_values("onset_sec")
                idxs = gs.index.to_numpy()
                ons = gs["onset_sec"].to_numpy(float)
                confs = gs[causal_conf_col].to_numpy(float)
                for j in range(len(idxs)):
                    for l in range(j):
                        if confs[l] <= ons[j] + 1e-6:
                            Np[idxs[j]] += ev_s[idxs[l]]
                            Lp[idxs[j]] += Lam_s[idxs[l]]

            Lam_new = np.exp(np.clip(X_te @ b_gf, -15.0, 15.0)) * float(d_h @ np.exp(np.clip(g_gf, -12.0, 8.0)))
            preds[arm_name][te_idx] = 1.0 - ((a_gf + Lp[te_idx]) / (a_gf + Lp[te_idx] + Lam_new)) ** (a_gf + Np[te_idx])

            if arm_name == "conv":
                g_ord, b_ord, ok_o = fit_ordinary_pe_checked(d_tr, lb_tr, ev_tr, X_tr)
                all_opt_ok = all_opt_ok and ok_o
                S_ord = np.exp(-np.exp(np.clip(X_te @ b_ord, -15.0, 15.0)) * float(d_h @ np.exp(np.clip(g_ord, -12.0, 8.0))))
                preds["ord"][te_idx] = 1.0 - S_ord
                preds["prior"][te_idx] = 1.0 - (a_gf / (a_gf + Lam_new)) ** a_gf

    def macro(p_arr):
        aucs = [sust_mod.weighted_auc(y_eval[df["cohort"] == c], p_arr[df["cohort"] == c], w_eval[df["cohort"] == c]) for c in coh_levels]
        brs = [sust_mod.ipcw_brier(y_eval[df["cohort"] == c], p_arr[df["cohort"] == c], w_eval[df["cohort"] == c]) for c in coh_levels]
        return float(np.nanmean(aucs)), float(np.nanmean(brs))

    def pt_weighted_macro(p_arr):
        # Patient-weighted within each cohort, then equal-cohort macro average
        aucs, brs = [], []
        for c in coh_levels:
            m = (df["cohort"].values == c) & (w_eval > 0)
            sub = pd.DataFrame({"pt": df["patient"].values[m], "y": y_eval[m], "p": p_arr[m], "w": w_eval[m]})
            pw = sub["w"] / np.maximum(sub.groupby("pt")["w"].transform("sum"), 1e-12)
            if len(np.unique(sub["y"])) == 2:
                aucs.append(float(roc_auc_score(sub["y"], sub["p"], sample_weight=pw)))
                brs.append(float(np.average((sub["y"] - sub["p"]) ** 2, weights=pw)))
        return float(np.nanmean(aucs)), float(np.nanmean(brs))

    ord_a, ord_b = macro(preds["ord"])
    pri_a, pri_b = macro(preds["prior"])
    pos_a, pos_b = macro(preds["conv"])
    abs_a, abs_b = macro(preds["abs_dens"])
    rel_a, rel_b = macro(preds["rel_dens"])
    pw_ord_a, _ = pt_weighted_macro(preds["ord"])
    pw_pos_a, _ = pt_weighted_macro(preds["conv"])
    return {
        "opt_converged_all": all_opt_ok,
        "ord_auroc": ord_a, "ord_brier": ord_b,
        "bayes_prior_auroc": pri_a, "bayes_prior_brier": pri_b,
        "bayes_post_auroc": pos_a, "bayes_post_brier": pos_b,
        "delta_adapt_auroc": pos_a - ord_a, "delta_adapt_brier": pos_b - ord_b,
        "bayes_abs_dens_auroc": abs_a, "bayes_abs_dens_brier": abs_b,
        "delta_abs_dens_auroc": abs_a - pos_a, "delta_abs_dens_brier": abs_b - pos_b,
        "bayes_rel_dens_auroc": rel_a, "bayes_rel_dens_brier": rel_b,
        "delta_rel_dens_auroc": rel_a - pos_a, "delta_rel_dens_brier": rel_b - pos_b,
        "pt_macro_ord_auroc": pw_ord_a, "pt_macro_bayes_auroc": pw_pos_a,
    }


def build_ri_episodes(ri: pd.DataFrame, bridge_sec: float = 0.0, landmark_sec: float = 360.0,
                      afl_mode: str = "AF_only", sinus_only: bool = False):
    ri = ri.copy()
    if afl_mode == "AF_plus_AFL_only":
        is_af = (ri["rhythm"] == "AF") | (ri["rhythm_native"] == "AFL")
        ri["rhythm_eff"] = np.where(is_af, "AF", np.where(ri["rhythm"] == "unknown", "unknown", "nonAF"))
    elif afl_mode == "AF_plus_all_organized":
        is_af = (ri["rhythm"] == "AF") | (ri["rhythm_class"] == "ORGANIZED_ATRIAL")
        ri["rhythm_eff"] = np.where(is_af, "AF", np.where(ri["rhythm"] == "unknown", "unknown", "nonAF"))
    else:
        ri["rhythm_eff"] = ri["rhythm"]

    if sinus_only:
        # Restrict to cohorts with identifiable sinus labels (LTAFDB & SHDB)
        ri = ri[ri["cohort"].isin(["LTAFDB", "SHDB"])].copy()

    rows = []
    for (cohort, record, patient), grp in ri.groupby(["cohort", "record", "patient"], sort=False):
        grp = grp.sort_values("start_sec").reset_index(drop=True)
        starts, ends, rhy, rclass = grp["start_sec"].values, grp["end_sec"].values, grp["rhythm_eff"].values, grp["rhythm_class"].values
        af_idx = np.where(rhy == "AF")[0]
        if len(af_idx) == 0:
            continue
        runs = []
        cs, ce, fi, li = float(starts[af_idx[0]]), float(ends[af_idx[0]]), int(af_idx[0]), int(af_idx[0])
        for k in range(1, len(af_idx)):
            pi, ni = int(af_idx[k - 1]), int(af_idx[k])
            if ("unknown" not in rhy[pi + 1 : ni]) and (starts[ni] - ends[pi] <= bridge_sec + 1e-9):
                ce = float(ends[ni])
                li = ni
            else:
                runs.append((cs, ce, fi, li))
                cs, ce, fi, li = float(starts[ni]), float(ends[ni]), ni, ni
        runs.append((cs, ce, fi, li))

        af_clips_all = list(zip(starts[rhy == "AF"], ends[rhy == "AF"]))
        unk_clips_all = list(zip(starts[rhy == "unknown"], ends[rhy == "unknown"]))
        prior_def_dens = []
        n_prior_ep = 0
        for ep_s, ep_e, fi, li in runs:
            known_on = (fi > 0) and (rhy[fi - 1] == "nonAF")
            if not known_on or ep_s < 21600.0 - 1e-9 or (ep_e - ep_s) <= landmark_sec:
                if known_on:
                    n_prior_ep += 1
                continue
            rem_sec = ep_e - (ep_s + landmark_sec)
            term_flag = (li < len(grp) - 1) and (rhy[li + 1] == "nonAF")
            if sinus_only and term_flag:
                term_flag = str(rclass[li + 1]) in ("CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA")

            ws = ep_s - 21600.0
            unk_6h = sum(min(ue, ep_s) - max(us, ws) for us, ue in unk_clips_all if ue > ws and us < ep_s)
            known_6h = max(1.0, 21600.0 - unk_6h)
            clips = [(max(cs0, ws) - ws, min(ce0, ep_s) - ws) for cs0, ce0 in af_clips_all if ce0 > ws and cs0 < ep_s]
            clips = [(a, b) for a, b in clips if b > a]
            af_6h = sum(b - a for a, b in clips)
            burd = af_6h / known_6h
            dens = exact_density(clips, 21600.0) if (unk_6h <= 1e-9 and 0.0 < burd < 1.0) else np.nan
            dens_fill = 0.0 if burd == 0.0 else (1.0 if burd >= 1.0 else (dens if not np.isnan(dens) else 0.5))
            longest_share = (max((b - a for a, b in clips), default=0.0) / af_6h) if af_6h > 0 else 0.0
            last_end = max((b for _, b in clips), default=np.nan)
            recency = (21600.0 - last_end) if not np.isnan(last_end) else 21600.0
            last_dur = max((b - a for a, b in clips if b == last_end), default=0.0) if not np.isnan(last_end) else 0.0
            rows.append({
                "cohort": cohort, "record": record, "patient": f"{cohort}:{patient}",
                "onset_sec": ep_s, "offset_sec": ep_e, "confirmation_time_sec": ep_e,
                "remaining_sec": max(1.0, rem_sec), "terminated": term_flag,
                "w6h_burden": burd, "w6h_zero": float(af_6h == 0.0),
                "w6h_log_runs": float(np.log1p(len(clips))), "w6h_log_recency": float(np.log1p(recency)),
                "w6h_longest_share_fill": longest_share, "log_exact_last_dur": float(np.log1p(last_dur)),
                "has_prior_af": float(n_prior_ep > 0), "w6h_density": dens, "w6h_density_fill": dens_fill,
                "hist_mean_density": float(np.mean(prior_def_dens)) if prior_def_dens else np.nan,
                "n_prior_defined_dens": len(prior_def_dens),
            })
            if not np.isnan(dens):
                prior_def_dens.append(dens)
            n_prior_ep += 1
    return pd.DataFrame(rows)


def main():
    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    pe["confirmation_time_sec"] = pe["offset_sec"]
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    sp30 = sust_mod.build_nonoverlapping_sustained_spells(ri, 30.0)
    sp60 = sust_mod.build_nonoverlapping_sustained_spells(ri, 60.0)
    sp300 = sust_mod.build_nonoverlapping_sustained_spells(ri, 300.0)

    specs = [
        ("primary_frozen_V1_1_60m", pe, 3600.0, "offset_sec"),
        ("horizon_15m", pe, 900.0, "offset_sec"),
        ("horizon_30m", pe, 1800.0, "offset_sec"),
        ("horizon_120m", pe, 7200.0, "offset_sec"),
        ("multirun_ge2_only", pe[pe["w6h_runs"] >= 2].copy(), 3600.0, "offset_sec"),
        ("excl_D_sat_lt099", pe[pe["w6h_density"].isna() | (pe["w6h_density"] < 0.99)].copy(), 3600.0, "offset_sec"),
        ("raw_intervals_g0", build_ri_episodes(ri, 0.0), 3600.0, "offset_sec"),
        ("bridge_5s", build_ri_episodes(ri, 5.0), 3600.0, "offset_sec"),
        ("bridge_15s", build_ri_episodes(ri, 15.0), 3600.0, "offset_sec"),
        ("bridge_30s", build_ri_episodes(ri, 30.0), 3600.0, "offset_sec"),
        ("bridge_60s", build_ri_episodes(ri, 60.0), 3600.0, "offset_sec"),
        ("sust_nonoverlap_30s", sp30, 3600.0, "confirmation_time_sec"),
        ("sust_nonoverlap_60s", sp60, 3600.0, "confirmation_time_sec"),
        ("sust_nonoverlap_300s", sp300, 3600.0, "confirmation_time_sec"),
        ("confirmed_sinus_LTAF_SHDB", build_ri_episodes(ri, 0.0, sinus_only=True), 3600.0, "offset_sec"),
        ("AF_plus_AFL_only", build_ri_episodes(ri, 0.0, afl_mode="AF_plus_AFL_only"), 3600.0, "offset_sec"),
        ("AF_plus_all_organized", build_ri_episodes(ri, 0.0, afl_mode="AF_plus_all_organized"), 3600.0, "offset_sec"),
        ("landmark_1m", build_ri_episodes(ri, 0.0, landmark_sec=60.0), 3600.0, "offset_sec"),
        ("landmark_30m", build_ri_episodes(ri, 0.0, landmark_sec=1800.0), 3600.0, "offset_sec"),
    ]

    rows = []
    for name, df_s, h_s, conf_col in specs:
        df_s = df_s.copy()
        df_s["t_h"] = np.minimum(df_s["remaining_sec"], h_s)
        df_s["ev_h"] = ((df_s["terminated"]) & (df_s["remaining_sec"] <= h_s)).astype(int)
        cox_ov = fit_mundlak_cox(df_s, "remaining_sec", "terminated")
        cox_tr = fit_mundlak_cox(df_s, "t_h", "ev_h")
        ml = eval_loco_checked(df_s, horizon_sec=h_s, causal_conf_col=conf_col)
        rows.append({
            "spec_name": name, "horizon_sec": h_s, "n_episodes": len(df_s), "n_patients": int(df_s["patient"].nunique()),
            "ov_n_def": cox_ov["n_def"], "ov_hr_w": cox_ov["hr_w"], "ov_p_w": cox_ov["p_w"],
            "ov_hr_b": cox_ov["hr_b"], "ov_p_b": cox_ov["p_b"], "ov_p_diff": cox_ov["p_diff"],
            "tr_n_def": cox_tr["n_def"], "tr_hr_w": cox_tr["hr_w"], "tr_p_w": cox_tr["p_w"],
            "tr_hr_b": cox_tr["hr_b"], "tr_p_b": cox_tr["p_b"], "tr_p_diff": cox_tr["p_diff"],
            **ml,
        })
        print(f"{name:26s} | n={len(df_s):4d} | ovHR_W={cox_ov['hr_w']:.3f}(p={cox_ov['p_w']:.3f}) ovHR_B={cox_ov['hr_b']:.3f}(p={cox_ov['p_b']:.3f}) | "
              f"Bayes={ml.get('bayes_post_auroc', np.nan):.3f} (d={ml.get('delta_adapt_auroc', np.nan):+.3f}) | dRelBrier={ml.get('delta_rel_dens_brier', np.nan):+.4f}")

    pd.DataFrame(rows).to_csv(AUDIT_V1_1 / "measurement_specification_corrected.csv", index=False)

    # Identical-target-episode common-support comparison (exact same onset_sec within (cohort, record))
    raw_df = [x[1] for x in specs if x[0] == "raw_intervals_g0"][0]
    b30_df = [x[1] for x in specs if x[0] == "bridge_30s"][0]
    b60_df = [x[1] for x in specs if x[0] == "bridge_60s"][0]
    for d_x in [pe, raw_df, b30_df, b60_df]:
        d_x["ep_key"] = list(zip(d_x["cohort"], d_x["record"], d_x["onset_sec"].round(3)))
    common_keys = set(pe.dropna(subset=["w6h_density"])["ep_key"]) & set(b30_df.dropna(subset=["w6h_density"])["ep_key"]) & set(b60_df.dropna(subset=["w6h_density"])["ep_key"])
    cs_rows = []
    for cname, d_x in [("identical_targets_primary", pe), ("identical_targets_bridge_30s", b30_df), ("identical_targets_bridge_60s", b60_df)]:
        sub = d_x[d_x["ep_key"].isin(common_keys)].copy()
        cox_ov = fit_mundlak_cox(sub, "remaining_sec", "terminated")
        ml = eval_loco_checked(sub, horizon_sec=3600.0, causal_conf_col="offset_sec")
        cs_rows.append({"spec_name": cname, "n_identical_targets": len(sub), "n_patients": int(sub["patient"].nunique()),
                        "ov_hr_w": cox_ov["hr_w"], "ov_p_w": cox_ov["p_w"], "ov_hr_b": cox_ov["hr_b"], "ov_p_b": cox_ov["p_b"], "ov_p_diff": cox_ov["p_diff"], **ml})
    pd.DataFrame(cs_rows).to_csv(AUDIT_V1_1 / "identical_target_common_support_v1_1.csv", index=False)
    print(f"\nSaved measurement_specification_corrected.csv and identical_target_common_support_v1_1.csv (common targets={len(common_keys)}).")


if __name__ == "__main__":
    main()
