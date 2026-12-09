#!/home/mithunmanivannan/.venv/bin/python3
"""
Experiment 10, 11 & 12: Staged Measurement Specification Curve, Common-Support Sensitivity,
and Survival / IPCW / PH Evaluation Audit.
Outputs:
  - measurement_specification_results.csv
  - common_support_sensitivity_results.csv
  - survival_evaluation_audit.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter
from lightgbm import LGBMClassifier
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
P_DIR = ROOT / "experiments/density_af_personalized"
V1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(P_DIR))
sys.path.insert(0, str(V1_1_DIR))
from density_fast import exact_density
gf_mod = import_module("01_hierarchical_gamma_frailty")
iso_mod = import_module("01_isolate_bayesian_adaptation")

CONV_COLS = iso_mod.CONV_COLS


def ipcw_for_horizon(rem_sec: np.ndarray, terminated: np.ndarray, horizon: float):
    t = np.minimum(rem_sec, horizon)
    e = terminated.astype(bool)
    c_ev = (~e) & (rem_sec < horizon)
    km = KaplanMeierFitter().fit(t, event_observed=c_ev.astype(int))
    y = (e & (rem_sec <= horizon)).astype(float)
    raw_surv = np.array([float(km.predict(t[i] if y[i] == 1 else horizon)) for i in range(len(t))])
    w = np.array([0.0 if c_ev[i] else 1.0 / max(raw_surv[i], 0.05) for i in range(len(t))])
    if (w > 0).sum() > 0:
        w[w > 0] *= (w > 0).sum() / w[w > 0].sum()
    return y, w, c_ev, raw_surv


def ipcw_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    return float(np.average((y[m] - p[m]) ** 2, weights=w[m]))


def weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    if len(np.unique(y[m])) < 2:
        return np.nan
    return float(roc_auc_score(y[m], p[m], sample_weight=w[m]))


def patient_weighted_auc(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    m = w > 0
    sub = pd.DataFrame({"pt": df["patient"].values[m], "y": y[m], "p": p[m], "w": w[m]})
    # Weight each patient equally
    pt_counts = sub.groupby("pt")["w"].transform("sum")
    pw = sub["w"] / np.maximum(pt_counts, 1e-12)
    if len(np.unique(sub["y"])) < 2:
        return np.nan
    return float(roc_auc_score(sub["y"], sub["p"], sample_weight=pw))


def fit_mundlak_cox(df: pd.DataFrame, time_col: str, event_col: str, dens_col: str = "w6h_density", burd_col: str = "w6h_burden"):
    d = df.dropna(subset=[time_col, event_col, dens_col, burd_col]).copy()
    d = d[d[time_col] > 0].copy()
    if len(d) < 30 or d[event_col].sum() < 10 or d["patient"].nunique() < 10:
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()) if len(d) else 0,
                "hr_within": np.nan, "p_within": np.nan, "hr_between": np.nan, "p_between": np.nan, "p_diff": np.nan}
    pt_m = d.groupby("patient")[[dens_col, burd_col]].transform("mean")
    d["d_W"] = (d[dens_col] - pt_m[dens_col]) * 10.0
    d["d_B"] = pt_m[dens_col] * 10.0
    d["b_W"] = (d[burd_col] - pt_m[burd_col]) * 10.0
    d["b_B"] = pt_m[burd_col] * 10.0
    if d["d_W"].std() < 1e-8 or d["d_B"].std() < 1e-8:
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()),
                "hr_within": np.nan, "p_within": np.nan, "hr_between": np.nan, "p_between": np.nan, "p_diff": np.nan}
    try:
        mod = PHReg(d[time_col].values, d[["d_W", "d_B", "b_W", "b_B"]].values,
                    status=d[event_col].astype(int).values, strata=d["cohort"].values, ties="efron")
        res = mod.fit(groups=d["patient"].values)
        b = res.params
        cov = res.cov_params()
        se_w, se_b = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        p_w = float(2 * norm.sf(abs(b[0] / se_w))) if se_w > 0 else np.nan
        p_b = float(2 * norm.sf(abs(b[1] / se_b))) if se_b > 0 else np.nan
        vd = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        p_d = float(2 * norm.sf(abs((b[0] - b[1]) / np.sqrt(vd)))) if vd > 0 else np.nan
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()),
                "hr_within": float(np.exp(b[0])), "p_within": p_w, "hr_between": float(np.exp(b[1])), "p_between": p_b, "p_diff": p_d}
    except Exception:
        return {"n_def": len(d), "n_pt_def": int(d["patient"].nunique()), "n_ev_def": int(d[event_col].sum()),
                "hr_within": np.nan, "p_within": np.nan, "hr_between": np.nan, "p_between": np.nan, "p_diff": np.nan}


def eval_loco_bayes_and_lgbm(df: pd.DataFrame, horizon_sec: float = 3600.0, run_lgbm: bool = False):
    df = df.reset_index(drop=True)
    if len(df) < 50 or df["cohort"].nunique() < 2:
        return {}
    coh_levels = sorted(df["cohort"].unique().tolist())
    y_h, w_h, _, _ = ipcw_for_horizon(df["remaining_sec"].to_numpy(float), df["terminated"].to_numpy(bool), horizon_sec)

    # Ensure rel_density_raw exists
    if "rel_density_raw" not in df.columns:
        df["rel_density_raw"] = df["w6h_density_fill"] - df["hist_mean_density"].fillna(df["w6h_density_fill"])
    if "has_prior_def_dens" not in df.columns:
        df["has_prior_def_dens"] = (df["n_prior_defined_dens"] >= 1).astype(float)

    arms = {
        "conv": CONV_COLS,
        "abs_dens": CONV_COLS + ["w6h_density_fill"],
        "rel_dens": CONV_COLS + ["rel_density_raw", "has_prior_def_dens"],
    }

    h_idx_map = {300.0: 0, 900.0: 1, 1800.0: 2, 3600.0: 3}
    h_h = horizon_sec / 3600.0
    d_h = np.array([max(0.0, min(h_h, gf_mod.BIN_EDGES_H[b + 1]) - gf_mod.BIN_EDGES_H[b]) for b in range(len(gf_mod.BIN_EDGES_H) - 1)])

    preds = {"ord": np.zeros(len(df)), "prior": np.zeros(len(df)), "conv": np.zeros(len(df)),
             "abs_dens": np.zeros(len(df)), "rel_dens": np.zeros(len(df))}
    if run_lgbm:
        preds["lgbm_conv"] = np.zeros(len(df))
        preds["lgbm_dens"] = np.zeros(len(df))

    for c in coh_levels:
        tr_idx = np.where(df["cohort"] != c)[0]
        te_idx = np.where(df["cohort"] == c)[0]
        if len(tr_idx) < 20 or len(te_idx) < 10:
            continue

        d_tr, lb_tr = gf_mod.compute_bin_exposure_matrix(df["remaining_sec"].iloc[tr_idx].to_numpy(float), df["terminated"].iloc[tr_idx].to_numpy(int))
        ev_tr = df["terminated"].iloc[tr_idx].to_numpy(int)
        pt_tr, pt_u = pd.factorize(df["patient"].iloc[tr_idx])

        for arm_name, cols in arms.items():
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(df[cols].iloc[tr_idx]))
            X_te = sc.transform(imp.transform(df[cols].iloc[te_idx]))
            X_all = np.zeros((len(df), len(cols)))
            X_all[tr_idx] = X_tr
            X_all[te_idx] = X_te

            g_gf, b_gf, a_gf = gf_mod.fit_gamma_frailty_pe(d_tr, lb_tr, ev_tr, X_tr, pt_tr, len(pt_u))
            Np, Lp, _ = gf_mod.compute_strictly_past_frailty(df, X_all, g_gf, b_gf, a_gf)

            eta_te = np.clip(X_te @ b_gf, -15.0, 15.0)
            Lam_new = np.exp(eta_te) * float(d_h @ np.exp(np.clip(g_gf, -12.0, 8.0)))
            al_p = a_gf + Np[te_idx]
            be_p = a_gf + Lp[te_idx]
            preds[arm_name][te_idx] = 1.0 - (be_p / (be_p + Lam_new)) ** al_p

            if arm_name == "conv":
                g_ord, b_ord = iso_mod.fit_ordinary_pe(d_tr, lb_tr, ev_tr, X_tr)
                S_ord = np.exp(-np.exp(np.clip(X_te @ b_ord, -15.0, 15.0)) * float(d_h @ np.exp(np.clip(g_ord, -12.0, 8.0))))
                preds["ord"][te_idx] = 1.0 - S_ord
                preds["prior"][te_idx] = 1.0 - (a_gf / (a_gf + Lam_new)) ** a_gf

                if run_lgbm:
                    m_tr = w_h[tr_idx] > 0
                    lgb = LGBMClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=2027, verbose=-1)
                    lgb.fit(X_tr[m_tr], y_h[tr_idx][m_tr], sample_weight=w_h[tr_idx][m_tr])
                    preds["lgbm_conv"][te_idx] = lgb.predict_proba(X_te)[:, 1]
            elif arm_name == "abs_dens" and run_lgbm:
                m_tr = w_h[tr_idx] > 0
                lgb = LGBMClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=2027, verbose=-1)
                lgb.fit(X_tr[m_tr], y_h[tr_idx][m_tr], sample_weight=w_h[tr_idx][m_tr])
                preds["lgbm_dens"][te_idx] = lgb.predict_proba(X_te)[:, 1]

    def macro(p_arr):
        aucs = [weighted_auc(y_h[df["cohort"] == c], p_arr[df["cohort"] == c], w_h[df["cohort"] == c]) for c in coh_levels]
        brs = [ipcw_brier(y_h[df["cohort"] == c], p_arr[df["cohort"] == c], w_h[df["cohort"] == c]) for c in coh_levels]
        return float(np.nanmean(aucs)), float(np.nanmean(brs))

    ord_a, ord_b = macro(preds["ord"])
    pri_a, pri_b = macro(preds["prior"])
    pos_a, pos_b = macro(preds["conv"])
    abs_a, abs_b = macro(preds["abs_dens"])
    rel_a, rel_b = macro(preds["rel_dens"])
    res = {
        "ord_auroc": ord_a, "ord_brier": ord_b,
        "bayes_prior_auroc": pri_a, "bayes_prior_brier": pri_b,
        "bayes_post_auroc": pos_a, "bayes_post_brier": pos_b,
        "delta_adapt_auroc": pos_a - ord_a, "delta_adapt_brier": pos_b - ord_b,
        "bayes_abs_dens_auroc": abs_a, "delta_abs_dens_auroc": abs_a - pos_a,
        "bayes_rel_dens_auroc": rel_a, "delta_rel_dens_auroc": rel_a - pos_a,
        "patient_weighted_ord_auroc": patient_weighted_auc(df, y_h, preds["ord"], w_h),
        "patient_weighted_bayes_auroc": patient_weighted_auc(df, y_h, preds["conv"], w_h),
    }
    if run_lgbm:
        lc_a, lc_b = macro(preds["lgbm_conv"])
        ld_a, ld_b = macro(preds["lgbm_dens"])
        res.update({"lgbm_conv_auroc": lc_a, "lgbm_dens_auroc": ld_a, "delta_lgbm_dens_auroc": ld_a - lc_a})
    return res


def build_episode_df_from_ri(ri: pd.DataFrame, bridge_sec: float = 0.0, min_ep_sec: float = 0.0,
                             landmark_sec: float = 360.0, include_afl: bool = False,
                             min_nonaf_term_sec: float = 0.0, sinus_only: bool = False):
    """Build full episode table with causal 6h history & CONV_COLS for any episode/outcome rule."""
    ri = ri.copy()
    if include_afl:
        is_af = (ri["rhythm"] == "AF") | (ri["rhythm_class"] == "ORGANIZED_ATRIAL")
        ri["rhythm_eff"] = np.where(is_af, "AF", np.where(ri["rhythm"] == "unknown", "unknown", "nonAF"))
    else:
        ri["rhythm_eff"] = ri["rhythm"]

    rows = []
    for (cohort, record, patient), grp in ri.groupby(["cohort", "record", "patient"], sort=False):
        grp = grp.sort_values("start_sec").reset_index(drop=True)
        starts, ends = grp["start_sec"].values, grp["end_sec"].values
        rhy = grp["rhythm_eff"].values
        rclass = grp["rhythm_class"].values

        af_idx = np.where(rhy == "AF")[0]
        if len(af_idx) == 0:
            continue

        runs = []
        cs, ce, fi, li = float(starts[af_idx[0]]), float(ends[af_idx[0]]), int(af_idx[0]), int(af_idx[0])
        occ = ce - cs
        for k in range(1, len(af_idx)):
            pi, ni = int(af_idx[k - 1]), int(af_idx[k])
            if ("unknown" not in rhy[pi + 1 : ni]) and (starts[ni] - ends[pi] <= bridge_sec + 1e-9):
                ce = float(ends[ni])
                occ += float(ends[ni] - starts[ni])
                li = ni
            else:
                runs.append((cs, ce, occ, fi, li))
                cs, ce, fi, li = float(starts[ni]), float(ends[ni]), ni, ni
                occ = ce - cs
        runs.append((cs, ce, occ, fi, li))
        runs = [r for r in runs if r[2] >= min_ep_sec - 1e-9 and r[2] > 0]

        af_clips_all = list(zip(starts[rhy == "AF"], ends[rhy == "AF"]))
        unk_clips_all = list(zip(starts[rhy == "unknown"], ends[rhy == "unknown"]))

        prior_def_dens = []
        n_prior_ep = 0
        for ep_s, ep_e, ep_occ, fi, li in runs:
            known_on = (fi > 0) and (rhy[fi - 1] == "nonAF")
            if not known_on or ep_s < 21600.0 - 1e-9 or (ep_e - ep_s) <= landmark_sec:
                if known_on:
                    n_prior_ep += 1
                continue

            # Determine termination & remaining_sec from landmark_sec
            lm_t = ep_s + landmark_sec
            term_flag = False
            rem_sec = ends[-1] - lm_t
            if min_nonaf_term_sec <= 0.0:
                if li < len(grp) - 1 and rhy[li + 1] == "nonAF":
                    if sinus_only:
                        term_flag = str(rclass[li + 1]) in ("CONFIRMED_SINUS_N", "SINUS_BRADYCARDIA")
                    else:
                        term_flag = True
                rem_sec = ep_e - lm_t
            else:
                # Walk forward for sustained nonAF >= min_nonaf_term_sec
                idx = fi
                while idx < len(grp):
                    if rhy[idx] == "unknown":
                        term_flag = False
                        rem_sec = max(1e-3, starts[idx] - lm_t)
                        break
                    if rhy[idx] == "nonAF" and ends[idx] > lm_t:
                        ns = max(starts[idx], lm_t)
                        j = idx
                        while j < len(grp) and rhy[j] == "nonAF":
                            j += 1
                        ne = ends[j - 1]
                        if ne - ns >= min_nonaf_term_sec - 1e-9:
                            term_flag = True
                            rem_sec = max(1e-3, ns - lm_t)
                            break
                        elif j >= len(grp) or rhy[j] == "unknown":
                            term_flag = False
                            rem_sec = max(1e-3, ne - lm_t)
                            break
                        else:
                            idx = j
                            continue
                    idx += 1

            # 6h pre-onset covariates
            ws = ep_s - 21600.0
            unk_6h = sum(min(ue, ep_s) - max(us, ws) for us, ue in unk_clips_all if ue > ws and us < ep_s)
            known_6h = max(1.0, 21600.0 - unk_6h)
            clips = [(max(cs0, ws) - ws, min(ce0, ep_s) - ws) for cs0, ce0 in af_clips_all if ce0 > ws and cs0 < ep_s]
            clips = [(a, b) for a, b in clips if b > a]
            af_6h = sum(b - a for a, b in clips)
            burd = af_6h / known_6h
            dens = exact_density(clips, 21600.0) if (unk_6h <= 1e-9 and 0.0 < burd < 1.0) else np.nan
            dens_fill = 0.0 if burd == 0.0 else (1.0 if burd >= 1.0 else (dens if not np.isnan(dens) else 0.5))
            longest_6h = max((b - a for a, b in clips), default=0.0)
            longest_share = longest_6h / af_6h if af_6h > 0 else 0.0
            last_end = max((b for _, b in clips), default=np.nan)
            recency = (21600.0 - last_end) if not np.isnan(last_end) else 21600.0
            last_dur = max((b - a for a, b in clips if b == last_end), default=0.0) if not np.isnan(last_end) else 0.0

            hist_m_d = float(np.mean(prior_def_dens)) if prior_def_dens else np.nan
            rows.append({
                "cohort": cohort, "record": record, "patient": f"{cohort}:{patient}",
                "onset_sec": ep_s, "offset_sec": ep_e, "remaining_sec": max(1.0, rem_sec),
                "terminated": term_flag, "event_60m": int(term_flag and rem_sec <= 3600.0),
                "time_60m_sec": min(max(1.0, rem_sec), 3600.0),
                "w6h_burden": burd, "w6h_zero": float(af_6h == 0.0),
                "w6h_log_runs": float(np.log1p(len(clips))),
                "w6h_log_recency": float(np.log1p(recency)),
                "w6h_longest_share_fill": longest_share,
                "log_exact_last_dur": float(np.log1p(last_dur)),
                "has_prior_af": float(n_prior_ep > 0),
                "w6h_density": dens, "w6h_density_fill": dens_fill,
                "hist_mean_density": hist_m_d,
                "n_prior_defined_dens": len(prior_def_dens),
            })
            if not np.isnan(dens):
                prior_def_dens.append(dens)
            n_prior_ep += 1

    return pd.DataFrame(rows)


def main():
    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    # =========================================================================
    # EXPERIMENT 12: Survival & IPCW & PH Evaluation Audit
    # =========================================================================
    print("--- Running Experiment 12: Survival & IPCW Evaluation Audit ---")
    surv_rows = []
    for h_sec, h_lbl in [(900.0, "15m"), (1800.0, "30m"), (3600.0, "60m"), (7200.0, "120m")]:
        for scope, sub in [("ALL", pe), ("IRIDIA", pe[pe["cohort"]=="IRIDIA"]), ("SHDB", pe[pe["cohort"]=="SHDB"]), ("LTAFDB", pe[pe["cohort"]=="LTAFDB"])]:
            y, w, c_ev, raw_s = ipcw_for_horizon(sub["remaining_sec"].to_numpy(float), sub["terminated"].to_numpy(bool), h_sec)
            w_pos = w[w > 0]
            ess = float((w_pos.sum() ** 2) / (len(w_pos) * np.sum(w_pos ** 2))) if len(w_pos) else np.nan
            surv_rows.append({
                "audit_type": "ipcw_diagnostics", "horizon": h_lbl, "cohort": scope,
                "n_episodes": len(sub), "n_events": int(y.sum()), "n_censored_before_h": int(c_ev.sum()),
                "min_km_surv": float(np.min(raw_s)), "floor_hits_005": int(np.sum(raw_s < 0.05)),
                "max_weight": float(np.max(w_pos)) if len(w_pos) else np.nan,
                "p99_weight": float(np.percentile(w_pos, 99)) if len(w_pos) else np.nan,
                "ess_ratio": ess, "notes": "IPCW positivity & effective sample size",
            })

    # Schoenfeld PH test on primary Mundlak Cox model
    d_ph = pe.dropna(subset=["time_60m_sec", "event_60m", "w6h_density", "w6h_burden"]).copy()
    pt_m = d_ph.groupby("patient")[["w6h_density", "w6h_burden"]].transform("mean")
    d_ph["dens_W"] = (d_ph["w6h_density"] - pt_m["w6h_density"]) * 10.0
    d_ph["dens_B"] = pt_m["w6h_density"] * 10.0
    d_ph["burd_W"] = (d_ph["w6h_burden"] - pt_m["w6h_burden"]) * 10.0
    d_ph["burd_B"] = pt_m["w6h_burden"] * 10.0
    cph = CoxPHFitter()
    cph.fit(d_ph[["time_60m_sec", "event_60m", "dens_W", "dens_B", "burd_W", "burd_B", "cohort"]],
            duration_col="time_60m_sec", event_col="event_60m", strata="cohort")
    from lifelines.statistics import proportional_hazard_test
    ph_test = proportional_hazard_test(cph, d_ph[["time_60m_sec", "event_60m", "dens_W", "dens_B", "burd_W", "burd_B", "cohort"]], time_transform="km")
    for var in ["dens_W", "dens_B", "burd_W", "burd_B"]:
        p_val = float(ph_test.summary.loc[var, "p"])
        stat_val = float(ph_test.summary.loc[var, "test_statistic"])
        print(f"Schoenfeld PH test {var}: stat={stat_val:.3f}, p={p_val:.4f}")
        surv_rows.append({
            "audit_type": "schoenfeld_ph_test", "horizon": "60m", "cohort": "ALL_452",
            "n_episodes": len(d_ph), "n_events": int(d_ph["event_60m"].sum()), "n_censored_before_h": 0,
            "min_km_surv": np.nan, "floor_hits_005": 0, "max_weight": stat_val, "p99_weight": p_val,
            "ess_ratio": np.nan, "notes": f"var={var}, stat={stat_val:.3f}, p={p_val:.4f}",
        })
    pd.DataFrame(surv_rows).to_csv(OUT_DIR / "survival_evaluation_audit.csv", index=False)

    # =========================================================================
    # EXPERIMENT 10 & 11: Staged Specification Curve & Common-Support
    # =========================================================================
    print("\n--- Running Experiment 10: Specification Curve ---")
    specs = []

    # 1. Primary baseline (from personalized_episodes.parquet)
    specs.append(("primary_baseline_6m_60m", pe, 3600.0, True))
    specs.append(("horizon_15m", pe, 900.0, False))
    specs.append(("horizon_30m", pe, 1800.0, True))
    specs.append(("horizon_120m", pe, 7200.0, True))
    specs.append(("multirun_ge2_only", pe[pe["w6h_runs"] >= 2].copy(), 3600.0, False))
    specs.append(("excl_D_sat_lt099", pe[pe["w6h_density"].isna() | (pe["w6h_density"] < 0.99)].copy(), 3600.0, False))

    # Rebuilt from canonical rhythm_intervals
    specs.append(("raw_intervals_g0", build_episode_df_from_ri(ri, bridge_sec=0.0), 3600.0, False))
    specs.append(("bridge_5s", build_episode_df_from_ri(ri, bridge_sec=5.0), 3600.0, False))
    specs.append(("bridge_15s", build_episode_df_from_ri(ri, bridge_sec=15.0), 3600.0, False))
    specs.append(("bridge_30s", build_episode_df_from_ri(ri, bridge_sec=30.0), 3600.0, True))
    specs.append(("bridge_60s", build_episode_df_from_ri(ri, bridge_sec=60.0), 3600.0, True))
    specs.append(("sust_term_30s", build_episode_df_from_ri(ri, bridge_sec=0.0, min_nonaf_term_sec=30.0), 3600.0, False))
    specs.append(("sust_term_60s", build_episode_df_from_ri(ri, bridge_sec=0.0, min_nonaf_term_sec=60.0), 3600.0, True))
    specs.append(("sust_term_5m", build_episode_df_from_ri(ri, bridge_sec=0.0, min_nonaf_term_sec=300.0), 3600.0, False))
    specs.append(("confirmed_sinus_only", build_episode_df_from_ri(ri, bridge_sec=0.0, sinus_only=True), 3600.0, True))
    specs.append(("AF_plus_AFL", build_episode_df_from_ri(ri, bridge_sec=0.0, include_afl=True), 3600.0, True))
    specs.append(("landmark_1m", build_episode_df_from_ri(ri, bridge_sec=0.0, landmark_sec=60.0), 3600.0, False))
    specs.append(("landmark_30m", build_episode_df_from_ri(ri, bridge_sec=0.0, landmark_sec=1800.0), 3600.0, False))

    spec_rows = []
    for name, df_s, h_s, do_lgbm in specs:
        df_s = df_s.copy()
        df_s["t_h"] = np.minimum(df_s["remaining_sec"], h_s)
        df_s["ev_h"] = ((df_s["terminated"]) & (df_s["remaining_sec"] <= h_s)).astype(int)
        cox = fit_mundlak_cox(df_s, "t_h", "ev_h")
        ml = eval_loco_bayes_and_lgbm(df_s, horizon_sec=h_s, run_lgbm=do_lgbm)
        row = {
            "spec_name": name, "horizon_sec": h_s,
            "n_episodes": len(df_s), "n_patients": int(df_s["patient"].nunique()),
            **cox, **ml,
        }
        spec_rows.append(row)
        print(f"{name:24s} | n={len(df_s):4d} | HR_W={cox['hr_within']:.3f} HR_B={cox['hr_between']:.3f} | "
              f"Bayes={ml.get('bayes_post_auroc', np.nan):.3f} (d={ml.get('delta_adapt_auroc', np.nan):+.3f}) | "
              f"dDensRel={ml.get('delta_rel_dens_auroc', np.nan):+.3f}")

    pd.DataFrame(spec_rows).to_csv(OUT_DIR / "measurement_specification_results.csv", index=False)

    # Common-support sensitivity: restrict to patients present in bridge_60s AND excl_D_sat
    b60_df = [x[1] for x in specs if x[0] == "bridge_60s"][0]
    common_pts = set(pe.dropna(subset=["w6h_density"])["patient"]) & set(b60_df.dropna(subset=["w6h_density"])["patient"])
    cs_rows = []
    for cname, df_c in [
        ("common_pts_primary", pe[pe["patient"].isin(common_pts)].copy()),
        ("common_pts_bridge_30s", [x[1] for x in specs if x[0] == "bridge_30s"][0]),
        ("common_pts_bridge_60s", b60_df[b60_df["patient"].isin(common_pts)].copy()),
        ("common_pts_sust_60s", [x[1] for x in specs if x[0] == "sust_term_60s"][0]),
    ]:
        df_c = df_c[df_c["patient"].isin(common_pts)].copy()
        df_c["t_h"] = np.minimum(df_c["remaining_sec"], 3600.0)
        df_c["ev_h"] = ((df_c["terminated"]) & (df_c["remaining_sec"] <= 3600.0)).astype(int)
        cox = fit_mundlak_cox(df_c, "t_h", "ev_h")
        ml = eval_loco_bayes_and_lgbm(df_c, horizon_sec=3600.0, run_lgbm=False)
        cs_rows.append({"spec_name": cname, "n_common_patients": len(common_pts), "n_episodes": len(df_c), **cox, **ml})
    pd.DataFrame(cs_rows).to_csv(OUT_DIR / "common_support_sensitivity_results.csv", index=False)
    print("Saved measurement_specification_results.csv, common_support_sensitivity_results.csv, survival_evaluation_audit.csv.")


if __name__ == "__main__":
    main()
