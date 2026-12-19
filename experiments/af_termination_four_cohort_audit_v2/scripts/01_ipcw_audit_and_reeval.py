#!/home/mithunmanivannan/.venv/bin/python3
"""
Audit V2 — Step 2 (Priority 0):
Corrected IPCW Evaluation, Two Independent Reference Implementations (Lifelines & From-Scratch NumPy KM),
10 Mandatory Synthetic Verification Tests, Standard vs Self-Normalized IPCW Brier,
Reevaluation of 3-Cohort OOF, 4-Cohort LOCO, and Frozen Zenodo External Predictions,
and Level A vs Level B (recomputed G(t)) Patient-Clustered Bootstrap Inference.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
import statsmodels.api as sm

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
BASE_BENCH = ROOT / "experiments/af_termination_survival_benchmark"
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
AUD = ROOT / "experiments/af_termination_four_cohort_audit_v2"
RES = AUD / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
AUD_LOCAL = ZDIR / "four_cohort_audit_v2_local"

HORIZON = 3600.0
CORE_ARMS = ["A1_Burden", "A2_Burden_Density", "A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]


# =============================================================================
# 1. INDEPENDENT IPCW EVALUATORS (LEGACY vs CORRECTED A [lifelines] vs CORRECTED B [from-scratch])
# =============================================================================
def legacy_buggy_ipcw(t_sec: np.ndarray, ev: np.ndarray, horizon: float = HORIZON, floor: float = 0.05):
    """Reproduces the legacy flawed implementation truncating t_arr to min(t, h) BEFORE fitting KM."""
    t_arr = np.asarray(t_sec, dtype=float)
    e_arr = np.asarray(ev, dtype=int)
    cens_ev = (1 - e_arr).astype(int)
    known = ((e_arr == 1) & (t_arr <= horizon)) | (t_arr >= horizon - 1e-6)
    y_h = ((e_arr == 1) & (t_arr <= horizon)).astype(float)
    if np.sum(cens_ev) == 0:
        return known, y_h, np.where(known, 1.0, 0.0)
    kmc = KaplanMeierFitter().fit(np.minimum(t_arr, horizon), event_observed=cens_ev)
    t_evals = np.where((e_arr == 1) & (t_arr <= horizon), np.minimum(t_arr, horizon), horizon)
    w = np.zeros(len(t_arr), dtype=float)
    if np.any(known):
        uniq_t, inv = np.unique(t_evals[known], return_inverse=True)
        g_vals = np.maximum(floor, np.asarray(kmc.survival_function_at_times(uniq_t).to_numpy(), dtype=float))
        w[known] = 1.0 / g_vals[inv]
    return known, y_h, w


def corrected_ipcw_B_numpy(
    t_sec: np.ndarray,
    ev: np.ndarray,
    horizon: float = HORIZON,
    floor: float = 0.05,
    tie_eps: float = 1e-9,
):
    """
    Independent from-scratch NumPy Kaplan-Meier censoring estimator G(t) on UNTRUNCATED follow-up times:
    - Censoring event indicator: c_i = 1 - ev_i (at original t_i; NEVER truncated at horizon!).
    - At tied event & censoring time t: failure precedes censoring, so at-risk set at t for censoring excludes nothing,
      and cases at t_i use left-limit G(t_i^-) = prod_{u < t_i} (1 - d_c(u)/n(u)).
    - Cases: (ev == 1) & (t <= horizon) -> Y = 1, w = 1 / max(floor, G(t_i^-)).
    - Controls: (t > horizon) [plus admin boundary: (ev == 0) & (t == horizon)? Strictly T > h uses > horizon;
      for boundary t == h & ev == 0, outcome is known persisted up to h, evaluated at G(h^-)].
      Using t > horizon + (ev == 0 & t == horizon): documented administrative censoring boundary convention.
    - Unknown: (ev == 0) & (t < horizon) -> w = 0.
    """
    t = np.asarray(t_sec, dtype=float)
    e = np.asarray(ev, dtype=int)
    c = (1 - e).astype(int)
    n = len(t)

    # Vectorized exact KM censoring jump times on untruncated t
    uniq_t, inv = np.unique(t, return_inverse=True)
    tot_at_t = np.bincount(inv)
    cens_at_t = np.bincount(inv, weights=c)
    at_risk = float(n) - np.r_[0.0, np.cumsum(tot_at_t)[:-1].astype(float)]
    jmask = (cens_at_t > 0.0) & (at_risk > 0.0)
    c_times = uniq_t[jmask]
    g_after = np.cumprod(1.0 - cens_at_t[jmask] / at_risk[jmask])

    is_case = (e == 1) & (t <= horizon)
    is_ctrl_gt = t > horizon
    is_ctrl_at_h = (e == 0) & (t == horizon)
    known = is_case | is_ctrl_gt | is_ctrl_at_h
    y_h = is_case.astype(float)

    w = np.zeros(n, dtype=float)
    if len(c_times) == 0:
        w[known] = 1.0
        return known, y_h, w

    idx_r = int(np.searchsorted(c_times, horizon, side="right")) - 1
    g_h_right = max(floor, 1.0 if idx_r < 0 else float(g_after[idx_r]))
    idx_l = int(np.searchsorted(c_times, horizon, side="left")) - 1
    g_h_left = max(floor, 1.0 if idx_l < 0 else float(g_after[idx_l]))

    if np.any(is_case):
        ic_idx = np.searchsorted(c_times, t[is_case], side="left") - 1
        gv = np.where(ic_idx < 0, 1.0, g_after[np.maximum(ic_idx, 0)])
        w[is_case] = 1.0 / np.maximum(floor, gv)
    if np.any(is_ctrl_gt):
        w[is_ctrl_gt] = 1.0 / g_h_right
    if np.any(is_ctrl_at_h):
        w[is_ctrl_at_h] = 1.0 / g_h_left
    return known, y_h, w


def corrected_ipcw_A_lifelines(t_sec: np.ndarray, ev: np.ndarray, horizon: float = HORIZON, floor: float = 0.05):
    """Lifelines KaplanMeierFitter implementation on UNTRUNCATED t_sec with left-limit G(t^-) for cases."""
    t = np.asarray(t_sec, dtype=float)
    e = np.asarray(ev, dtype=int)
    c = (1 - e).astype(int)
    is_case = (e == 1) & (t <= horizon)
    is_ctrl_gt = t > horizon
    is_ctrl_at_h = (e == 0) & (t == horizon)
    known = is_case | is_ctrl_gt | is_ctrl_at_h
    y_h = is_case.astype(float)
    if np.sum(c) == 0:
        return known, y_h, np.where(known, 1.0, 0.0)

    kmc = KaplanMeierFitter().fit(t, event_observed=c)
    uniq = np.sort(np.unique(t))
    diffs = np.diff(uniq)
    eps = 0.25 * float(np.min(diffs[diffs > 0])) if np.any(diffs > 0) else 1e-6
    eps = min(eps, 1e-6)

    w = np.zeros(len(t), dtype=float)
    if np.any(is_case):
        q_cases = np.maximum(0.0, t[is_case] - eps)
        # If t == 0, left-limit is 1.0
        uc, inv = np.unique(q_cases, return_inverse=True)
        g_vals = np.where(t[is_case][np.unique(q_cases, return_index=True)[1]] <= 0.0, 1.0, np.asarray(kmc.survival_function_at_times(uc).to_numpy(), dtype=float))
        # Re-evaluate safely elementwise on unique query times
        g_map = {float(qv): (1.0 if qv <= 0.0 and np.min(t[is_case]) <= 0.0 else max(floor, float(kmc.survival_function_at_times([qv]).iloc[0]))) for qv in uc}
        # Cleaner: handle exact t==0 separately
        for i in np.flatnonzero(is_case):
            gv = 1.0 if t[i] <= 0.0 else float(kmc.predict(t[i] - eps))
            w[i] = 1.0 / max(floor, gv)
    if np.any(is_ctrl_gt):
        gh = max(floor, float(kmc.predict(horizon)))
        w[is_ctrl_gt] = 1.0 / gh
    if np.any(is_ctrl_at_h):
        ghm = 1.0 if horizon <= 0.0 else max(floor, float(kmc.predict(horizon - eps)))
        w[is_ctrl_at_h] = 1.0 / ghm
    return known, y_h, w


def fast_weighted_auroc_and_briers(y_all: np.ndarray, w_all: np.ndarray, p_all: np.ndarray):
    """Compute tie-aware IPCW AUROC, Standard IPCW Brier (denom N_total), and Self-Normalized IPCW Brier (denom sum w)."""
    n_tot = float(len(y_all))
    m = w_all > 0
    if m.sum() < 2:
        return np.nan, np.nan, np.nan
    yc, wc, pc = y_all[m], w_all[m], np.clip(p_all[m], 1e-4, 1.0 - 1e-4)
    sq_err = wc * ((yc - pc) ** 2)
    brier_std = float(np.sum(sq_err) / n_tot)
    brier_norm = float(np.sum(sq_err) / np.sum(wc))
    pos = yc > 0.5
    tot_pos = float(np.sum(wc[pos]))
    tot_neg = float(np.sum(wc[~pos]))
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return np.nan, brier_std, brier_norm
    order = np.argsort(-pc, kind="mergesort")
    p_s = pc[order]
    wp = np.where(yc[order] > 0.5, wc[order], 0.0)
    wn = np.where(yc[order] <= 0.5, wc[order], 0.0)
    tie_ends = np.r_[np.flatnonzero(np.diff(p_s) != 0), len(p_s) - 1]
    tp_cum = np.cumsum(wp)[tie_ends]
    fp_cum = np.cumsum(wn)[tie_ends]
    auc = float(np.trapezoid(np.r_[0.0, tp_cum], np.r_[0.0, fp_cum]) / (tot_pos * tot_neg))
    return auc, brier_std, brier_norm


def eval_cal(y_all: np.ndarray, w_all: np.ndarray, p_all: np.ndarray):
    m = w_all > 0
    if m.sum() < 10 or len(np.unique(y_all[m])) < 2:
        return {"mean_obs": np.nan, "mean_pred": np.nan, "cal_in_large": np.nan, "cal_logit_int": np.nan, "cal_slope": np.nan}
    yc, wc, pc = y_all[m], w_all[m], np.clip(p_all[m], 1e-4, 1.0 - 1e-4)
    mo = float(np.average(yc, weights=wc))
    mp_v = float(np.average(pc, weights=wc))
    lp = np.log(pc / (1.0 - pc))
    c_int = c_slp = np.nan
    try:
        c_int = float(sm.GLM(yc, np.ones((len(yc), 1)), family=sm.families.Binomial(), freq_weights=wc, offset=lp).fit().params[0])
    except Exception:
        pass
    try:
        c_slp = float(sm.GLM(yc, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=wc).fit().params[1])
    except Exception:
        pass
    return {"mean_obs": mo, "mean_pred": mp_v, "cal_in_large": mo - mp_v, "cal_logit_int": c_int, "cal_slope": c_slp}


# =============================================================================
# 2. MANDATORY 10 SYNTHETIC VERIFICATION TESTS
# =============================================================================
def run_synthetic_suite():
    rows = []

    def check(name, t, e, p, h=10.0, check_fn=None):
        ka, ya, wa = corrected_ipcw_A_lifelines(t, e, horizon=h)
        kb, yb, wb = corrected_ipcw_B_numpy(t, e, horizon=h)
        kl, yl, wl = legacy_buggy_ipcw(t, e, horizon=h)
        max_ab = float(np.max(np.abs(wa - wb)))
        auc_b, bstd_b, bnorm_b = fast_weighted_auroc_and_briers(yb, wb, p)
        auc_l, bstd_l, bnorm_l = fast_weighted_auroc_and_briers(yl, wl, p)
        extra_ok = True if check_fn is None else bool(check_fn(wa, wb, wl, ya, yb, auc_b, bstd_b, bnorm_b))
        rows.append({
            "test_case": name,
            "n": len(t),
            "max_abs_diff_A_vs_B": max_ab,
            "max_abs_diff_B_vs_legacy": float(np.max(np.abs(wb - wl))),
            "sum_w_corrected": float(np.sum(wb)),
            "sum_w_legacy": float(np.sum(wl)),
            "auroc_corrected": auc_b,
            "brier_std_corrected": bstd_b,
            "brier_norm_corrected": bnorm_b,
            "passed": (max_ab <= 1e-10) and extra_ok,
        })

    # 1. No censoring
    check("01_no_censoring", np.array([2., 5., 12., 15.]), np.array([1, 1, 1, 0]), np.array([0.8, 0.7, 0.3, 0.2]),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.allclose(wb, np.ones(4)))
    # 2. Censoring before horizon
    check("02_censoring_before_horizon", np.array([2., 5., 12., 15.]), np.array([1, 0, 1, 0]), np.array([0.9, 0.6, 0.4, 0.2]),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.isclose(wb[1], 0.0) and np.isclose(wb[2], 1.5) and np.isclose(wb[3], 1.5))
    # 3. Censoring after horizon (CRITICAL: legacy moves to h and shrinks G(h)!)
    check("03_censoring_after_horizon", np.array([2., 12., 15., 20.]), np.array([1, 0, 0, 1]), np.array([0.8, 0.3, 0.2, 0.1]),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.allclose(wb, np.ones(4)) and not np.allclose(wl, np.ones(4)))
    # 4. Censoring exactly at horizon
    check("04_censoring_at_horizon", np.array([4., 10., 14., 18.]), np.array([1, 0, 1, 0]), np.array([0.8, 0.4, 0.2, 0.1]),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.isclose(wb[1], 1.0))
    # 5. Termination exactly at horizon
    check("05_termination_at_horizon", np.array([3., 10., 14., 18.]), np.array([1, 1, 0, 1]), np.array([0.9, 0.7, 0.3, 0.2]),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.isclose(yb[1], 1.0) and np.allclose(wb, np.ones(4)))
    # 6. Simultaneous termination and censoring at same t <= h
    check("06_simultaneous_event_and_cens_ties", np.array([5., 5., 12., 15.]), np.array([1, 0, 1, 0]), np.array([0.8, 0.5, 0.3, 0.2]),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.isclose(wb[0], 1.0) and np.isclose(wb[1], 0.0) and np.isclose(wb[2], 1.0 / 0.75))
    # 7. All-positive or all-negative outcomes
    check("07_all_positive", np.array([2., 4., 6., 8.]), np.array([1, 1, 1, 1]), np.array([0.9, 0.8, 0.7, 0.6]),
          check_fn=lambda wa, wb, wl, ya, yb, auc, *_: np.isnan(auc))
    # 8. Extreme censoring probability floored cleanly
    check("08_extreme_censoring_floor", np.concatenate([np.full(19, 3.0), np.array([15.0])]), np.concatenate([np.zeros(19, dtype=int), np.array([1])]), np.full(20, 0.3),
          check_fn=lambda wa, wb, wl, ya, yb, *_: np.isclose(wb[-1], 20.0))
    # 9. Repeated predictions & AUROC ties
    check("09_repeated_preds_ties", np.array([2., 4., 12., 15.]), np.array([1, 1, 0, 0]), np.array([0.5, 0.5, 0.5, 0.5]),
          check_fn=lambda wa, wb, wl, ya, yb, auc, *_: np.isclose(auc, 0.5))

    # 10. CRITICAL Regression Test: Moving censoring from 2h (7200s) -> 3h (10800s) MUST NOT change 1h (3600s) weights!
    t_2h = np.array([600., 1800., 7200., 7200., 15000.])
    t_3h = np.array([600., 1800., 10800., 10800., 15000.])
    ev_r = np.array([1, 0, 0, 0, 1])
    _, _, w2 = corrected_ipcw_B_numpy(t_2h, ev_r, horizon=3600.0)
    _, _, w3 = corrected_ipcw_B_numpy(t_3h, ev_r, horizon=3600.0)
    _, _, wl2 = legacy_buggy_ipcw(t_2h, ev_r, horizon=3600.0)
    inv_diff = float(np.max(np.abs(w2 - w3)))
    rows.append({
        "test_case": "10_post_horizon_censoring_invariance_2h_vs_3h",
        "n": 5, "max_abs_diff_A_vs_B": inv_diff, "max_abs_diff_B_vs_legacy": float(np.max(np.abs(w2 - wl2))),
        "sum_w_corrected": float(np.sum(w2)), "sum_w_legacy": float(np.sum(wl2)),
        "auroc_corrected": np.nan, "brier_std_corrected": np.nan, "brier_norm_corrected": np.nan,
        "passed": (inv_diff == 0.0) and (float(np.max(np.abs(w2 - wl2))) > 0.1),
    })

    syn_df = pd.DataFrame(rows)
    syn_df.to_csv(RES / "ipcw_synthetic_verification.csv", index=False)
    assert syn_df["passed"].all(), f"Synthetic IPCW test failed:\n{syn_df[~syn_df['passed']]}"
    print("All 10 synthetic IPCW verification tests PASSED (max |A - B| = {:.2e}).".format(syn_df["max_abs_diff_A_vs_B"].max()))
    return syn_df


# =============================================================================
# 3. LEVEL A vs LEVEL B BOOTSTRAP (RECOMPUTED G(t), ALL CLUSTERS, STRICT 4-COHORT)
# =============================================================================
def bootstrap_single_cohort(
    t_sec: np.ndarray,
    ev: np.ndarray,
    pts: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 2026,
    floor: float = 0.05,
):
    """Compare Level A (fixed corrected IPCW) vs Level B (recomputed G(t) retaining censored-before-h, new cluster IDs)."""
    _, ya, wa = corrected_ipcw_B_numpy(t_sec, ev, HORIZON, floor=floor)
    _, yb_l, wb_l = legacy_buggy_ipcw(t_sec, ev, HORIZON, floor=floor)
    auc_leg, _, bri_leg_n = fast_weighted_auroc_and_briers(yb_l, wb_l, pa)
    auc_cor, bri_std, bri_norm = fast_weighted_auroc_and_briers(ya, wa, pa)
    cal_c = eval_cal(ya, wa, pa)

    uniq_pts = np.unique(pts)
    pt_idx_all = [np.flatnonzero(pts == u) for u in uniq_pts]
    n_pts = len(uniq_pts)

    rng = np.random.default_rng(seed)
    a_aucs, b_aucs, b_bris = [], [], []
    a_da, b_da, b_db = [], [], []
    n_invalid_b = 0

    for _ in range(n_boot):
        draw = rng.integers(0, n_pts, size=n_pts)
        # Retaining ALL episodes (incl. censored before h) and recomputing IPCW G(t) for Level B
        idx_full = np.concatenate([pt_idx_all[j] for j in draw])
        # Level A uses fixed weights wa
        aa, _, _ = fast_weighted_auroc_and_briers(ya[idx_full], wa[idx_full], pa[idx_full])
        # Level B recomputes G(t) on the bootstrap sample
        _, y_rep, w_rep = corrected_ipcw_B_numpy(t_sec[idx_full], ev[idx_full], HORIZON, floor=floor)
        ab, b_s, _ = fast_weighted_auroc_and_briers(y_rep, w_rep, pa[idx_full])
        if np.isfinite(aa):
            a_aucs.append(aa)
        if np.isfinite(ab):
            b_aucs.append(ab); b_bris.append(b_s)
        else:
            n_invalid_b += 1
        if pb is not None:
            if np.isfinite(aa):
                aab, _, _ = fast_weighted_auroc_and_briers(ya[idx_full], wa[idx_full], pb[idx_full])
                if np.isfinite(aab):
                    a_da.append(aab - aa)
            if np.isfinite(ab):
                abb, b_sb, _ = fast_weighted_auroc_and_briers(y_rep, w_rep, pb[idx_full])
                if np.isfinite(abb):
                    b_da.append(abb - ab); b_db.append(b_sb - b_s)

    out = {
        "auroc_legacy": auc_leg,
        "brier_legacy_norm": bri_leg_n,
        "auroc_corrected": auc_cor,
        "brier_std_corrected": bri_std,
        "brier_norm_corrected": bri_norm,
        "delta_auroc_cor_minus_leg": auc_cor - auc_leg,
        "levelA_auroc_ci_lo": float(np.percentile(a_aucs, 2.5)) if a_aucs else np.nan,
        "levelA_auroc_ci_hi": float(np.percentile(a_aucs, 97.5)) if a_aucs else np.nan,
        "levelB_auroc_ci_lo": float(np.percentile(b_aucs, 2.5)) if b_aucs else np.nan,
        "levelB_auroc_ci_hi": float(np.percentile(b_aucs, 97.5)) if b_aucs else np.nan,
        "levelB_brier_std_ci_lo": float(np.percentile(b_bris, 2.5)) if b_bris else np.nan,
        "levelB_brier_std_ci_hi": float(np.percentile(b_bris, 97.5)) if b_bris else np.nan,
        "n_valid_boot_B": len(b_aucs),
        "invalid_boot_frac_B": float(n_invalid_b / n_boot),
        **cal_c,
    }
    if pb is not None:
        auc_cor_b, bstd_b, bnorm_b = fast_weighted_auroc_and_briers(ya, wa, pb)
        out.update({
            "auroc_b_corrected": auc_cor_b,
            "delta_auroc_corrected": auc_cor_b - auc_cor,
            "delta_brier_std_corrected": bstd_b - bri_std,
            "levelA_delta_ci_lo": float(np.percentile(a_da, 2.5)) if a_da else np.nan,
            "levelA_delta_ci_hi": float(np.percentile(a_da, 97.5)) if a_da else np.nan,
            "levelB_delta_ci_lo": float(np.percentile(b_da, 2.5)) if b_da else np.nan,
            "levelB_delta_ci_hi": float(np.percentile(b_da, 97.5)) if b_da else np.nan,
            "boot_prop_delta_auroc_gt0": float(np.mean(np.array(b_da) > 0.0)) if b_da else np.nan,
        })
    return out


def bootstrap_macro_loco(
    df_all: pd.DataFrame,
    pa: np.ndarray,
    pb: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 2026,
    floor: float = 0.05,
):
    """Strict cohort-stratified patient-clustered Level B bootstrap requiring ALL cohorts finite (no silent nanmean)."""
    cohs = sorted(df_all["cohort"].unique())
    t_all = np.maximum(df_all["remaining_sec"].to_numpy(dtype=float), 1e-3)
    ev_all = df_all["terminated"].to_numpy(dtype=int)
    pts_all = df_all["patient_id"].to_numpy()

    coh_pt_idx = {}
    ya_all = np.zeros(len(df_all)); wa_all = np.zeros(len(df_all)); wl_all = np.zeros(len(df_all)); yl_all = np.zeros(len(df_all))
    aucs_c, bris_std_c, bris_norm_c, aucs_l, bris_l = [], [], [], [], []
    aucs_cb, bris_std_cb = [], []

    for c in cohs:
        cm = (df_all["cohort"] == c).to_numpy()
        _, y_c, w_c = corrected_ipcw_B_numpy(t_all[cm], ev_all[cm], HORIZON, floor=floor)
        _, y_cl, w_cl = legacy_buggy_ipcw(t_all[cm], ev_all[cm], HORIZON, floor=floor)
        ya_all[cm] = y_c; wa_all[cm] = w_c; yl_all[cm] = y_cl; wl_all[cm] = w_cl
        ac, bsc, bnc = fast_weighted_auroc_and_briers(y_c, w_c, pa[cm])
        al, _, bnl = fast_weighted_auroc_and_briers(y_cl, w_cl, pa[cm])
        aucs_c.append(ac); bris_std_c.append(bsc); bris_norm_c.append(bnc); aucs_l.append(al); bris_l.append(bnl)
        if pb is not None:
            acb, bscb, _ = fast_weighted_auroc_and_briers(y_c, w_c, pb[cm])
            aucs_cb.append(acb); bris_std_cb.append(bscb)
        idx_c = np.flatnonzero(cm)
        pts_c = pts_all[idx_c]
        coh_pt_idx[c] = [idx_c[pts_c == u] for u in np.unique(pts_c)]

    # Pooled estimates
    ap_c, bps_c, bpn_c = fast_weighted_auroc_and_briers(ya_all, wa_all, pa)
    ap_l, _, _ = fast_weighted_auroc_and_briers(yl_all, wl_all, pa)

    rng = np.random.default_rng(seed)
    ma_list, mb_list, d_ma_list, d_mb_list = [], [], [], []
    n_invalid = 0
    for _ in range(n_boot):
        c_aucs_a, c_bris_a, c_aucs_b, c_bris_b = [], [], [], []
        ok = True
        for c in cohs:
            pl = coh_pt_idx[c]
            draw = rng.integers(0, len(pl), size=len(pl))
            idx_c = np.concatenate([pl[j] for j in draw])
            _, y_r, w_r = corrected_ipcw_B_numpy(t_all[idx_c], ev_all[idx_c], HORIZON, floor=floor)
            aa, bs_a, _ = fast_weighted_auroc_and_briers(y_r, w_r, pa[idx_c])
            if not np.isfinite(aa):
                ok = False
                break
            c_aucs_a.append(aa); c_bris_a.append(bs_a)
            if pb is not None:
                ab, bs_b, _ = fast_weighted_auroc_and_briers(y_r, w_r, pb[idx_c])
                if not np.isfinite(ab):
                    ok = False
                    break
                c_aucs_b.append(ab); c_bris_b.append(bs_b)
        if not ok:
            n_invalid += 1
            continue
        ma_r = float(np.mean(c_aucs_a)); mb_r = float(np.mean(c_bris_a))
        ma_list.append(ma_r); mb_list.append(mb_r)
        if pb is not None:
            d_ma_list.append(float(np.mean(c_aucs_b)) - ma_r)
            d_mb_list.append(float(np.mean(c_bris_b)) - mb_r)

    cal_p = eval_cal(ya_all, wa_all, pa)
    out = {
        "n_cohorts": len(cohs),
        "macro_auroc_legacy": float(np.mean(aucs_l)),
        "macro_brier_legacy_norm": float(np.mean(bris_l)),
        "macro_auroc_corrected": float(np.mean(aucs_c)),
        "macro_brier_std_corrected": float(np.mean(bris_std_c)),
        "macro_brier_norm_corrected": float(np.mean(bris_norm_c)),
        "delta_macro_auroc_cor_minus_leg": float(np.mean(aucs_c) - np.mean(aucs_l)),
        "pooled_auroc_legacy": ap_l,
        "pooled_auroc_corrected": ap_c,
        "pooled_brier_std_corrected": bps_c,
        "pooled_brier_norm_corrected": bpn_c,
        "levelB_macro_auroc_ci_lo": float(np.percentile(ma_list, 2.5)) if ma_list else np.nan,
        "levelB_macro_auroc_ci_hi": float(np.percentile(ma_list, 97.5)) if ma_list else np.nan,
        "levelB_macro_brier_std_ci_lo": float(np.percentile(mb_list, 2.5)) if mb_list else np.nan,
        "levelB_macro_brier_std_ci_hi": float(np.percentile(mb_list, 97.5)) if mb_list else np.nan,
        "n_valid_boot_B": len(ma_list),
        "invalid_boot_frac_B": float(n_invalid / n_boot),
        **{f"cal_{k}": v for k, v in cal_p.items()},
    }
    for c, ac, bsc in zip(cohs, aucs_c, bris_std_c):
        out[f"auroc_{c}_corrected"] = ac
        out[f"brier_std_{c}_corrected"] = bsc
    if pb is not None:
        out.update({
            "macro_auroc_b_corrected": float(np.mean(aucs_cb)),
            "delta_macro_auroc_corrected": float(np.mean(aucs_cb) - np.mean(aucs_c)),
            "delta_macro_brier_std_corrected": float(np.mean(bris_std_cb) - np.mean(bris_std_c)),
            "levelB_delta_ci_lo": float(np.percentile(d_ma_list, 2.5)) if d_ma_list else np.nan,
            "levelB_delta_ci_hi": float(np.percentile(d_ma_list, 97.5)) if d_ma_list else np.nan,
            "levelB_delta_brier_ci_lo": float(np.percentile(d_mb_list, 2.5)) if d_mb_list else np.nan,
            "levelB_delta_brier_ci_hi": float(np.percentile(d_mb_list, 97.5)) if d_mb_list else np.nan,
            "boot_prop_delta_auroc_gt0": float(np.mean(np.array(d_ma_list) > 0.0)) if d_ma_list else np.nan,
        })
    return out


def main():
    run_synthetic_suite()

    # Load manifests & all stored predictions
    man3 = pd.read_parquet(BASE_BENCH / "results/canonical_episode_manifest.parquet").reset_index(drop=True)
    man3["patient_id"] = man3["patient"]  # already cohort:patient
    oof3_core = pd.read_parquet(BASE_BENCH / "results/oof_predictions_core.parquet")
    oof3_pfn = pd.read_parquet(BASE_BENCH / "results/oof_predictions_survivalpfn.parquet")
    oof3_all = pd.concat([oof3_core, oof3_pfn], ignore_index=True)

    man4 = pd.read_parquet(EXT_LOCAL / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    zen_st = pd.read_parquet(EXT_LOCAL / "manifest_zenodo_strict_gap10s.parquet").reset_index(drop=True)
    oof4_core = pd.read_parquet(EXT_LOCAL / "four_cohort_loco_oof_predictions.parquet")
    zen_core = pd.read_parquet(EXT_LOCAL / "zenodo_external_predictions_core.parquet")
    pfn_new = pd.read_parquet(AUD_LOCAL / "survivalpfn_4cohort_and_zenodo_preds.parquet")

    # Merge M23_SurvivalPFN cleanly into 4-cohort LOCO & Zenodo External
    pfn_4 = pfn_new[pfn_new["eval_type"] == "four_cohort_loco"][["model", "arm", "cohort", "patient_id", "episode_id", "p_60m"]]
    pfn_z = pfn_new[pfn_new["eval_type"] == "zenodo_external_strict"][["model", "arm", "patient_id", "episode_id", "p_60m"]].assign(eval_regime="zen_strict_gap10s")
    oof4_all = pd.concat([oof4_core, pfn_4], ignore_index=True)
    zen_all = pd.concat([zen_core, pfn_z], ignore_index=True)

    # Assert A vs B agreement on real cohorts
    for lbl, df_c in [("3coh_full", man3), ("4coh_full", man4), ("zenodo_strict", zen_st)]:
        tc = np.maximum(df_c["remaining_sec"].to_numpy(float), 1e-3)
        ec = df_c["terminated"].to_numpy(int)
        _, _, wa = corrected_ipcw_A_lifelines(tc, ec, HORIZON)
        _, _, wb = corrected_ipcw_B_numpy(tc, ec, HORIZON)
        assert np.max(np.abs(wa - wb)) <= 1e-10, f"A vs B mismatch on {lbl}"
    print("Verified Evaluator A (lifelines) == Evaluator B (from-scratch NumPy) within 1e-10 on all real cohorts.")

    comp_rows = []
    prim_rows = []
    con_rows = []
    boot_rows = []

    # 1. Reevaluate 3-Cohort LOCO (n=618, 201 pts)
    loco3 = oof3_all[oof3_all["validation"] == "LOCO"]
    for (mname, arm), grp in loco3.groupby(["model", "arm"]):
        if arm not in CORE_ARMS:
            continue
        p_arr = np.full(len(man3), np.nan)
        p_arr[grp["row_idx"].to_numpy(int)] = grp["p_pred"].to_numpy(float)
        res = bootstrap_macro_loco(man3, p_arr, n_boot=2000, seed=2026)
        row = {"benchmark": "3Cohort_LOCO", "model": mname, "arm": arm, "n_episodes": len(man3), "n_patients": int(man3["patient_id"].nunique()), **res}
        comp_rows.append(row); prim_rows.append(row)

    # 2. Reevaluate 4-Cohort LOCO (n=734, 217 pts)
    for (mname, arm), grp in oof4_all.groupby(["model", "arm"]):
        pmap = dict(zip(grp["episode_id"], grp["p_60m"]))
        p_arr = man4["episode_id"].map(pmap).to_numpy(float)
        res = bootstrap_macro_loco(man4, p_arr, n_boot=2000, seed=2026)
        row = {"benchmark": "4Cohort_LOCO", "model": mname, "arm": arm, "n_episodes": len(man4), "n_patients": int(man4["patient_id"].nunique()), **res}
        comp_rows.append(row); prim_rows.append(row)

    # 3. Reevaluate Frozen Zenodo External (n=116, 16 pts)
    tz = np.maximum(zen_st["remaining_sec"].to_numpy(float), 1e-3)
    ez = zen_st["terminated"].to_numpy(int)
    pz_pts = zen_st["patient_id"].to_numpy()
    for (mname, arm), grp in zen_all.groupby(["model", "arm"]):
        pmap = dict(zip(grp["episode_id"], grp["p_60m"]))
        p_arr = zen_st["episode_id"].map(pmap).to_numpy(float)
        res = bootstrap_single_cohort(tz, ez, pz_pts, p_arr, n_boot=2000, seed=2026)
        row = {"benchmark": "Zenodo_External_Strict", "model": mname, "arm": arm, "n_episodes": len(zen_st), "n_patients": int(zen_st["patient_id"].nunique()), **res}
        comp_rows.append(row); prim_rows.append(row)

    # 4. Paired contrasts under corrected IPCW Level B across all 3 benchmarks
    pairs = [("A5_ConvHistory_Pers", "A3_ConvHistory", "A5_minus_A3"),
             ("A6_Pers_Density", "A5_ConvHistory_Pers", "A6_minus_A5"),
             ("A4_ConvHistory_Density", "A3_ConvHistory", "A4_minus_A3")]

    for mname in sorted(set(oof3_all["model"])):
        sub3 = loco3[loco3["model"] == mname]
        for arm_b, arm_a, cname in pairs:
            ga, gb = sub3[sub3["arm"] == arm_a], sub3[sub3["arm"] == arm_b]
            if len(ga) == 0 or len(gb) == 0:
                continue
            pa = np.zeros(len(man3)); pa[ga["row_idx"].to_numpy(int)] = ga["p_pred"].to_numpy(float)
            pb = np.zeros(len(man3)); pb[gb["row_idx"].to_numpy(int)] = gb["p_pred"].to_numpy(float)
            con_rows.append({"benchmark": "3Cohort_LOCO", "model": mname, "contrast": cname, **bootstrap_macro_loco(man3, pa, pb, n_boot=2000, seed=2026)})

    for mname in sorted(set(oof4_all["model"])):
        sub4 = oof4_all[oof4_all["model"] == mname]
        for arm_b, arm_a, cname in pairs:
            ga, gb = sub4[sub4["arm"] == arm_a], sub4[sub4["arm"] == arm_b]
            if len(ga) == 0 or len(gb) == 0:
                continue
            pa = man4["episode_id"].map(dict(zip(ga["episode_id"], ga["p_60m"]))).to_numpy(float)
            pb = man4["episode_id"].map(dict(zip(gb["episode_id"], gb["p_60m"]))).to_numpy(float)
            con_rows.append({"benchmark": "4Cohort_LOCO", "model": mname, "contrast": cname, **bootstrap_macro_loco(man4, pa, pb, n_boot=2000, seed=2026)})

    for mname in sorted(set(zen_all["model"])):
        subz = zen_all[zen_all["model"] == mname]
        for arm_b, arm_a, cname in pairs:
            ga, gb = subz[subz["arm"] == arm_a], subz[subz["arm"] == arm_b]
            if len(ga) == 0 or len(gb) == 0:
                continue
            pa = zen_st["episode_id"].map(dict(zip(ga["episode_id"], ga["p_60m"]))).to_numpy(float)
            pb = zen_st["episode_id"].map(dict(zip(gb["episode_id"], gb["p_60m"]))).to_numpy(float)
            con_rows.append({"benchmark": "Zenodo_External_Strict", "model": mname, "contrast": cname, **bootstrap_single_cohort(tz, ez, pz_pts, pa, pb, n_boot=2000, seed=2026)})

    # 5. Bootstrap floor sensitivity & seed stability (Level A vs Level B) on M17 & M23
    for fl in [0.01, 0.05, 0.10]:
        for sd in [2026, 2027]:
            for mname in ["M17_LogisticHazard", "M23_SurvivalPFN"]:
                ga = zen_all[(zen_all["model"] == mname) & (zen_all["arm"] == "A3_ConvHistory")]
                gb = zen_all[(zen_all["model"] == mname) & (zen_all["arm"] == "A5_ConvHistory_Pers")]
                pa = zen_st["episode_id"].map(dict(zip(ga["episode_id"], ga["p_60m"]))).to_numpy(float)
                pb = zen_st["episode_id"].map(dict(zip(gb["episode_id"], gb["p_60m"]))).to_numpy(float)
                r = bootstrap_single_cohort(tz, ez, pz_pts, pa, pb, n_boot=2000, seed=sd, floor=fl)
                boot_rows.append({"benchmark": "Zenodo_External_Strict", "model": mname, "contrast": "A5_minus_A3", "floor": fl, "seed": sd, **r})

    pd.DataFrame(comp_rows).to_csv(RES / "original_vs_corrected_metrics.csv", index=False)
    pd.DataFrame(prim_rows).to_csv(RES / "corrected_primary_predictive_results.csv", index=False)
    pd.DataFrame(con_rows).to_csv(RES / "corrected_paired_contrasts.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(RES / "bootstrap_levels_comparison.csv", index=False)

    print("\n=== ORIGINAL (LEGACY IPCW) vs CORRECTED IPCW SUMMARY (M17 & M23) ===")
    cdf = pd.DataFrame(comp_rows)
    show = cdf[(cdf["model"].isin(["M17_LogisticHazard", "M23_SurvivalPFN"])) & (cdf["arm"].isin(["A3_ConvHistory", "A5_ConvHistory_Pers", "A6_Pers_Density"]))]
    for _, r in show.iterrows():
        leg_a = r.get("macro_auroc_legacy", r.get("auroc_legacy", np.nan))
        cor_a = r.get("macro_auroc_corrected", r.get("auroc_corrected", np.nan))
        b_std = r.get("macro_brier_std_corrected", r.get("brier_std_corrected", np.nan))
        b_nrm = r.get("macro_brier_norm_corrected", r.get("brier_norm_corrected", np.nan))
        print(f"{r['benchmark']:22s} | {r['model']:18s} | {r['arm']:22s} | leg={leg_a:.4f} cor={cor_a:.4f} (d={cor_a-leg_a:+.5f}) | B_std={b_std:.4f} B_nrm={b_nrm:.4f}")


if __name__ == "__main__":
    main()
