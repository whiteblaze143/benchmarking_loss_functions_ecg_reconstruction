from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


# ==============================================================================
# 1. Exact Trajectory Normalization & Invariant-Preserving Segmentation
# ==============================================================================

VALID_STATES = {"AF", "NON_AF", "UNKNOWN"}


def normalize_intervals(df: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    """
    Canonicalize rhythm intervals [start_s, end_s) with state in {'AF','NON_AF','UNKNOWN'}.
    - Enforces strictly positive duration and non-overlapping chronological ordering.
    - Coalesces contiguous intervals with identical state.
    - Never bridges across UNKNOWN or temporal gaps.
    """
    if df.empty:
        return pd.DataFrame(columns=["start_s", "end_s", "state"])
    work = df[["start_s", "end_s", "state"]].copy()
    work["start_s"] = work["start_s"].astype(float)
    work["end_s"] = work["end_s"].astype(float)
    work["state"] = work["state"].astype(str)

    invalid_states = set(work["state"].unique()) - VALID_STATES
    if invalid_states:
        raise ValueError(f"Invalid rhythm states encountered: {invalid_states}")

    work = work[work["end_s"] > work["start_s"] + tol].sort_values(["start_s", "end_s"]).reset_index(drop=True)
    if len(work) > 1:
        overlaps = work["start_s"].values[1:] < work["end_s"].values[:-1] - 1e-6
        if np.any(overlaps):
            idx = int(np.argmax(overlaps))
            raise ValueError(
                f"Overlapping intervals at index {idx}: "
                f"[{work.loc[idx, 'start_s']}, {work.loc[idx, 'end_s']}) vs "
                f"[{work.loc[idx + 1, 'start_s']}, {work.loc[idx + 1, 'end_s']})"
            )

    out: List[List[object]] = []
    for row in work.itertuples(index=False):
        s, e, st = float(row.start_s), float(row.end_s), str(row.state)
        if out and out[-1][2] == st and abs(s - float(out[-1][1])) <= 1e-6:
            out[-1][1] = e
        else:
            out.append([s, e, st])
    return pd.DataFrame(out, columns=["start_s", "end_s", "state"])


def apply_symmetric_min_af_duration(df: pd.DataFrame, d_min_s: float) -> pd.DataFrame:
    """
    Symmetric minimum AF duration filter: reclassifies AF segments < d_min_s to NON_AF
    uniformly across the entire recording (both lookback and index episodes).
    UNKNOWN intervals are never modified.
    """
    norm = normalize_intervals(df)
    if d_min_s <= 0.0 or norm.empty:
        return norm
    out = norm.copy()
    short_af = (out["state"] == "AF") & ((out["end_s"] - out["start_s"]) < d_min_s - 1e-9)
    out.loc[short_af, "state"] = "NON_AF"
    return normalize_intervals(out)


def merge_short_non_af_gaps_whole_trajectory(df: pd.DataFrame, tau_s: float) -> pd.DataFrame:
    """
    Whole-trajectory sustained-termination segmentation:
    Bridges any NON_AF interval of length < tau_s strictly bounded on both sides
    by contiguous AF intervals. Never modifies or bridges across UNKNOWN or time gaps.
    """
    norm = normalize_intervals(df)
    if tau_s <= 0.0 or len(norm) < 3:
        return norm

    recs = norm[["start_s", "end_s", "state"]].values.tolist()
    changed = True
    while changed:
        changed = False
        new_recs: List[List[object]] = []
        i = 0
        n = len(recs)
        while i < n:
            if (
                i > 0
                and i < n - 1
                and recs[i][2] == "NON_AF"
                and (float(recs[i][1]) - float(recs[i][0])) < tau_s - 1e-9
                and new_recs[-1][2] == "AF"
                and recs[i + 1][2] == "AF"
                and abs(float(recs[i][0]) - float(new_recs[-1][1])) <= 1e-6
                and abs(float(recs[i + 1][0]) - float(recs[i][1])) <= 1e-6
            ):
                new_recs[-1][1] = float(recs[i + 1][1])
                i += 2
                changed = True
            else:
                new_recs.append(recs[i])
                i += 1
        recs = new_recs
    return normalize_intervals(pd.DataFrame(recs, columns=["start_s", "end_s", "state"]))


def find_frozen_sustained_termination(df: pd.DataFrame, af_row_idx: int, tau_s: float) -> Dict[str, object]:
    """
    Follows an AF episode forward from af_row_idx until a contiguous NON_AF segment
    of duration >= tau_s confirms termination (tau_s = 0 means any >0 NON_AF).
    - Event time = start of confirmed NON_AF segment.
    - confirm_complete_s = event_time + tau_s (earliest causal time termination is known).
    - If UNKNOWN, temporal discontinuity, or EOF interrupts before confirmation,
      right-censors at the candidate transition time (or AF end).
    """
    n = len(df)
    if df.loc[af_row_idx, "state"] != "AF":
        raise ValueError("af_row_idx must point to an AF interval")
    onset_s = float(df.loc[af_row_idx, "start_s"])
    i = af_row_idx
    while i < n:
        cur_end = float(df.loc[i, "end_s"])
        if i == n - 1:
            return {
                "onset_s": onset_s,
                "event_time_s": cur_end,
                "confirm_complete_s": cur_end,
                "terminated": 0,
                "censor_reason": "EOF_IN_AF",
            }
        nxt = df.loc[i + 1]
        if abs(float(nxt["start_s"]) - cur_end) > 1e-6 or nxt["state"] != "NON_AF":
            return {
                "onset_s": onset_s,
                "event_time_s": cur_end,
                "confirm_complete_s": cur_end,
                "terminated": 0,
                "censor_reason": "UNKNOWN_OR_GAP_AFTER_AF",
            }
        cand_t = float(nxt["start_s"])
        non_af_dur = float(nxt["end_s"]) - cand_t
        if (tau_s <= 0.0 and non_af_dur > 0.0) or (tau_s > 0.0 and non_af_dur >= tau_s - 1e-9):
            return {
                "onset_s": onset_s,
                "event_time_s": cand_t,
                "confirm_complete_s": cand_t + max(0.0, tau_s),
                "terminated": 1,
                "censor_reason": "CONFIRMED",
            }
        if i + 2 >= n:
            return {
                "onset_s": onset_s,
                "event_time_s": cand_t,
                "confirm_complete_s": float(nxt["end_s"]),
                "terminated": 0,
                "censor_reason": "EOF_BEFORE_CONFIRM",
            }
        aft = df.loc[i + 2]
        if abs(float(aft["start_s"]) - float(nxt["end_s"])) > 1e-6 or aft["state"] != "AF":
            return {
                "onset_s": onset_s,
                "event_time_s": cand_t,
                "confirm_complete_s": float(nxt["end_s"]),
                "terminated": 0,
                "censor_reason": "UNKNOWN_OR_GAP_BEFORE_CONFIRM",
            }
        i += 2
    raise RuntimeError("Unexpected loop exit in find_frozen_sustained_termination")


def compute_dual_clock_binary_outcomes(
    onset_s: float,
    event_time_s: float,
    terminated: int,
    landmark_s: float = 360.0,
    horizon_s: float = 3600.0,
) -> Dict[str, float]:
    """
    Evaluates both 1-hour clocks for an episode surviving past landmark_s:
      - clock_A_onset:    terminates in (landmark_s, horizon_s] from onset (e.g., 6..60 min)
      - clock_B_landmark: terminates in (landmark_s, landmark_s + horizon_s] from onset (e.g., 6..66 min)
    Returns NaN when right-censored strictly before the cutoff.
    """
    elapsed = event_time_s - onset_s
    if elapsed < landmark_s - 1e-6:
        raise ValueError("Episode did not persist past landmark_s")
    out: Dict[str, float] = {}
    for label, cutoff in [
        ("clock_A_onset", horizon_s),
        ("clock_B_landmark", landmark_s + horizon_s),
    ]:
        if terminated == 1 and elapsed <= cutoff + 1e-9:
            out[f"y_{label}"] = 1.0
            out[f"cens_lt_{label}"] = 0.0
        elif elapsed >= cutoff - 1e-9:
            out[f"y_{label}"] = 0.0
            out[f"cens_lt_{label}"] = 0.0
        else:
            out[f"y_{label}"] = np.nan
            out[f"cens_lt_{label}"] = 1.0
    return out


# ==============================================================================
# 2. Exact Continuous Charitos AF Density, AF Aggregation, Gini & Recency
# ==============================================================================

def charitos_density_and_aggregation_exact(
    af_intervals: Sequence[Tuple[float, float]],
    window_len_s: float,
) -> Dict[str, float]:
    """
    Exact continuous piecewise-linear analytical evaluation of:
      - AF Burden B = M / T
      - Charitos AF Density D = (2 / (1 - B)) * integral_0^1 |F(p; B) - p| dp
        (strictly NaN when B <= 0 or B >= 1)
      - Unnormalized AF Aggregation G = (1 - B) * D = 2 * integral_0^1 |F(p; B) - p| dp
        (assigned 0 at B=0 and B=1; not continuous at B=0 for single AF runs)
      - Signed integral diagnostic (to expose bugs in code omitting abs())
      - Gini coefficient of episode durations (Simaityte et al. 2018)
    Assumes af_intervals are sorted, disjoint (s_i, e_i) clipped inside [0, window_len_s].
    """
    T = float(window_len_s)
    if T <= 0.0:
        raise ValueError("window_len_s must be positive")
    clean = [(max(0.0, float(s)), min(T, float(e))) for s, e in af_intervals if float(e) > float(s) + 1e-12]
    if not clean:
        return {
            "burden": 0.0,
            "density": np.nan,
            "aggregation_G": 0.0,
            "density_signed_bug_check": np.nan,
            "gini_dur": np.nan,
            "n_runs": 0.0,
            "longest_run_share": 0.0,
        }

    d = np.array([e - s for s, e in clean], dtype=float)
    M = float(np.sum(d))
    B = M / T
    k = len(clean)

    if k == 1:
        gini_dur = 0.0
    else:
        d_sorted = np.sort(d)
        idx = np.arange(1, k + 1, dtype=float)
        gini_dur = float(np.sum((2.0 * idx - k - 1.0) * d_sorted) / (k * M))

    longest_share = float(np.max(d) / M)

    if B <= 1e-12 or B >= 1.0 - 1e-12:
        return {
            "burden": float(np.clip(B, 0.0, 1.0)),
            "density": np.nan,
            "aggregation_G": 0.0,
            "density_signed_bug_check": np.nan,
            "gini_dur": gini_dur,
            "n_runs": float(k),
            "longest_run_share": longest_share,
        }

    if k == 1:
        return {
            "burden": B,
            "density": 1.0,
            "aggregation_G": 1.0 - B,
            "density_signed_bug_check": 1.0,
            "gini_dur": 0.0,
            "n_runs": 1.0,
            "longest_run_share": 1.0,
        }

    gaps = np.array([clean[r + 1][0] - clean[r][1] for r in range(k - 1)], dtype=float)
    pref_d = np.concatenate([[0.0], np.cumsum(d)])
    pref_g = np.concatenate([[0.0], np.cumsum(gaps)])

    pairs = [(pref_d[j + 1] - pref_d[i], pref_g[j] - pref_g[i]) for i in range(k) for j in range(i, k)]
    pairs.sort(key=lambda x: (-x[0], x[1]))
    frontier: List[Tuple[float, float]] = []
    best_g = np.inf
    for u, g in pairs:
        if g < best_g - 1e-15:
            best_g = g
            frontier.append((u, g))
    frontier.reverse()

    abs_area = 0.0
    signed_area = 0.0
    p_lo = 0.0
    a = B - 1.0
    for u, g in frontier:
        p_hi = min(1.0, u / M)
        if p_hi <= p_lo + 1e-15:
            continue
        c = g / T
        h_lo = a * p_lo + c
        h_hi = a * p_hi + c
        signed_area += -0.5 * (h_lo + h_hi) * (p_hi - p_lo)
        if h_lo * h_hi >= 0.0:
            abs_area += 0.5 * (abs(h_lo) + abs(h_hi)) * (p_hi - p_lo)
        else:
            p_star = -c / a
            abs_area += 0.5 * abs(h_lo) * (p_star - p_lo) + 0.5 * abs(h_hi) * (p_hi - p_star)
        p_lo = p_hi

    D = (2.0 / (1.0 - B)) * abs_area
    G = 2.0 * abs_area
    D_signed = (2.0 / (1.0 - B)) * signed_area
    return {
        "burden": B,
        "density": float(np.clip(D, 0.0, 1.0)),
        "aggregation_G": float(max(0.0, G)),
        "density_signed_bug_check": float(D_signed),
        "gini_dur": gini_dur,
        "n_runs": float(k),
        "longest_run_share": longest_share,
    }


def recency_weighted_af_exposure(
    af_intervals: Sequence[Tuple[float, float]],
    window_len_s: float,
    half_life_s: float,
) -> float:
    """
    Normalized exponentially recency-weighted AF exposure in [0, 1] over [0, T],
    where T corresponds to episode onset (most recent time).
    """
    T = float(window_len_s)
    lam = math.log(2.0) / float(half_life_s)
    denom = (1.0 - math.exp(-lam * T)) / lam
    if denom <= 0.0:
        return 0.0
    num = 0.0
    for s, e in af_intervals:
        cs, ce = max(0.0, float(s)), min(T, float(e))
        if ce > cs:
            num += (math.exp(-lam * (T - ce)) - math.exp(-lam * (T - cs))) / lam
    return float(np.clip(num / denom, 0.0, 1.0))


def extract_lookback_features(
    traj_df: pd.DataFrame,
    onset_s: float,
    lookback_s: float = 6 * 3600.0,
) -> Dict[str, float]:
    """
    Extracts strictly pre-onset lookback features in [onset_s - lookback_s, onset_s]:
    - Clips AF and UNKNOWN coverage cleanly; records unknown_frac_lookback.
    - Computes exact Charitos D, AF Aggregation G, burden B, Gini, episode count,
      preceding episode duration, inter-episode interval, and recency-weighted AF exposure.
    """
    w0 = onset_s - lookback_s
    w1 = onset_s
    af_in_win: List[Tuple[float, float]] = []
    unk_dur = 0.0

    for row in traj_df.itertuples(index=False):
        s, e, st = float(row.start_s), float(row.end_s), str(row.state)
        if e <= w0:
            continue
        if s >= w1:
            break
        cs, ce = max(w0, s), min(w1, e)
        if ce > cs:
            if st == "AF":
                af_in_win.append((cs - w0, ce - w0))
            elif st == "UNKNOWN":
                unk_dur += ce - cs

    core = charitos_density_and_aggregation_exact(af_in_win, lookback_s)
    core["unknown_frac_lookback"] = float(unk_dur / lookback_s)
    core["prior_af_present"] = 1.0 if core["burden"] > 0.0 else 0.0
    core["recency_30m"] = recency_weighted_af_exposure(af_in_win, lookback_s, 1800.0)
    core["recency_1h"] = recency_weighted_af_exposure(af_in_win, lookback_s, 3600.0)
    core["recency_3h"] = recency_weighted_af_exposure(af_in_win, lookback_s, 10800.0)

    prior_af = traj_df[(traj_df["state"] == "AF") & (traj_df["end_s"] <= onset_s + 1e-6)]
    if prior_af.empty:
        core["prev_af_dur_s"] = 0.0
        core["prev_af_dur_in_win_s"] = 0.0
        core["inter_ep_interval_s"] = np.nan
        core["has_any_prior_af_rec"] = 0.0
    else:
        last_af = prior_af.iloc[-1]
        core["prev_af_dur_s"] = float(last_af["end_s"] - last_af["start_s"])
        core["inter_ep_interval_s"] = float(onset_s - last_af["end_s"])
        core["has_any_prior_af_rec"] = 1.0
        core["prev_af_dur_in_win_s"] = float(af_in_win[-1][1] - af_in_win[-1][0]) if af_in_win else 0.0

    return core


# ==============================================================================
# 3. Strictly Causal Past-Only Resolved Termination History (Zero Leakage Guard)
# ==============================================================================

def build_causal_prior_termination_history(
    rec_episodes_df: pd.DataFrame,
    idx_onset_s: float,
    landmark_s: float,
    horizon_cutoff_s: float,
    confirmation_sec: float = 0.0,
) -> Dict[str, float]:
    """
    Computes strictly causal past-only termination and non-termination counts
    across all earlier episodes in the same recording (including those with <6 h lookback)
    whose binary outcome at horizon_cutoff_s was strictly observable by decision time
    t_dec = idx_onset_s + landmark_s.
    - Censored prior episodes before horizon_cutoff_s are excluded.
    - Episodes whose confirmation completed after t_dec are excluded.
    """
    t_dec = idx_onset_s + landmark_s
    n_term = 0
    n_nonterm = 0
    last_outcome = np.nan

    for row in rec_episodes_df.sort_values("onset_s").itertuples(index=False):
        if float(row.onset_s) >= idx_onset_s - 1e-6:
            break
        if float(row.elapsed_s) < landmark_s - 1e-6:
            continue
        if int(row.terminated) == 1 and float(row.elapsed_s) <= horizon_cutoff_s + 1e-9:
            if float(row.confirm_complete_s) <= t_dec + 1e-9:
                n_term += 1
                last_outcome = 1.0
        elif float(row.elapsed_s) >= horizon_cutoff_s - 1e-9:
            if (float(row.onset_s) + horizon_cutoff_s + confirmation_sec) <= t_dec + 1e-9:
                n_nonterm += 1
                last_outcome = 0.0

    n_res = n_term + n_nonterm
    return {
        "n_prior_resolved": float(n_res),
        "n_prior_term": float(n_term),
        "n_prior_nonterm": float(n_nonterm),
        "prior_term_rate_shrunk": float((n_term + 1.0) / (n_res + 2.0)),
        "last_resolved_outcome": float(last_outcome),
    }


# ==============================================================================
# 4. Uno/Graf IPCW Censoring Survival, Weighted AUROC, Brier, BSS & Calibration
# ==============================================================================

def km_censoring_survival(times: np.ndarray, events: np.ndarray):
    """Kaplan-Meier estimator of censoring survival G_hat(t) = P(C > t)."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    order = np.argsort(times)
    t_s = times[order]
    c_s = 1 - events[order]

    uniq_t = np.unique(t_s)
    n = len(t_s)
    surv = 1.0
    knots = [0.0]
    gvals = [1.0]
    at_risk = n
    idx = 0
    for ut in uniq_t:
        j = idx
        while j < n and t_s[j] == ut:
            j += 1
        d_c = int(np.sum(c_s[idx:j]))
        if d_c > 0 and at_risk > 0:
            surv *= 1.0 - d_c / at_risk
            knots.append(float(ut))
            gvals.append(float(surv))
        at_risk -= j - idx
        idx = j

    knots_arr = np.asarray(knots, dtype=float)
    gvals_arr = np.asarray(gvals, dtype=float)

    def eval_g(t_query: np.ndarray, left_limit: bool = True) -> np.ndarray:
        tq = np.atleast_1d(np.asarray(t_query, dtype=float))
        pos = np.searchsorted(knots_arr, tq, side="left" if left_limit else "right") - 1
        pos = np.clip(pos, 0, len(gvals_arr) - 1)
        return np.clip(gvals_arr[pos], 1e-3, 1.0)

    return eval_g


def compute_ipcw_binary(
    times_from_landmark: np.ndarray,
    events: np.ndarray,
    horizon_from_landmark: float,
    g_func=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Uno/Graf IPCW binary target Y and weights w for horizon h:
      - Event <= h:   Y = 1, w = 1 / G_hat(T-)
      - Time > h:     Y = 0, w = 1 / G_hat(h)
      - Censor at h:  Y = 0, w = 1 / G_hat(h-)
      - Censored < h: Y = NaN, w = 0
    """
    t = np.asarray(times_from_landmark, dtype=float)
    e = np.asarray(events, dtype=int)
    if g_func is None:
        g_func = km_censoring_survival(t, e)
    y = np.full(len(t), np.nan, dtype=float)
    w = np.zeros(len(t), dtype=float)
    ev = (e == 1) & (t <= horizon_from_landmark + 1e-9)
    surv = (~ev) & (t >= horizon_from_landmark - 1e-9)
    y[ev] = 1.0
    w[ev] = 1.0 / g_func(t[ev], left_limit=True)
    y[surv] = 0.0
    boundary = surv & (e == 0) & np.isclose(t, horizon_from_landmark, rtol=0.0, atol=1e-9)
    after = surv & ~boundary
    w[after] = 1.0 / g_func(np.full(int(np.sum(after)), horizon_from_landmark), left_limit=False)
    w[boundary] = 1.0 / g_func(np.full(int(np.sum(boundary)), horizon_from_landmark), left_limit=True)
    return y, w


def weighted_auroc(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray) -> float:
    """Exact IPCW-weighted concordance / AUROC for binary outcomes."""
    mask = (~np.isnan(y_true)) & (~np.isnan(y_prob)) & (weights > 0)
    y = y_true[mask]
    p = y_prob[mask]
    w = weights[mask]
    pos = y == 1.0
    neg = y == 0.0
    if not np.any(pos) or not np.any(neg):
        return np.nan
    order = np.argsort(p, kind='mergesort')
    ps, ys, ws = p[order], y[order], w[order]
    starts = np.r_[0, np.flatnonzero(ps[1:] != ps[:-1]) + 1]
    wp = np.add.reduceat(np.where(ys == 1., ws, 0.), starts)
    wn = np.add.reduceat(np.where(ys == 0., ws, 0.), starts)
    below = np.r_[0., np.cumsum(wn)[:-1]]
    return float(np.sum(wp * (below + .5 * wn)) / (wp.sum() * wn.sum()))


def weighted_brier_and_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: np.ndarray,
) -> Dict[str, float]:
    """
    Computes IPCW-weighted Brier score, Brier Skill Score (BSS vs. weighted prevalence),
    observed-to-expected ratio (O/E), and logistic calibration intercept & slope.
    """
    import statsmodels.api as sm

    mask = (~np.isnan(y_true)) & (~np.isnan(y_prob)) & (weights > 0)
    y = y_true[mask]
    p = np.clip(y_prob[mask], 1e-5, 1.0 - 1e-5)
    w = weights[mask]
    if len(y) == 0:
        return {k: np.nan for k in ["weighted_prevalence", "ipcw_brier", "ipcw_brier_normalized", "ipcw_bss", "oe_ratio", "cal_intercept", "cal_slope"]}
    w_norm = w / np.mean(w)

    prev = float(np.sum(w * y) / np.sum(w))
    brier = float(np.sum(w * (y - p) ** 2) / len(y_true))
    brier_normalized = float(np.sum(w * (y - p) ** 2) / np.sum(w))
    brier_null = float(np.sum(w * (y - prev) ** 2) / len(y_true))
    bss = float(1.0 - brier / brier_null) if brier_null > 1e-9 else np.nan
    oe_ratio = float(np.sum(w * y) / np.sum(w * p))

    lp = np.log(p / (1.0 - p))
    cal_slope = np.nan
    cal_int = np.nan
    calibration_status = 'constant_prediction'
    if np.std(lp) > 1e-8:
        try:
            glm_slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=w_norm).fit()
            cal_slope = float(glm_slope.params[1])
            glm_int = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp, freq_weights=w_norm).fit()
            cal_int = float(glm_int.params[0])
            calibration_status = 'fit'
        except Exception as exc:
            calibration_status = f'{type(exc).__name__}: {exc}'

    return {
        "weighted_prevalence": prev,
        "ipcw_brier": brier,
        "ipcw_brier_normalized": brier_normalized,
        "ipcw_bss": bss,
        "oe_ratio": oe_ratio,
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
        "calibration_status": calibration_status,
    }
