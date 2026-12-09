#!/home/mithunmanivannan/.venv/bin/python3
"""
V1.1 P0: Exact Published Butkuviene et al. (2024) AF Aggregation Implementation,
Verification, and Censoring-Aware Alternative Metric Comparison.
Outputs in experiments/density_af_measurement_audit_v1_1/:
  - aggregation_equation_verification.csv
  - corrected_alternative_temporal_metrics.csv
"""
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
P_DIR = ROOT / "experiments/density_af_personalized"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
OUT_DIR = ROOT / "experiments/density_af_measurement_audit_v1_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density


def butkuviene_beat_aggregation(o_af: np.ndarray) -> float:
    """
    Exact published Butkuviene et al. (2024), IEEE TBME, Sec II-A Eqs 1-4:
      b~(n, l) = sum_{k=n}^{min(n+l-1, N_RR-1)} o_AF(k)
      b(l) = max_n b~(n, l)
      A = (2 / (N_RR * N_AF)) * sum_{l=1}^{N_RR} |b(l) - l * (N_AF / N_RR)|
    """
    o = np.asarray(o_af, dtype=float)
    n_rr = len(o)
    n_af = float(np.sum(o))
    if n_rr == 0 or n_af <= 0.0 or n_af >= n_rr:
        return np.nan
    pref = np.concatenate([[0.0], np.cumsum(o)])
    total = 0.0
    burden = n_af / n_rr
    for l in range(1, n_rr + 1):
        # max over n = 0 .. n_rr - 1 of pref[min(n+l, n_rr)] - pref[n]
        ends = np.minimum(np.arange(n_rr) + l, n_rr)
        b_l = float(np.max(pref[ends] - pref[:n_rr]))
        total += abs(b_l - l * burden)
    return float((2.0 / (n_rr * n_af)) * total)


def max_af_in_window_l(clips: list[tuple[float, float]], T: float, l: float) -> float:
    """Exact M(l) = max_s int_s^{s+l} I_AF(u) du for s in [0, T-l]."""
    if l <= 0.0:
        return 0.0
    if l >= T:
        return sum(b - a for a, b in clips)
    if not clips:
        return 0.0
    starts = np.array([c[0] for c in clips], dtype=float)
    ends = np.array([c[1] for c in clips], dtype=float)
    # Candidate window start positions s: interval starts, interval ends - l, 0, T - l
    cand_s = np.concatenate([starts, ends - l, [0.0, T - l]])
    cand_s = np.clip(cand_s, 0.0, T - l)
    cand_s = np.unique(cand_s)
    # Vectorized overlap calculation
    s_col = cand_s[:, None]
    e_col = s_col + l
    ov = np.maximum(0.0, np.minimum(ends[None, :], e_col) - np.maximum(starts[None, :], s_col))
    return float(np.max(np.sum(ov, axis=1)))


def butkuviene_time_aggregation(clips: list[tuple[float, float]], T: float, n_grid: int = 401) -> float:
    """
    Continuous-time adaptation of Butkuviene et al. (2024):
      A_time = (2 / (T * A)) * int_0^T |M(l) - (A/T) * l| dl
    """
    if T <= 0.0:
        return np.nan
    clean = sorted([(max(0.0, float(a)), min(T, float(b))) for a, b in clips if min(T, float(b)) > max(0.0, float(a))])
    A = sum(b - a for a, b in clean)
    if A <= 1e-12 or A >= T - 1e-12:
        return np.nan
    ls = np.linspace(0.0, T, n_grid)
    m_vals = np.array([max_af_in_window_l(clean, T, float(l)) for l in ls])
    integrand = np.abs(m_vals - (A / T) * ls)
    integral = float(np.trapezoid(integrand, ls))
    return float((2.0 / (T * A)) * integral)


def normalized_nonaf_gap_gini(clips: list[tuple[float, float]], T: float) -> float:
    """Retained explicitly under its true name (NOT Butkuviene aggregation)."""
    clean = sorted([(max(0.0, float(a)), min(T, float(b))) for a, b in clips if min(T, float(b)) > max(0.0, float(a))])
    A = sum(b - a for a, b in clean)
    if A <= 1e-12 or A >= T - 1e-12:
        return np.nan
    gaps = []
    cur = 0.0
    for a, b in clean:
        if a > cur:
            gaps.append(a - cur)
        cur = max(cur, b)
    if cur < T:
        gaps.append(T - cur)
    if len(gaps) <= 1:
        return 1.0
    g_arr = np.sort(np.asarray(gaps, dtype=float))
    n = len(g_arr)
    idx = np.arange(1, n + 1)
    gini = (2.0 * np.sum(idx * g_arr)) / (n * np.sum(g_arr)) - (n + 1.0) / n
    max_g = (n - 1.0) / n
    return float(np.clip(gini / max_g, 0.0, 1.0))


def verify_aggregation_equations():
    tests = []

    # 1. Single contiguous episode across burdens -> A_time == 1 - b, whereas Charitos D == 1
    for b in [0.10, 0.50, 0.90]:
        T = 100.0
        clips = [(10.0, 10.0 + b * T)]
        a_time = butkuviene_time_aggregation(clips, T, n_grid=501)
        d_char = exact_density(clips, T)
        expected = 1.0 - b
        err = abs(a_time - expected)
        tests.append({"test_name": f"single_episode_b={b:.2f}", "value": a_time, "expected": expected,
                      "abs_err": err, "charitos_D": d_char, "passed": err < 1e-3})

        # Beat-based match on 1000-beat vector
        o = np.zeros(1000)
        o[100 : 100 + int(round(b * 1000))] = 1.0
        a_beat = butkuviene_beat_aggregation(o)
        err_b = abs(a_beat - expected)
        tests.append({"test_name": f"beat_single_episode_b={b:.2f}", "value": a_beat, "expected": expected,
                      "abs_err": err_b, "charitos_D": d_char, "passed": err_b < 2e-3})

    # 2. Time reversal, uniform scaling, translation invariance
    T = 100.0
    base_clips = [(5.0, 15.0), (40.0, 50.0), (80.0, 85.0)]
    base_val = butkuviene_time_aggregation(base_clips, T, n_grid=501)
    rev_clips = [(T - b, T - a) for a, b in base_clips]
    rev_val = butkuviene_time_aggregation(rev_clips, T, n_grid=501)
    scale_val = butkuviene_time_aggregation([(a * 3.5, b * 3.5) for a, b in base_clips], T * 3.5, n_grid=501)
    shift_val = butkuviene_time_aggregation([(a + 3.0, b + 3.0) for a, b in base_clips], T, n_grid=501)
    for name, v in [("time_reversal", rev_val), ("uniform_scaling", scale_val), ("translation", shift_val)]:
        err = abs(v - base_val)
        tests.append({"test_name": name, "value": v, "expected": base_val, "abs_err": err, "charitos_D": np.nan, "passed": err < 1e-6})

    # 3. Boundary conditions (b=0, b=1 -> NaN)
    for name, c in [("zero_af_b0", []), ("continuous_af_b1", [(0.0, 100.0)])]:
        v = butkuviene_time_aggregation(c, 100.0)
        tests.append({"test_name": name, "value": v, "expected": np.nan, "abs_err": 0.0, "charitos_D": np.nan, "passed": bool(np.isnan(v))})

    df_t = pd.DataFrame(tests)
    df_t.to_csv(OUT_DIR / "aggregation_equation_verification.csv", index=False)
    print(f"Aggregation verification: {df_t['passed'].sum()}/{len(df_t)} passed.")
    print(df_t[["test_name", "value", "expected", "abs_err", "charitos_D", "passed"]].to_string(index=False))


def fit_mundlak_1sd(df: pd.DataFrame, col: str):
    d = df.dropna(subset=[col, "w6h_burden", "time_60m_sec", "event_60m"]).copy()
    d = d[d["time_60m_sec"] > 0].copy()
    sd = float(d[col].std(ddof=1))
    if sd <= 1e-12:
        return np.nan, np.nan, np.nan, np.nan
    pt = d.groupby("patient")[[col, "w6h_burden"]].transform("mean")
    X = np.column_stack([
        (d[col] - pt[col]) / sd,
        pt[col] / sd,
        (d["w6h_burden"] - pt["w6h_burden"]) * 10.0,
        pt["w6h_burden"] * 10.0,
    ])
    mod = PHReg(d["time_60m_sec"].values, X, status=d["event_60m"].astype(int).values, strata=d["cohort"].values, ties="efron")
    res = mod.fit(groups=d["patient"].values)
    b, cov = res.params, res.cov_params()
    se_w, se_b = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
    return (
        float(np.exp(b[0])), float(2 * norm.sf(abs(b[0] / se_w))),
        float(np.exp(b[1])), float(2 * norm.sf(abs(b[1] / se_b))),
    )


def ipcw_loco_auroc(df: pd.DataFrame, cols: list[str]) -> float:
    """Censoring-aware IPCW-weighted LogisticRegression in LOCO (train weights on train split only)."""
    d = df.dropna(subset=cols + ["remaining_sec", "terminated"]).reset_index(drop=True)
    cohs = sorted(d["cohort"].unique().tolist())
    aucs = []
    for c in cohs:
        tr = d["cohort"] != c
        te = d["cohort"] == c
        # Train IPCW on train fold only
        t_tr = np.minimum(d.loc[tr, "remaining_sec"].values, 3600.0)
        e_tr = d.loc[tr, "terminated"].values.astype(bool)
        c_tr = (~e_tr) & (d.loc[tr, "remaining_sec"].values < 3600.0)
        km_tr = KaplanMeierFitter().fit(t_tr, event_observed=c_tr.astype(int))
        y_tr = (e_tr & (d.loc[tr, "remaining_sec"].values <= 3600.0)).astype(float)
        w_tr = np.array([0.0 if c_tr[i] else 1.0 / max(float(km_tr.predict(t_tr[i] if y_tr[i] == 1 else 3600.0)), 0.05) for i in range(len(t_tr))])

        # Eval IPCW on test fold only
        t_te = np.minimum(d.loc[te, "remaining_sec"].values, 3600.0)
        e_te = d.loc[te, "terminated"].values.astype(bool)
        c_te = (~e_te) & (d.loc[te, "remaining_sec"].values < 3600.0)
        km_te = KaplanMeierFitter().fit(t_te, event_observed=c_te.astype(int))
        y_te = (e_te & (d.loc[te, "remaining_sec"].values <= 3600.0)).astype(float)
        w_te = np.array([0.0 if c_te[i] else 1.0 / max(float(km_te.predict(t_te[i] if y_te[i] == 1 else 3600.0)), 0.05) for i in range(len(t_te))])

        sc = StandardScaler()
        X_tr = sc.fit_transform(d.loc[tr, cols].values)
        X_te = sc.transform(d.loc[te, cols].values)
        m_tr = w_tr > 0
        m_te = w_te > 0
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X_tr[m_tr], y_tr[m_tr], sample_weight=w_tr[m_tr])
        p_te = clf.predict_proba(X_te[m_te])[:, 1]
        aucs.append(float(roc_auc_score(y_te[m_te], p_te, sample_weight=w_te[m_te])))
    return float(np.mean(aucs))


def main():
    verify_aggregation_equations()

    pe = pd.read_parquet(P_DIR / "personalized_episodes.parquet").reset_index(drop=True)
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")

    # Reconstruct 6h pre-onset clips for defined-density episodes (452)
    rec_af = {}
    for (coh, rec), g in ri.groupby(["cohort", "record"], sort=False):
        af = g[g["rhythm"] == "AF"].sort_values("start_sec")
        rec_af[(coh, rec)] = list(zip(af["start_sec"].values, af["end_sec"].values))

    def_d = pe[pe["w6h_density"].notna()].copy().reset_index(drop=True)
    butk_vals, gini_vals, med_dur_vals, max_dur_vals, runs_vals = [], [], [], [], []
    for _, r in def_d.iterrows():
        ws, we = float(r["onset_sec"]) - 21600.0, float(r["onset_sec"])
        clips = [(max(a, ws) - ws, min(b, we) - ws) for a, b in rec_af.get((r["cohort"], r["record"]), []) if b > ws and a < we]
        clips = [(a, b) for a, b in clips if b > a]
        durs = [b - a for a, b in clips]
        butk_vals.append(butkuviene_time_aggregation(clips, 21600.0, n_grid=301))
        gini_vals.append(normalized_nonaf_gap_gini(clips, 21600.0))
        med_dur_vals.append(float(np.median(durs)) if durs else 0.0)
        max_dur_vals.append(float(np.max(durs)) if durs else 0.0)
        runs_vals.append(float(len(clips)))

    def_d["butkuviene_time_aggregation"] = butk_vals
    def_d["normalized_nonaf_gap_gini"] = gini_vals
    def_d["median_af_dur_sec"] = med_dur_vals
    def_d["max_af_dur_sec"] = max_dur_vals
    def_d["n_af_runs_6h"] = runs_vals

    # Spearman correlation between Charitos density and true Butkuviene aggregation
    r_char_butk = float(def_d["w6h_density"].corr(def_d["butkuviene_time_aggregation"], method="spearman"))
    r_char_gini = float(def_d["w6h_density"].corr(def_d["normalized_nonaf_gap_gini"], method="spearman"))
    print(f"\nSpearman r(Charitos, Butkuviene_time) = {r_char_butk:.4f} | r(Charitos, gap_gini) = {r_char_gini:.4f}")

    # Burden-only baseline LOCO AUROC (censoring-aware)
    auroc_burden_only = ipcw_loco_auroc(def_d, ["w6h_burden"])
    print(f"Censoring-aware LOCO AUROC (burden_only) = {auroc_burden_only:.4f}")

    rows = [{
        "metric": "burden_only", "description": "6h pre-onset AF burden alone",
        "hr_within_1sd": np.nan, "p_within": np.nan, "hr_between_1sd": np.nan, "p_between": np.nan,
        "loco_auroc_plus_burden": auroc_burden_only, "delta_vs_burden_only": 0.0,
    }]
    for col, desc in [
        ("w6h_density", "Exact continuous-time Charitos density (2012)"),
        ("butkuviene_time_aggregation", "Published Butkuviene et al. (2024) continuous-time AF aggregation"),
        ("normalized_nonaf_gap_gini", "Normalized non-AF gap Gini (formerly mislabeled as Butkuviene)"),
        ("w6h_longest_share_fill", "Longest AF run / total AF duration in 6h"),
        ("n_af_runs_6h", "AF run count in 6h"),
        ("median_af_dur_sec", "Median AF run duration in 6h"),
        ("max_af_dur_sec", "Maximum AF run duration in 6h"),
    ]:
        hw, pw, hb, pb = fit_mundlak_1sd(def_d, col)
        auc_m = ipcw_loco_auroc(def_d, ["w6h_burden", col])
        rows.append({
            "metric": col, "description": desc,
            "hr_within_1sd": hw, "p_within": pw, "hr_between_1sd": hb, "p_between": pb,
            "loco_auroc_plus_burden": auc_m, "delta_vs_burden_only": auc_m - auroc_burden_only,
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "corrected_alternative_temporal_metrics.csv", index=False)
    print(res_df[["metric", "hr_within_1sd", "p_within", "hr_between_1sd", "p_between", "loco_auroc_plus_burden", "delta_vs_burden_only"]].to_string(index=False))


if __name__ == "__main__":
    main()
