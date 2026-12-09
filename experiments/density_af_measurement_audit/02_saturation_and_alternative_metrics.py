#!/home/mithunmanivannan/.venv/bin/python3
"""Measurement Audit Experiments 4 & 5: Density saturation, structural dependence, & Butkuviene aggregation."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-6


def butkuviene_aggregation(clips: list[tuple[float, float]], T: float) -> float:
    """
    Butkuviene et al. (2024) IEEE TBME AF aggregation index:
    Normalized concentration of non-AF gaps / episode clustering in [0, 1].
    For K >= 2 episodes separated by gaps g_1..g_{K-1} (plus boundary non-AF g_0, g_K),
    Gini concentration of non-AF intervals equals 1 - (sum g_k^2)/(sum g_k)^2 normalized,
    or equivalently Gini of episode-spacing: 0 = evenly spaced, -> 1 = maximally clustered.
    """
    if not clips:
        return np.nan
    af = sum(b - a for a, b in clips)
    non_af = T - af
    if af <= TOL or non_af <= TOL:
        return np.nan
    if len(clips) == 1:
        return 1.0
    # Non-AF intervals: [0, a_0], [b_0, a_1], ..., [b_{K-1}, T]
    gaps = [clips[0][0]] + [clips[i + 1][0] - clips[i][1] for i in range(len(clips) - 1)] + [T - clips[-1][1]]
    g_arr = np.sort(np.asarray(gaps, dtype=float))
    n = len(g_arr)
    # Standard Gini index of non-AF intervals (0 when all gaps equal = uniform spacing; -> 1 when one huge gap + tiny gaps = clustered)
    idx = np.arange(1, n + 1)
    gini = float((2.0 * np.sum(idx * g_arr)) / (n * np.sum(g_arr)) - (n + 1.0) / n)
    # Normalize by max possible Gini (1 - 1/n)
    max_g = (n - 1.0) / n
    return float(np.clip(gini / max_g, 0.0, 1.0)) if max_g > 0 else 1.0


def max_occupancy_subwindow(clips: list[tuple[float, float]], T: float, sub_w: float) -> float:
    """Maximum AF occupancy fraction in any contiguous sub-window of length sub_w."""
    if not clips or sub_w >= T:
        return sum(b - a for a, b in clips) / T
    pts = sorted(set([0.0, T] + [a for a, _ in clips] + [b for _, b in clips] + [max(0.0, b - sub_w) for _, b in clips]))
    best = 0.0
    for s in pts:
        e = min(T, s + sub_w)
        if e - s < sub_w - 1e-6:
            continue
        af_s = sum(max(0.0, min(e, b) - max(s, a)) for a, b in clips)
        best = max(best, af_s / sub_w)
    return float(best)


def fit_mundlak_col(df: pd.DataFrame, col: str) -> dict:
    work = df.dropna(subset=[col, "burden", "remaining_sec", "terminated"]).copy().reset_index(drop=True)
    if len(work) < 30 or work[col].std() <= 1e-9:
        return dict(n_ep=len(work), n_pts=int(work["patient"].nunique()), hr_within=np.nan, p_within=np.nan, hr_between=np.nan, p_between=np.nan)
    # Scale col by 1 SD for comparable HR across metrics
    sd = float(work[col].std())
    work["x_s"] = work[col] / sd
    work["x_b"] = work.groupby("patient")["x_s"].transform("mean")
    work["x_w"] = work["x_s"] - work["x_b"]
    work["b_10"] = work["burden"] * 10.0
    work["b_b"] = work.groupby("patient")["b_10"].transform("mean")
    work["b_w"] = work["b_10"] - work["b_b"]
    cph = CoxPHFitter(penalizer=1e-3).fit(
        work[["remaining_sec", "terminated", "patient", "cohort", "b_w", "b_b", "x_w", "x_b"]],
        duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True
    )
    return dict(
        n_ep=len(work), n_pts=int(work["patient"].nunique()),
        hr_within=float(np.exp(cph.params_["x_w"])), p_within=float(cph.summary.loc["x_w", "p"]),
        hr_between=float(np.exp(cph.params_["x_b"])), p_between=float(cph.summary.loc["x_b", "p"]),
    )


def main() -> None:
    episodes = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")
    lm6 = lm[lm["landmark_min"] == 6].copy().reset_index(drop=True)
    lm6_def = lm6[lm6["status"] == "defined"].copy().reset_index(drop=True)

    # ------------------------------------------------------------------
    # Experiment 4: Saturation, Distribution, & Sensitivity Populations
    # ------------------------------------------------------------------
    sat_rows = []
    for coh in ["ALL", "IRIDIA", "SHDB", "LTAFDB"]:
        s_all = lm6 if coh == "ALL" else lm6[lm6["cohort"] == coh]
        s_def = lm6_def if coh == "ALL" else lm6_def[lm6_def["cohort"] == coh]
        sat_rows.append(dict(
            row_type="cohort_saturation", cohort=coh,
            n_total_6m=len(s_all), n_defined=len(s_def),
            pct_undefined=float((s_all["status"] != "defined").mean() * 100.0),
            pct_d_eq_1=float((s_def["density"] >= 1.0 - 1e-6).mean() * 100.0),
            pct_d_ge_099=float((s_def["density"] >= 0.99).mean() * 100.0),
            n_single_run=int((s_def["runs"] == 1).sum()),
            n_multirun=int((s_def["runs"] >= 2).sum()),
            density_median=float(s_def["density"].median()),
            density_iqr=float(s_def["density"].quantile(0.75) - s_def["density"].quantile(0.25)),
            spearman_r_burden=float(s_def["density"].corr(s_def["burden"], method="spearman")),
            spearman_r_runs=float(s_def["density"].corr(s_def["runs"], method="spearman")),
            spearman_r_longest_share=float(s_def["density"].corr(s_def["longest_share"], method="spearman")),
            spearman_r_recency=float(s_def["density"].corr(s_def["recency_sec"], method="spearman")),
        ))

    # Sensitivity populations for Mundlak reversal
    for lbl, mask in [
        ("Defined_all_452", np.ones(len(lm6_def), dtype=bool)),
        ("Multirun_ge2_387", (lm6_def["runs"] >= 2).to_numpy()),
        ("Excl_D_ge099_327", (lm6_def["density"] < 0.99).to_numpy()),
        ("Excl_burden_001_099", ((lm6_def["burden"] > 0.01) & (lm6_def["burden"] < 0.99)).to_numpy()),
        ("Excl_burden_005_095", ((lm6_def["burden"] > 0.05) & (lm6_def["burden"] < 0.95)).to_numpy()),
    ]:
        sub = lm6_def[mask].copy().reset_index(drop=True)
        sub["d_10"] = sub["density"] * 10.0
        sub["d_b"] = sub.groupby("patient")["d_10"].transform("mean")
        sub["d_w"] = sub["d_10"] - sub["d_b"]
        sub["b_10"] = sub["burden"] * 10.0
        sub["b_b"] = sub.groupby("patient")["b_10"].transform("mean")
        sub["b_w"] = sub["b_10"] - sub["b_b"]
        cph = CoxPHFitter(penalizer=1e-3).fit(
            sub[["remaining_sec", "terminated", "patient", "cohort", "b_w", "b_b", "d_w", "d_b"]],
            duration_col="remaining_sec", event_col="terminated", strata=["cohort"], cluster_col="patient", robust=True
        )
        sat_rows.append(dict(
            row_type="mundlak_sensitivity", cohort=lbl,
            n_total_6m=len(sub), n_defined=int(sub["patient"].nunique()),
            hr_within=float(np.exp(cph.params_["d_w"])), p_within=float(cph.summary.loc["d_w", "p"]),
            hr_between=float(np.exp(cph.params_["d_b"])), p_between=float(cph.summary.loc["d_b", "p"]),
        ))
    pd.DataFrame(sat_rows).to_csv(OUT_DIR / "density_saturation_and_joint_support.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment 5: Alternative Temporal Metrics + Butkuviene Aggregation
    # ------------------------------------------------------------------
    runs_rec = {k: list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float))) for k, g in episodes.groupby(["cohort", "record"])}
    extra_rows = []
    for r in lm6_def.itertuples(index=False):
        w0, w1 = float(r.onset_sec) - 21600.0, float(r.onset_sec)
        clips = [(max(0.0, a - w0), min(21600.0, b - w0)) for a, b in runs_rec[(r.cohort, r.record)] if a < w1 and b > w0]
        durs = [b - a for a, b in clips]
        extra_rows.append(dict(
            butkuviene_agg=butkuviene_aggregation(clips, 21600.0),
            max_occ_30m=max_occupancy_subwindow(clips, 21600.0, 1800.0),
            max_occ_1h=max_occupancy_subwindow(clips, 21600.0, 3600.0),
            af_dur_cv=(float(np.std(durs) / np.mean(durs)) if len(durs) >= 2 and np.mean(durs) > 0 else 0.0),
            max_af_sec=float(max(durs)) if durs else 0.0,
            episodes_per_hr=len(clips) / 6.0,
        ))
    edf = pd.concat([lm6_def, pd.DataFrame(extra_rows)], axis=1)

    # IPCW for LOCO Macro AUROC when added to Burden
    t60 = np.minimum(edf["remaining_sec"].to_numpy(float), 3600.0)
    e60 = edf["terminated"].to_numpy(bool)
    c_ev = (~e60) & (edf["remaining_sec"].to_numpy(float) < 3600.0)
    km = KaplanMeierFitter().fit(t60, event_observed=c_ev.astype(int))
    y1h = (e60 & (edf["remaining_sec"].to_numpy(float) <= 3600.0)).astype(float)
    w1h = np.array([0.0 if c_ev[i] else 1.0 / max(float(km.predict(t60[i] if y1h[i] == 1 else 3600.0)), 0.05) for i in range(len(edf))])
    w1h[w1h > 0] *= (w1h > 0).sum() / w1h[w1h > 0].sum()
    cohorts = sorted(edf["cohort"].unique().tolist())

    alt_metrics = [
        ("charitos_density", "density", "Normalized shortest-span integral (Charitos 2012)"),
        ("butkuviene_aggregation", "butkuviene_agg", "Normalized non-AF gap Gini clustering (Butkuviene 2024)"),
        ("longest_share", "longest_share", "Longest AF run / total AF in 6h"),
        ("episodes_per_hour", "episodes_per_hr", "AF episode count / 6h"),
        ("median_af_dur_sec", "median_sec", "Median AF episode duration in 6h"),
        ("max_af_dur_sec", "max_af_sec", "Maximum AF episode duration in 6h"),
        ("af_dur_cv", "af_dur_cv", "AF episode duration coefficient of variation"),
        ("recency_sec", "recency_sec", "Time since last AF offset in 6h"),
        ("max_occ_30m", "max_occ_30m", "Max 30-min sub-window AF occupancy"),
        ("max_occ_1h", "max_occ_1h", "Max 1-h sub-window AF occupancy"),
        ("exp_occ_15m", "exp_occ_15m", "Exponential occupancy (tau=15m, t_1/2=10.4m)"),
        ("exp_occ_60m", "exp_occ_60m", "Exponential occupancy (tau=60m, t_1/2=41.6m)"),
        ("exp_trans_60m", "exp_trans_60m", "Exponential transition count (tau=60m, t_1/2=41.6m)"),
    ]
    alt_rows = []
    for name, col, desc in alt_metrics:
        m_res = fit_mundlak_col(edf, col)
        # LOCO Macro AUROC for Burden + metric
        p_oof = np.zeros(len(edf))
        for c in cohorts:
            tr, te = edf["cohort"] != c, edf["cohort"] == c
            sc = StandardScaler()
            Xtr = sc.fit_transform(edf.loc[tr, ["burden", col]].fillna(edf.loc[tr, col].median()))
            Xte = sc.transform(edf.loc[te, ["burden", col]].fillna(edf.loc[tr, col].median()))
            clf = LogisticRegression(C=1.0).fit(Xtr, edf.loc[tr, "event_60m"].astype(int))
            p_oof[te] = clf.predict_proba(Xte)[:, 1]
        aucs = [roc_auc_score(y1h[(edf["cohort"] == c) & (w1h > 0)], p_oof[(edf["cohort"] == c) & (w1h > 0)], sample_weight=w1h[(edf["cohort"] == c) & (w1h > 0)]) for c in cohorts]
        alt_rows.append(dict(
            metric=name, description=desc,
            hr_within_1sd=m_res["hr_within"], p_within=m_res["p_within"],
            hr_between_1sd=m_res["hr_between"], p_between=m_res["p_between"],
            loco_macro_auroc_plus_burden=float(np.mean(aucs)),
        ))

    pd.DataFrame(alt_rows).to_csv(OUT_DIR / "alternative_temporal_metrics.csv", index=False)

    print("=== Experiment 4: Cohort Saturation & Mundlak Sensitivity ===")
    print(pd.DataFrame(sat_rows)[["row_type", "cohort", "n_total_6m", "pct_d_ge_099", "hr_within", "p_within", "hr_between", "p_between"]].to_string(index=False))
    print("\n=== Experiment 5: Alternative Temporal Metrics (per +1 SD, Burden-Adjusted) ===")
    print(pd.DataFrame(alt_rows)[["metric", "hr_within_1sd", "p_within", "hr_between_1sd", "p_between", "loco_macro_auroc_plus_burden"]].to_string(index=False))


if __name__ == "__main__":
    main()
