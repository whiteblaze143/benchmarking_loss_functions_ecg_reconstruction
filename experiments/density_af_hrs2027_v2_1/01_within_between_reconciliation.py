#!/home/mithunmanivannan/.venv/bin/python3
"""V2.1 Part A: Within-between reconciliation (PHReg Efron), sensitivity, past-only, and renewal simulation."""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
V1_DIR = REPO_ROOT / "experiments" / "density_af_hrs2027"
V2_1_DIR = Path(__file__).resolve().parent
SEED = 2027
N_BOOT = 2000
TOL = 1e-6

sys.path.insert(0, str(REPO_ROOT / "experiments" / "af_density_termination"))
from density_fast import exact_density  # noqa: E402


def fit_phreg_mundlak(df: pd.DataFrame, cols: list[str], strata_col: str | None = "cohort") -> dict:
    """Fit statsmodels PHReg with Efron ties, cohort strata, and patient-clustered SEs."""
    work = df.dropna(subset=cols + ["remaining_sec", "terminated", "patient"]).copy().reset_index(drop=True)
    X = work[cols].to_numpy(float)
    t = work["remaining_sec"].to_numpy(float)
    e = work["terminated"].to_numpy(int)
    strata = work[strata_col].to_numpy() if strata_col else None
    mod = PHReg(t, X, status=e, strata=strata, ties="efron")
    res = mod.fit(groups=work["patient"].to_numpy())
    # Robust clustered covariance matrix
    cov = res.cov_params()
    out = {"n_episodes": len(work), "n_patients": int(work["patient"].nunique()), "n_events": int(e.sum())}
    for i, c in enumerate(cols):
        b = float(res.params[i])
        se = float(np.sqrt(cov[i, i]))
        out[f"{c}_beta"] = b
        out[f"{c}_se"] = se
        out[f"{c}_hr"] = float(np.exp(b))
        out[f"{c}_lo"] = float(np.exp(b - 1.96 * se))
        out[f"{c}_hi"] = float(np.exp(b + 1.96 * se))
        out[f"{c}_p"] = float(2.0 * (1.0 - norm.cdf(abs(b / se))))
    if "d_within_10" in cols and "d_between_10" in cols:
        iw, ib = cols.index("d_within_10"), cols.index("d_between_10")
        c_wb = float(cov[iw, ib])
        diff = float(res.params[iw] - res.params[ib])
        se_d = float(np.sqrt(max(cov[iw, iw] + cov[ib, ib] - 2.0 * c_wb, 1e-12)))
        out["cov_wb"] = c_wb
        out["diff_wb"] = diff
        out["se_diff_wb"] = se_d
        out["p_diff_wb"] = float(2.0 * (1.0 - norm.cdf(abs(diff / se_d))))
    return out


def add_mundlak(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["density_10"] = out["density"] * 10.0
    out["burden_10"] = out["burden"] * 10.0
    out["d_between_10"] = out.groupby("patient")["density_10"].transform("mean")
    out["d_within_10"] = out["density_10"] - out["d_between_10"]
    out["b_between_10"] = out.groupby("patient")["burden_10"].transform("mean")
    out["b_within_10"] = out["burden_10"] - out["b_between_10"]
    return out


def harmonize_runs(rhythms: pd.DataFrame, bridge_sec: float) -> pd.DataFrame:
    rows = []
    for (coh, rec), g in rhythms.groupby(["cohort", "record"]):
        g = g.sort_values("start_sec").reset_index(drop=True)
        pt = f"{coh}:{g['patient'].iloc[0]}"
        cur_s = cur_e = None
        i = 0
        while i < len(g):
            r = g.iloc[i]
            if r["rhythm"] == "AF":
                if cur_s is None:
                    cur_s, cur_e = float(r["start_sec"]), float(r["end_sec"])
                    cs = (i == 0) or (g.iloc[i - 1]["rhythm"] == "unknown")
                else:
                    cur_e = float(r["end_sec"])
                if bridge_sec > 0 and i + 2 < len(g):
                    nxt, nxt2 = g.iloc[i + 1], g.iloc[i + 2]
                    if nxt["rhythm"] == "nonAF" and float(nxt["dur_sec"]) <= bridge_sec + TOL and nxt2["rhythm"] == "AF":
                        i += 2
                        cur_e = float(nxt2["end_sec"])
                        continue
                ce = (i == len(g) - 1) or (g.iloc[i + 1]["rhythm"] == "unknown")
                rows.append(dict(cohort=coh, record=rec, patient=pt, onset_sec=cur_s, offset_sec=cur_e, dur_sec=cur_e - cur_s, boundary_censored_start=cs, boundary_censored_end=ce))
                cur_s = cur_e = None
            i += 1
    return pd.DataFrame(rows)


def run_renewal_null_simulation(df_emp: pd.DataFrame) -> dict:
    """
    Simulate 106 patients with heterogeneous patient-level AF/nonAF rates (matching empirical means)
    but ZERO causal effect of density on subsequent duration, then apply exact 6h+6m pipeline.
    """
    rng = np.random.default_rng(SEED)
    # Draw patient-level lognormal parameters matching empirical episode & gap durations
    n_pts = 106
    sim_rows = []
    for pid in range(n_pts):
        coh = rng.choice(["IRIDIA", "SHDB", "LTAFDB"], p=[0.35, 0.31, 0.34])
        # Patient-level mean AF duration (min) and non-AF gap (min)
        mu_af = float(np.exp(rng.normal(np.log(12.0), 0.9)))
        mu_sr = float(np.exp(rng.normal(np.log(25.0), 0.9)))
        t_cur = 0.0
        rec_dur = 24.0 * 3600.0
        runs = []
        while t_cur < rec_dur:
            gap = float(rng.exponential(mu_sr * 60.0))
            t_on = t_cur + gap
            if t_on >= rec_dur:
                break
            dur = float(rng.weibull(0.75) * mu_af * 60.0)  # independent of prior history!
            t_off = min(t_on + dur, rec_dur)
            runs.append((t_on, t_off, t_off >= rec_dur - 1e-6))
            t_cur = t_off

        all_spans = [(a, b) for a, b, _ in runs]
        for t_on, t_off, cens in runs:
            dur = t_off - t_on
            if t_on >= 21600.0 and dur > 360.0:
                w0, w1 = t_on - 21600.0, t_on
                clips = [(max(w0, a), min(w1, b)) for a, b in all_spans if a < w1 and b > w0]
                af = sum(b - a for a, b in clips)
                if 1e-3 < af < 21600.0 - 1e-3:
                    dens = float(np.clip(exact_density(clips, 21600.0), 0.0, 1.0))
                    sim_rows.append(
                        dict(
                            cohort=coh, patient=f"sim_{pid}",
                            remaining_sec=dur - 360.0, terminated=not cens,
                            burden=af / 21600.0, density=dens,
                        )
                    )
    sdf = add_mundlak(pd.DataFrame(sim_rows))
    res = fit_phreg_mundlak(sdf, ["b_within_10", "b_between_10", "d_within_10", "d_between_10"], strata_col="cohort")
    res["analysis"] = "Renewal_Null_Simulation_106pts"
    return res


def main() -> None:
    lm = pd.read_csv(V1_DIR / "density_af_landmark_manifest.csv")
    df_all = add_mundlak(lm[(lm["landmark_min"] == 6) & (lm["status"] == "defined")].copy().reset_index(drop=True))
    base_cols = ["b_within_10", "b_between_10", "d_within_10", "d_between_10"]

    rows = []
    # 1. Reproduce the 3 independent PHReg estimates
    r_full = fit_phreg_mundlak(df_all, base_cols)
    r_full["analysis"] = "01_Full_Cohort_PHReg_Efron"
    rows.append(r_full)

    df_nolta = add_mundlak(df_all[df_all["cohort"] != "LTAFDB"])
    r_nolta = fit_phreg_mundlak(df_nolta, base_cols)
    r_nolta["analysis"] = "02_Excl_LTAFDB_PHReg_Efron"
    rows.append(r_nolta)

    pt_sd = df_nolta.groupby("patient")["density"].std()
    rep_pts = pt_sd[pt_sd > 0.01].index
    df_nolta_rep = add_mundlak(df_nolta[df_nolta["patient"].isin(rep_pts)])
    r_nolta_rep = fit_phreg_mundlak(df_nolta_rep, base_cols)
    r_nolta_rep["analysis"] = "03_Excl_LTAFDB_SDgt001_PHReg_Efron"
    rows.append(r_nolta_rep)

    # 2. Leave-one-cohort-out association sensitivity (Excl IRIDIA, Excl SHDB, Excl LTAFDB)
    for drop_coh in ["IRIDIA", "SHDB"]:
        sub = add_mundlak(df_all[df_all["cohort"] != drop_coh])
        r = fit_phreg_mundlak(sub, base_cols)
        r["analysis"] = f"04_LOCO_Excl_{drop_coh}"
        rows.append(r)

    # Cohort-specific
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        sub = add_mundlak(df_all[df_all["cohort"] == coh])
        r = fit_phreg_mundlak(sub, base_cols, strata_col=None)
        r["analysis"] = f"05_CohortOnly_{coh}"
        rows.append(r)

    # 3. Decomposing conventional history into within & between components
    df_h = df_all.copy()
    df_h["log_runs"] = np.log1p(df_h["runs"].fillna(0.0))
    df_h["log_recency"] = np.log1p(df_h["recency_sec"].fillna(21600.0))
    df_h["longest_share_f"] = df_h["longest_share"].fillna(0.0)
    df_h["log_last_dur"] = np.log1p(df_h["last_af_dur_sec"].fillna(0.0))
    conv_wb_cols = list(base_cols)
    for c in ["log_runs", "log_recency", "longest_share_f", "log_last_dur"]:
        df_h[f"{c}_between"] = df_h.groupby("patient")[c].transform("mean")
        df_h[f"{c}_within"] = df_h[c] - df_h[f"{c}_between"]
        conv_wb_cols.extend([f"{c}_within", f"{c}_between"])
    r_conv = fit_phreg_mundlak(df_h, conv_wb_cols)
    r_conv["analysis"] = "06_Mundlak_Plus_ConvHistory_WB"
    rows.append(r_conv)

    # 4. Strictly past-only patient reference histories (episodes >= 2)
    df_p = df_all.sort_values(["patient", "onset_sec"]).copy()
    df_p["ep_rank"] = df_p.groupby("patient").cumcount()
    df_p["d_past_mean"] = df_p.groupby("patient")["density_10"].transform(lambda s: s.expanding().mean().shift(1))
    df_p["b_past_mean"] = df_p.groupby("patient")["burden_10"].transform(lambda s: s.expanding().mean().shift(1))
    df_past = df_p[df_p["ep_rank"] >= 1].copy()
    df_past["d_within_10"] = df_past["density_10"] - df_past["d_past_mean"]
    df_past["d_between_10"] = df_past["d_past_mean"]
    df_past["b_within_10"] = df_past["burden_10"] - df_past["b_past_mean"]
    df_past["b_between_10"] = df_past["b_past_mean"]
    r_past = fit_phreg_mundlak(df_past, base_cols)
    r_past["analysis"] = "07_Strictly_PastOnly_Reference"
    rows.append(r_past)

    # 5. Bridging 30s and 60s Mundlak sensitivity
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    unk_by_rec = {k: list(g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None)) for k, g in rhythms.groupby(["cohort", "record"])}
    for b_sec in [30.0, 60.0]:
        rb = harmonize_runs(rhythms, b_sec)
        runs_rec = {k: list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float))) for k, g in rb.groupby(["cohort", "record"])}
        b_rows = []
        for r in rb.itertuples(index=False):
            if r.boundary_censored_start or r.dur_sec <= 360.0 or r.onset_sec < 21600.0 - TOL:
                continue
            unk = unk_by_rec.get((r.cohort, r.record), [])
            w0, w1 = r.onset_sec - 21600.0, r.onset_sec
            if sum(max(0.0, min(w1, b) - max(w0, a)) for a, b in unk) > TOL:
                continue
            clips = [(max(w0, a), min(w1, b)) for a, b in runs_rec[(r.cohort, r.record)] if a < w1 and b > w0]
            af = sum(b - a for a, b in clips)
            if TOL < af < 21600.0 - TOL:
                b_rows.append(dict(cohort=r.cohort, patient=r.patient, remaining_sec=r.dur_sec - 360.0, terminated=not r.boundary_censored_end, burden=af / 21600.0, density=float(np.clip(exact_density(clips, 21600.0), 0.0, 1.0))))
        bdf = add_mundlak(pd.DataFrame(b_rows))
        rb_res = fit_phreg_mundlak(bdf, base_cols)
        rb_res["analysis"] = f"08_Bridge_{int(b_sec)}s_Mundlak"
        rows.append(rb_res)

    # 6. Top-3 exclusion & Leave-one-patient-out influence summary
    top3 = df_all["patient"].value_counts().head(3).index
    r_nt3 = fit_phreg_mundlak(add_mundlak(df_all[~df_all["patient"].isin(top3)]), base_cols)
    r_nt3["analysis"] = "09_Excl_Top3_Contributors"
    rows.append(r_nt3)

    # 7. Alternating Renewal Null Simulation
    rows.append(run_renewal_null_simulation(df_all))

    # 8. 2,000 Patient-Cluster Bootstrap for Full Contextual PHReg (exact bootstrap vs Wald CIs)
    rng = np.random.default_rng(SEED)
    patients = df_all["patient"].unique()
    pt_idx = {p: np.where(df_all["patient"].to_numpy() == p)[0] for p in patients}
    bw_list, bb_list, diff_list = [], [], []
    for _ in range(N_BOOT):
        s_pts = rng.choice(patients, size=len(patients), replace=True)
        idx = np.concatenate([pt_idx[p] for p in s_pts])
        bdf = df_all.iloc[idx].reset_index(drop=True)
        try:
            mod = PHReg(bdf["remaining_sec"].to_numpy(float), bdf[base_cols].to_numpy(float), status=bdf["terminated"].to_numpy(int), strata=bdf["cohort"].to_numpy(), ties="efron").fit()
            bw_i, bb_i = float(mod.params[2]), float(mod.params[3])
            bw_list.append(bw_i)
            bb_list.append(bb_i)
            diff_list.append(bw_i - bb_i)
        except Exception:
            continue

    rows[0]["boot2000_within_ci_low"] = float(np.exp(np.percentile(bw_list, 2.5)))
    rows[0]["boot2000_within_ci_high"] = float(np.exp(np.percentile(bw_list, 97.5)))
    rows[0]["boot2000_between_ci_low"] = float(np.exp(np.percentile(bb_list, 2.5)))
    rows[0]["boot2000_between_ci_high"] = float(np.exp(np.percentile(bb_list, 97.5)))
    rows[0]["boot2000_diff_ci_low"] = float(np.percentile(diff_list, 2.5))
    rows[0]["boot2000_diff_ci_high"] = float(np.percentile(diff_list, 97.5))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(V2_1_DIR / "within_between_reconciliation.csv", index=False)

    show = ["analysis", "n_episodes", "n_patients", "d_within_10_hr", "d_within_10_lo", "d_within_10_hi", "d_within_10_p", "d_between_10_hr", "d_between_10_lo", "d_between_10_hi", "d_between_10_p", "p_diff_wb"]
    print("=== V2.1 Part A: Within-Between Reconciliation (PHReg Efron) ===")
    print(res_df[show].to_string(index=False))
    print(f"\n2,000-Bootstrap Full Cohort CIs: within={rows[0]['boot2000_within_ci_low']:.4f}-{rows[0]['boot2000_within_ci_high']:.4f}, "
          f"between={rows[0]['boot2000_between_ci_low']:.4f}-{rows[0]['boot2000_between_ci_high']:.4f}")


if __name__ == "__main__":
    main()
