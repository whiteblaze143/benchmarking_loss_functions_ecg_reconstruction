#!/home/mithunmanivannan/.venv/bin/python3
"""
Zenodo v6 (10.5281/zenodo.23921320) Viability Audit — Step 3:
Use Case A: External 4th Cohort Viability for AF Episode Termination Survival Benchmark
Use Case B: Strict Blinded Eligibility & Statistical Power Audit for DENSITY-AF-LONG (0-48h -> 48-96h)
"""
import os
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student_t, nct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "experiments/zenodo_v6_viability_audit"
RES = AUDIT / "results"
FIG = AUDIT / "figures"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "viability_audit_local"
BENCH_INV = ROOT / "experiments/af_termination_survival_benchmark/results/cohort_inventory.csv"

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def window_coverage_known(iv_df: pd.DataFrame, t0: float, t1: float):
    """Return total duration in [t0, t1) spent in AF, nonAF, unknown, and intersected AF intervals."""
    s = np.maximum(iv_df["start_sec"].values, t0)
    e = np.minimum(iv_df["end_sec"].values, t1)
    m = e > s
    if not np.any(m):
        return 0.0, 0.0, t1 - t0, []
    s, e, rhy = s[m], e[m], iv_df["rhythm"].values[m]
    durs = e - s
    af_s = float(np.sum(durs[rhy == "AF"]))
    nonaf_s = float(np.sum(durs[rhy == "nonAF"]))
    unk_s = float(np.sum(durs[rhy == "unknown"]))
    af_ivs = [(float(a - t0), float(b - t0)) for a, b, r in zip(s, e, rhy) if r == "AF"]
    return af_s, nonaf_s, unk_s, af_ivs


def min_detectable_partial_r2(n_pts: int, n_covs_total: int = 3, alpha: float = 0.05, power: float = 0.80):
    """Exact two-sided partial R^2 detectable with 80% power for OLS with k=3 covariates (df = N - k - 1)."""
    df = n_pts - n_covs_total - 1
    if df <= 2:
        return np.nan, np.nan
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df))

    def pow_err(ncp):
        p_hi = float(np.nan_to_num(nct.sf(t_crit, df, ncp), nan=1.0))
        p_lo = float(np.nan_to_num(nct.cdf(-t_crit, df, ncp), nan=0.0))
        return float((p_hi + p_lo) - power)

    ncp_req = brentq(pow_err, 0.01, 10.0)
    r2 = float((ncp_req ** 2) / (ncp_req ** 2 + n_pts))
    return r2, float(np.sqrt(r2))


def evaluate_termination_viability(iv_all: pd.DataFrame, gap_s: int):
    # Patient burden classification
    pt_pheno = []
    for sid, g in iv_all.groupby("patient", sort=True):
        af_s = float(g.loc[g["rhythm"] == "AF", "dur_sec"].sum())
        nonaf_s = float(g.loc[g["rhythm"] == "nonAF", "dur_sec"].sum())
        known_s = af_s + nonaf_s
        b_tot = af_s / known_s if known_s > 0 else np.nan
        if af_s <= 1e-6:
            cat = "No_AF"
        elif b_tot >= 0.99:
            cat = "Continuous_or_NearContinuous_AF"
        else:
            cat = "Intermittent_AF"
        pt_pheno.append({"patient": sid, "af_hours": af_s / 3600.0, "known_hours": known_s / 3600.0, "burden": b_tot, "phenotype": cat})
    pheno_df = pd.DataFrame(pt_pheno)

    # Extract AF runs & cascade
    all_runs = []
    lm_strict_rows = []
    lm_tol5_rows = []
    multiday_counts = {12: {"strict": 0, "tol5": 0, "def_strict": 0, "def_tol5": 0},
                       24: {"strict": 0, "tol5": 0, "def_strict": 0, "def_tol5": 0},
                       48: {"strict": 0, "tol5": 0, "def_strict": 0, "def_tol5": 0}}

    for sid, g in iv_all.groupby("patient", sort=True):
        g = g.sort_values("start_sec").reset_index(drop=True)
        n_iv = len(g)
        for i in range(n_iv):
            if g.loc[i, "rhythm"] != "AF":
                continue
            t0 = float(g.loc[i, "start_sec"])
            t1 = float(g.loc[i, "end_sec"])
            dur = float(g.loc[i, "dur_sec"])
            known_onset = (i > 0) and (g.loc[i - 1, "rhythm"] == "nonAF")
            terminated = (i + 1 < n_iv) and (g.loc[i + 1, "rhythm"] == "nonAF")
            cens_reason = "observed_nonAF" if terminated else ("unknown_gap" if (i + 1 < n_iv and g.loc[i + 1, "rhythm"] == "unknown") else "recording_end")
            surv_6m = dur > 360.0
            rem_sec = dur - 360.0
            ev_60m = bool(terminated and rem_sec <= 3600.0)
            cens_b60 = bool((not terminated) and rem_sec < 3600.0)

            all_runs.append({"patient": sid, "known_onset": known_onset, "surv_6m": surv_6m, "terminated": terminated})

            if not (known_onset and surv_6m):
                continue

            # 6h pre-onset window [t0 - 21600, t0)
            if t0 >= 21600.0:
                af6, nonaf6, unk6, af_ivs6 = window_coverage_known(g, t0 - 21600.0, t0)
                unk_frac6 = unk6 / 21600.0
                known6 = af6 + nonaf6
                b6_all = af6 / 21600.0
                b6_known = af6 / known6 if known6 > 0 else np.nan
                dens6 = exact_density(af_ivs6, 21600.0) if (0.0 < b6_all < 1.0 and unk_frac6 <= 1e-6) else np.nan
                dens6_tol5 = exact_density(af_ivs6, 21600.0) if (0.0 < b6_known < 1.0 and unk_frac6 <= 0.05) else np.nan

                base_rec = {
                    "patient": sid, "onset_sec": t0, "offset_sec": t1, "dur_sec": dur,
                    "remaining_sec": rem_sec, "terminated": terminated,
                    "event_60m": ev_60m, "censored_before_60m": cens_b60,
                    "cens_reason": cens_reason, "w6h_unk_frac": unk_frac6,
                    "w6h_burden_known": b6_known, "w6h_density_strict": dens6, "w6h_density_tol5": dens6_tol5,
                }
                if unk_frac6 <= 1e-6:
                    lm_strict_rows.append(base_rec)
                if unk_frac6 <= 0.05:
                    lm_tol5_rows.append(base_rec)

            # Longer lookbacks (12h, 24h, 48h)
            for l_hr in [12, 24, 48]:
                l_sec = l_hr * 3600.0
                if t0 >= l_sec:
                    af_l, nonaf_l, unk_l, _ = window_coverage_known(g, t0 - l_sec, t0)
                    uf_l = unk_l / l_sec
                    kl = af_l + nonaf_l
                    bl = af_l / kl if kl > 0 else np.nan
                    if uf_l <= 1e-6:
                        multiday_counts[l_hr]["strict"] += 1
                        if 0.0 < bl < 1.0:
                            multiday_counts[l_hr]["def_strict"] += 1
                    if uf_l <= 0.05:
                        multiday_counts[l_hr]["tol5"] += 1
                        if 0.0 < bl < 1.0:
                            multiday_counts[l_hr]["def_tol5"] += 1

    runs_df = pd.DataFrame(all_runs)
    lm_s = pd.DataFrame(lm_strict_rows)
    lm_t = pd.DataFrame(lm_tol5_rows)

    # Sequential personalization depth (on <=5% unk 6m landmarks & strict 0% unk)
    def seq_depth_counts(df_lm: pd.DataFrame):
        if len(df_lm) == 0:
            return {"0_prior": 0, "1_prior": 0, "2_prior": 0, "3_to_5_prior": 0, "gt5_prior": 0, "n_within_var_pts": 0}
        depths = []
        for sid, grp in df_lm.groupby("patient"):
            grp = grp.sort_values("onset_sec").reset_index(drop=True)
            for pos in range(len(grp)):
                cur_tL = float(grp.loc[pos, "onset_sec"]) + 360.0
                n_res = 0
                for p in range(pos):
                    p_tL = float(grp.loc[p, "onset_sec"]) + 360.0
                    p_off = float(grp.loc[p, "offset_sec"])
                    if (grp.loc[p, "event_60m"] and p_off <= cur_tL) or ((not grp.loc[p, "event_60m"]) and (not grp.loc[p, "censored_before_60m"]) and p_tL + 3600.0 <= cur_tL):
                        n_res += 1
                depths.append(n_res)
        d_arr = np.asarray(depths)
        def_col = "w6h_density_tol5" if "w6h_density_tol5" in df_lm.columns and df_lm["w6h_density_strict"].isna().all() else "w6h_density_strict"
        n_wvar = int((df_lm[df_lm[def_col].notna()].groupby("patient")[def_col].std().fillna(0.0) > 1e-6).sum())
        return {
            "0_prior": int(np.sum(d_arr == 0)),
            "1_prior": int(np.sum(d_arr == 1)),
            "2_prior": int(np.sum(d_arr == 2)),
            "3_to_5_prior": int(np.sum((d_arr >= 3) & (d_arr <= 5))),
            "gt5_prior": int(np.sum(d_arr >= 6)),
            "n_within_var_pts": n_wvar,
        }

    sd_strict = seq_depth_counts(lm_s)
    sd_tol5 = seq_depth_counts(lm_t)

    summary = {
        "gap_threshold_sec": gap_s,
        "n_patients_total": int(len(pheno_df)),
        "n_pts_no_af": int((pheno_df["phenotype"] == "No_AF").sum()),
        "n_pts_intermittent_af": int((pheno_df["phenotype"] == "Intermittent_AF").sum()),
        "n_pts_continuous_af": int((pheno_df["phenotype"] == "Continuous_or_NearContinuous_AF").sum()),
        "n_raw_af_runs_g0": int(len(runs_df)),
        "n_raw_af_patients": int(runs_df["patient"].nunique()) if len(runs_df) else 0,
        "n_known_onset_runs": int(runs_df["known_onset"].sum()) if len(runs_df) else 0,
        "n_known_onset_surv_6m_any_hist": int((runs_df["known_onset"] & runs_df["surv_6m"]).sum()) if len(runs_df) else 0,
        "n_lm6m_strict_0pct_unk": int(len(lm_s)),
        "n_lm6m_strict_patients": int(lm_s["patient"].nunique()) if len(lm_s) else 0,
        "n_lm6m_strict_event60m": int(lm_s["event_60m"].sum()) if len(lm_s) else 0,
        "n_lm6m_strict_terminated_all": int(lm_s["terminated"].sum()) if len(lm_s) else 0,
        "n_lm6m_strict_def_density": int(lm_s["w6h_density_strict"].notna().sum()) if len(lm_s) else 0,
        "n_lm6m_strict_def_density_pts": int(lm_s.loc[lm_s["w6h_density_strict"].notna(), "patient"].nunique()) if len(lm_s) else 0,
        "n_lm6m_strict_pts_ge2_def": int((lm_s[lm_s["w6h_density_strict"].notna()].groupby("patient").size() >= 2).sum()) if len(lm_s) else 0,
        "n_lm6m_strict_within_var_pts": sd_strict["n_within_var_pts"],
        "n_lm6m_tol5pct_unk": int(len(lm_t)),
        "n_lm6m_tol5pct_patients": int(lm_t["patient"].nunique()) if len(lm_t) else 0,
        "n_lm6m_tol5pct_event60m": int(lm_t["event_60m"].sum()) if len(lm_t) else 0,
        "n_lm6m_tol5pct_terminated_all": int(lm_t["terminated"].sum()) if len(lm_t) else 0,
        "n_lm6m_tol5pct_def_density": int(lm_t["w6h_density_tol5"].notna().sum()) if len(lm_t) else 0,
        "n_lm6m_tol5pct_def_density_pts": int(lm_t.loc[lm_t["w6h_density_tol5"].notna(), "patient"].nunique()) if len(lm_t) else 0,
        "strict_seq_gt5_prior_eps": sd_strict["gt5_prior"],
        "tol5_seq_3to5_prior_eps": sd_tol5["3_to_5_prior"],
        "tol5_seq_gt5_prior_eps": sd_tol5["gt5_prior"],
        "n_lm6m_24h_tol5_def": multiday_counts[24]["def_tol5"],
        "n_lm6m_48h_tol5_def": multiday_counts[48]["def_tol5"],
    }
    return summary, pheno_df, lm_s, lm_t


def evaluate_density_af_long_blinded(iv_all: pd.DataFrame, gap_s: int):
    """
    STRICTLY BLINDED ELIGIBILITY & POWER AUDIT:
    Does NOT inspect AF vs nonAF inside the outcome window [W_hist, W_hist + W_out)!
    Only checks out_valid_frac = (AF + nonAF) / W_out, plus historical [0, W_hist) eligibility.
    """
    rows = []
    window_pairs = [
        ("0_24h_to_24_48h", 24 * 3600.0, 24 * 3600.0),
        ("0_48h_to_48_96h_SAP_Primary", 48 * 3600.0, 48 * 3600.0),
        ("0_72h_to_72_144h", 72 * 3600.0, 72 * 3600.0),
    ]
    for wp_lbl, w_h, w_o in window_pairs:
        pt_checks = []
        for sid, g in iv_all.groupby("patient", sort=True):
            t_max = float(g["end_sec"].max())
            if t_max < w_h + w_o - 1.0:
                pt_checks.append({"patient": sid, "has_duration": False, "hist_valid_frac": 0.0, "out_valid_frac": 0.0, "hist_b": np.nan, "hist_density_def": False})
                continue
            af_h, nonaf_h, _, _ = window_coverage_known(g, 0.0, w_h)
            hist_vf = (af_h + nonaf_h) / w_h
            hist_b = af_h / (af_h + nonaf_h) if (af_h + nonaf_h) > 0 else np.nan
            # Outcome window: ONLY sum known (AF + nonAF) fraction — strictly blinded to outcome burden!
            af_o, nonaf_o, _, _ = window_coverage_known(g, w_h, w_h + w_o)
            out_vf = (af_o + nonaf_o) / w_o
            pt_checks.append({
                "patient": sid,
                "has_duration": True,
                "hist_valid_frac": hist_vf,
                "out_valid_frac": out_vf,
                "hist_b": hist_b,
                "hist_density_def": bool(np.isfinite(hist_b) and (0.0 < hist_b < 1.0)),
            })
        pc_df = pd.DataFrame(pt_checks)
        for gate in [0.70, 0.80, 0.90]:
            m_dur = pc_df["has_duration"]
            m_cov = m_dur & (pc_df["hist_valid_frac"] >= gate) & (pc_df["out_valid_frac"] >= gate)
            m_elig = m_cov & pc_df["hist_density_def"]
            n_elig = int(m_elig.sum())
            min_r2, min_r = min_detectable_partial_r2(n_elig)
            rows.append({
                "gap_threshold_sec": gap_s,
                "window_pair": wp_lbl,
                "coverage_gate": gate,
                "n_total_patients": int(len(pc_df)),
                "n_sufficient_duration": int(m_dur.sum()),
                "n_pass_coverage_both": int(m_cov.sum()),
                "n_eligible_defined_hist_density": n_elig,
                "min_detectable_partial_r2_80pwr": min_r2,
                "min_detectable_partial_r_80pwr": min_r,
            })
    return rows


def main():
    term_rows = []
    long_rows = []
    pheno_10 = None
    lm_s10 = None
    lm_t10 = None

    for gap_s in [10, 5, 30]:
        iv_all = pd.read_parquet(LOCAL_OUT / f"rhythm_intervals_gap{gap_s}s.parquet")
        s_row, pheno_df, lm_s, lm_t = evaluate_termination_viability(iv_all, gap_s)
        term_rows.append(s_row)
        long_rows.extend(evaluate_density_af_long_blinded(iv_all, gap_s))
        if gap_s == 10:
            pheno_10 = pheno_df
            lm_s10 = lm_s
            lm_t10 = lm_t

    term_df = pd.DataFrame(term_rows)
    long_df = pd.DataFrame(long_rows)
    term_df.to_csv(RES / "termination_benchmark_viability.csv", index=False)
    long_df.to_csv(RES / "density_af_long_eligibility_blinded.csv", index=False)

    # Compare Zenodo v6 vs existing 3 Holter cohorts
    holter_inv = pd.read_csv(BENCH_INV)
    pt_cov_10 = pd.read_csv(LOCAL_OUT / "per_patient_coverage_audit.csv")
    z10 = term_df[term_df["gap_threshold_sec"] == 10].iloc[0]
    comp_rows = []
    for _, r in holter_inv[holter_inv["cohort"] != "TOTAL"].iterrows():
        comp_rows.append({
            "cohort": r["cohort"],
            "n_recordings": int(r["n_recordings"]),
            "n_patients": int(r["n_patients"]),
            "total_monitoring_hours": float(r["total_monitoring_hours"]),
            "known_rhythm_hours": float(r["known_rhythm_hours"]),
            "n_harmonized_runs_g0": int(r["n_harmonized_runs_g0"]),
            "n_landmark_6m_episodes": int(r["n_landmark_6m_episodes"]),
            "n_landmark_6m_patients": int(r["n_landmark_6m_patients"]),
            "n_defined_6h_density_episodes": int(r["n_defined_6h_density_episodes"]),
            "n_defined_6h_density_patients": int(r["n_defined_6h_density_patients"]),
            "rule": "Canonical Holter (0% unknown in 6h pre-onset)",
        })
    comp_rows.append({
        "cohort": "ZENODO_V6_STRICT",
        "n_recordings": 39,
        "n_patients": 39,
        "total_monitoring_hours": float(pt_cov_10["nominal_hours"].sum()),
        "known_rhythm_hours": float(pt_cov_10["gap10s_known_hours"].sum()),
        "n_harmonized_runs_g0": int(z10["n_raw_af_runs_g0"]),
        "n_landmark_6m_episodes": int(z10["n_lm6m_strict_0pct_unk"]),
        "n_landmark_6m_patients": int(z10["n_lm6m_strict_patients"]),
        "n_defined_6h_density_episodes": int(z10["n_lm6m_strict_def_density"]),
        "n_defined_6h_density_patients": int(z10["n_lm6m_strict_def_density_pts"]),
        "rule": "gap=10s, strict 0% unknown in 6h pre-onset",
    })
    comp_rows.append({
        "cohort": "ZENODO_V6_TOL5PCT",
        "n_recordings": 39,
        "n_patients": 39,
        "total_monitoring_hours": float(pt_cov_10["nominal_hours"].sum()),
        "known_rhythm_hours": float(pt_cov_10["gap10s_known_hours"].sum()),
        "n_harmonized_runs_g0": int(z10["n_raw_af_runs_g0"]),
        "n_landmark_6m_episodes": int(z10["n_lm6m_tol5pct_unk"]),
        "n_landmark_6m_patients": int(z10["n_lm6m_tol5pct_patients"]),
        "n_defined_6h_density_episodes": int(z10["n_lm6m_tol5pct_def_density"]),
        "n_defined_6h_density_patients": int(z10["n_lm6m_tol5pct_def_density_pts"]),
        "rule": "gap=10s, <=5% unknown in 6h pre-onset",
    })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RES / "zenodo_vs_holter_cohort_comparison.csv", index=False)

    # Figure 3: 3-Panel Viability Overview
    fig = plt.figure(figsize=(12.2, 4.2))
    gs = GridSpec(1, 3, wspace=0.32, left=0.06, right=0.98, top=0.86, bottom=0.16)

    # Panel A: Valid coverage hours across 39 patients
    ax1 = fig.add_subplot(gs[0, 0])
    box_data = [
        pt_cov_10["nominal_hours"].values,
        pt_cov_10["gap30s_known_hours"].values,
        pt_cov_10["gap10s_known_hours"].values,
        pt_cov_10["gap5s_known_hours"].values,
    ]
    bp = ax1.boxplot(box_data, positions=[0, 1, 2, 3], widths=0.5, patch_artist=True, showfliers=True)
    for b_patch, col in zip(bp["boxes"], ["#7B818A", "#4393C3", "#2166AC", "#147D73"]):
        b_patch.set_facecolor(col); b_patch.set_alpha(0.75)
    for m in bp["medians"]:
        m.set_color("#111111"); m.set_linewidth(1.5)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels(["Nominal", "Known\n(<=30s)", "Known\n(<=10s)", "Known\n(<=5s)"], fontsize=7.6)
    ax1.set_ylabel("Duration per Subject (hours)")
    ax1.set_title("A. Multi-Day ECG Coverage (n=39)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Patient AF burden phenotypes & DENSITY-AF-LONG eligibility
    ax2 = fig.add_subplot(gs[0, 1])
    ph_counts = [
        int((pheno_10["phenotype"] == "No_AF").sum()),
        int((pheno_10["phenotype"] == "Intermittent_AF").sum()),
        int((pheno_10["phenotype"] == "Continuous_or_NearContinuous_AF").sum()),
    ]
    sap_80 = long_df[(long_df["gap_threshold_sec"] == 10) & (long_df["window_pair"] == "0_48h_to_48_96h_SAP_Primary") & (long_df["coverage_gate"] == 0.80)].iloc[0]
    cats = ["No AF\n(B=0)", "Intermittent\n(0<B<0.99)", "Continuous\n(B>=0.99)", "LONG Elig.\n(48h, >=80%)"]
    vals_b = ph_counts + [int(sap_80["n_eligible_defined_hist_density"])]
    cols_b = ["#7B818A", "#2166AC", "#C56C29", "#147D73"]
    ax2.bar(np.arange(4), vals_b, color=cols_b, width=0.58)
    for idx_b, vb in enumerate(vals_b):
        ax2.text(idx_b, vb + 0.6, str(vb), ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(cats, fontsize=6.9)
    ax2.set_ylim(0, max(vals_b) + 6)
    ax2.set_ylabel("Subject Count (out of 39)")
    ax2.set_title("B. Patient Phenotypes & LONG Eligibility", fontweight="bold")

    # Panel C: Landmark 6m Episodes & Defined-Density vs Existing Cohorts
    ax3 = fig.add_subplot(gs[0, 2])
    cohs_c = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO\n(0% unk)", "ZENODO\n(<=5% unk)"]
    x_c = np.arange(len(cohs_c))
    w_c = 0.36
    ax3.bar(x_c - w_c / 2, comp_df["n_landmark_6m_episodes"].values, width=w_c, color="#2166AC", label="6m Landmark Eps")
    ax3.bar(x_c + w_c / 2, comp_df["n_defined_6h_density_episodes"].values, width=w_c, color="#147D73", label="Defined 6h Density")
    for idx_c, r in comp_df.iterrows():
        ax3.text(idx_c - w_c / 2 - 0.03, r["n_landmark_6m_episodes"] + 5, f"{int(r['n_landmark_6m_episodes'])}\n({int(r['n_landmark_6m_patients'])}p)", ha="center", va="bottom", fontsize=6.5)
        ax3.text(idx_c + w_c / 2 + 0.04, r["n_defined_6h_density_episodes"] + 5, f"{int(r['n_defined_6h_density_episodes'])}", ha="center", va="bottom", fontsize=6.5)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(cohs_c, fontsize=7.4)
    ax3.set_ylim(0, max(comp_df["n_landmark_6m_episodes"].max(), 50) * 1.24)
    ax3.set_ylabel("Episode Count (Patients)")
    ax3.set_title("C. Termination Benchmark Cohort Yield", fontweight="bold")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.savefig(FIG / "Fig3_Zenodo_V6_Viability_Overview.png", dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(FIG / "Fig3_Zenodo_V6_Viability_Overview.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print("=== TERMINATION BENCHMARK VIABILITY (ZENODO V6) ===")
    print(term_df.to_string(index=False))
    print("\n=== ZENODO VS EXISTING HOLTER COHORTS ===")
    print(comp_df[["cohort", "n_patients", "total_monitoring_hours", "known_rhythm_hours", "n_harmonized_runs_g0", "n_landmark_6m_episodes", "n_landmark_6m_patients", "n_defined_6h_density_episodes", "n_defined_6h_density_patients"]].to_string(index=False))
    print("\n=== DENSITY-AF-LONG BLINDED ELIGIBILITY & POWER ===")
    print(long_df.to_string(index=False))


if __name__ == "__main__":
    main()
