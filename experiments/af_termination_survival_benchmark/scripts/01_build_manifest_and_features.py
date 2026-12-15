#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 1:
Canonical Episode Manifest, Cohort Reconciliation, Density Eligibility, and
Zero-Lookahead Historical Feature Registry (F0-F8).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
HRS_ML = ROOT / "experiments/density_af_hrs2027/ml_benchmark_dataset.parquet"
SHDB_META = Path(os.environ.get("SHDB_META_PATH", "/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv"))
OUT = ROOT / "experiments/af_termination_survival_benchmark/results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density


def compute_chronological_f4_f5(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal chronological patient-history features (F4 termination history
    & F5 running past-only density) sorted by (patient, onset_sec).
    An earlier episode's 60m outcome is ONLY available at current landmark t_L = onset_sec + 360
    if its resolution time <= t_L.
    """
    df = df.sort_values(["cohort", "patient", "record", "onset_sec"]).reset_index(drop=True)
    f4_f5_rows = []
    for _, g in df.groupby(["cohort", "patient"], sort=False):
        idxs = g.index.tolist()
        for pos, idx in enumerate(idxs):
            cur = g.loc[idx]
            cur_tL = float(cur["onset_sec"]) + 360.0
            cur_coh = cur["cohort"]
            cur_rec = cur["record"]
            prior = g.iloc[:pos]
            # Restrict to same cohort and recording to prevent record ID collisions across cohorts
            prior_same = prior[(prior["cohort"] == cur_coh) & (prior["record"] == cur_rec)]

            n_prior_lm = len(prior_same)
            n_term_60 = 0
            n_nonterm_60 = 0
            n_cens_60 = 0
            last_res_t = np.nan
            prior_dens = []

            for _, pr in prior_same.iterrows():
                p_tL = float(pr["onset_sec"]) + 360.0
                p_off = float(pr["offset_sec"])
                p_term = bool(pr["terminated"])
                p_ev60 = bool(pr["event_60m"])
                p_cens60 = bool(pr["censored_before_60m"])

                if p_ev60 and p_off <= cur_tL:
                    n_term_60 += 1
                    last_res_t = p_off
                elif (not p_ev60) and (not p_cens60) and (p_tL + 3600.0 <= cur_tL):
                    n_nonterm_60 += 1
                    last_res_t = p_tL + 3600.0
                else:
                    n_cens_60 += 1

                # Prior pre-onset density is always available by cur_tL since pr onset < cur onset
                if pd.notna(pr["w6h_density"]):
                    prior_dens.append(float(pr["w6h_density"]))

            cur_d = float(cur["w6h_density"]) if pd.notna(cur["w6h_density"]) else np.nan
            if len(prior_dens) > 0:
                last_d = prior_dens[-1]
                run_mean_d = float(np.mean(prior_dens))
                run_std_d = float(np.std(prior_dens, ddof=1)) if len(prior_dens) > 1 else 0.0
                delta_d = (cur_d - run_mean_d) if np.isfinite(cur_d) else np.nan
                weights = np.array([0.5 ** (len(prior_dens) - 1 - k) for k in range(len(prior_dens))])
                ewa_d = float(np.average(prior_dens, weights=weights))
            else:
                last_d = np.nan
                run_mean_d = np.nan
                run_std_d = np.nan
                delta_d = np.nan
                ewa_d = np.nan

            f4_f5_rows.append({
                "_idx": idx,
                "f4_n_prior_landmark_eps": int(n_prior_lm),
                "f4_n_prior_term_60m": int(n_term_60),
                "f4_n_prior_nonterm_60m": int(n_nonterm_60),
                "f4_n_prior_unresolved_60m": int(n_cens_60),
                "f4_n_prior_resolved_60m": int(n_term_60 + n_nonterm_60),
                "f4_raw_prior_term_rate_60m": float(n_term_60 / (n_term_60 + n_nonterm_60)) if (n_term_60 + n_nonterm_60) > 0 else np.nan,
                "f4_time_since_last_resolved_sec": float(cur_tL - last_res_t) if np.isfinite(last_res_t) else np.nan,
                "f5_last_w6h_density": last_d,
                "f5_running_mean_w6h_density": run_mean_d,
                "f5_delta_w6h_density_vs_running": delta_d,
                "f5_n_prior_def_density": int(len(prior_dens)),
                "f5_running_std_w6h_density": run_std_d,
                "f5_ewa_w6h_density": ewa_d,
            })

    f_df = pd.DataFrame(f4_f5_rows).set_index("_idx")
    return pd.concat([df, f_df], axis=1)


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    bs = pd.read_parquet(FROZEN / "stage1/beat_summary.parquet")
    runs = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    df = pd.read_parquet(HRS_ML).copy()

    # 1. Cohort inventory
    inv_rows = []
    for coh in sorted(bs["cohort"].unique()):
        bc = bs[bs["cohort"] == coh]
        rc = ri[ri["cohort"] == coh]
        ruc = runs[runs["cohort"] == coh]
        dc = df[df["cohort"] == coh]
        dd = dc[dc["w6h_density"].notna()]
        inv_rows.append({
            "cohort": coh,
            "n_recordings": int(bc["record"].nunique()),
            "n_patients": int(bc["patient"].nunique()),
            "total_monitoring_hours": float(rc["dur_sec"].sum() / 3600.0),
            "known_rhythm_hours": float(rc.loc[rc["rhythm"] != "unknown", "dur_sec"].sum() / 3600.0),
            "n_raw_af_intervals": int((rc["rhythm"] == "AF").sum()),
            "n_harmonized_runs_g0": int(len(ruc)),
            "n_landmark_6m_episodes": int(len(dc)),
            "n_landmark_6m_patients": int(dc["patient"].nunique()),
            "n_defined_6h_density_episodes": int(len(dd)),
            "n_defined_6h_density_patients": int(dd["patient"].nunique()),
        })
    tot = {
        "cohort": "TOTAL",
        "n_recordings": sum(r["n_recordings"] for r in inv_rows),
        "n_patients": sum(r["n_patients"] for r in inv_rows),
        "total_monitoring_hours": sum(r["total_monitoring_hours"] for r in inv_rows),
        "known_rhythm_hours": sum(r["known_rhythm_hours"] for r in inv_rows),
        "n_raw_af_intervals": sum(r["n_raw_af_intervals"] for r in inv_rows),
        "n_harmonized_runs_g0": sum(r["n_harmonized_runs_g0"] for r in inv_rows),
        "n_landmark_6m_episodes": sum(r["n_landmark_6m_episodes"] for r in inv_rows),
        "n_landmark_6m_patients": sum(r["n_landmark_6m_patients"] for r in inv_rows),
        "n_defined_6h_density_episodes": sum(r["n_defined_6h_density_episodes"] for r in inv_rows),
        "n_defined_6h_density_patients": sum(r["n_defined_6h_density_patients"] for r in inv_rows),
    }
    inv_df = pd.DataFrame(inv_rows + [tot])
    inv_df.to_csv(OUT / "cohort_inventory.csv", index=False)

    # 2. Episode inclusion flow
    flow = [
        {"stage": "1_Raw_AF_Intervals", "n_episodes": int((ri["rhythm"] == "AF").sum()), "n_patients": int(ri.loc[ri["rhythm"] == "AF", "patient"].nunique()), "note": "Raw annotated AF segments"},
        {"stage": "2_Harmonized_Runs_g0", "n_episodes": int(len(runs)), "n_patients": int(runs["patient"].nunique()), "note": "Zero-gap merged canonical AF runs"},
        {"stage": "3_KnownOnset_Survive_6m_Landmark", "n_episodes": int(len(df)), "n_patients": int(df["patient"].nunique()), "note": "Known onset + complete 6h pre-onset + dur > 360s"},
        {"stage": "4_Defined_6h_Density", "n_episodes": int(df["w6h_density"].notna().sum()), "n_patients": int(df.loc[df["w6h_density"].notna(), "patient"].nunique()), "note": "Strict 0 < w6h_burden < 1"},
    ]
    pd.DataFrame(flow).to_csv(OUT / "episode_inclusion_flow.csv", index=False)

    # 3. Density eligibility breakdown
    elig_cat = np.where(
        ~df["full_6h_preonset"].astype(bool), "Insufficient_or_Unknown_History",
        np.where(df["w6h_burden"] <= 1e-12, "No_Historical_AF",
                 np.where(df["w6h_burden"] >= 1.0 - 1e-12, "Continuous_Historical_AF",
                          np.where(df["w6h_runs"] == 1, "Defined_Density_SingleRun", "Defined_Density_MultiRun")))
    )
    df["density_eligibility_category"] = elig_cat
    elig_df = df.groupby("density_eligibility_category").agg(
        n_episodes=("run_id", "count"),
        n_patients=("patient", "nunique"),
        mean_w6h_burden=("w6h_burden", "mean"),
        mean_w6h_density=("w6h_density", "mean"),
    ).reset_index()
    elig_df.to_csv(OUT / "density_eligibility.csv", index=False)

    # 4. Chronological F4/F5 features & SHDB clinical metadata (F8)
    df = compute_chronological_f4_f5(df)
    df["ep_id"] = df["cohort"] + ":" + df["record"] + ":" + df["run_id"]
    df["landmark_sec"] = df["onset_sec"] + 360.0
    df["censoring_reason"] = np.where(
        df["terminated"].astype(bool), "observed_termination",
        np.where(df["boundary_censored_end"].astype(bool), "recording_end_or_unknown", "other_censored")
    )
    df["f0_elapsed_sec"] = 360.0
    df["f0_avail_hist_sec"] = np.minimum(df["onset_sec"], 21600.0)
    df["f0_hist_coverage"] = np.where(df["full_6h_preonset"], 1.0, 0.0)

    if SHDB_META.exists():
        sh = pd.read_csv(SHDB_META)
        sh["record"] = sh["Data_ID"].astype(int).astype(str).str.zfill(3)
        sh_cols = ["record", "Age_at_Holter", "Sex", "Echo_LAD", "Echo_LVEF"]
        sh_sub = sh[[c for c in sh_cols if c in sh.columns]].drop_duplicates("record")
        sh_sub = sh_sub.rename(columns={"Age_at_Holter": "f8_age", "Sex": "f8_sex", "Echo_LAD": "f8_lad_mm", "Echo_LVEF": "f8_lvef_pct"})
        sh_sub["cohort"] = "SHDB"
        df = df.merge(sh_sub, on=["cohort", "record"], how="left")

    # Assert global patient uniqueness across cohorts
    assert df.groupby("patient")["cohort"].nunique().max() == 1
    assert ri.groupby("patient")["cohort"].nunique().max() == 1

    # Verify Charitos density parity check on a sample
    assert np.isclose(exact_density([(0.0, 3600.0)], 21600.0), 1.0, atol=1e-8)

    df.to_parquet(OUT / "canonical_episode_manifest.parquet", index=False)

    # 5. Feature dictionary & availability
    feat_defs = [
        ("F0", "f0_elapsed_sec", "Elapsed AF duration at landmark (constant 360s at 6m landmark)"),
        ("F0", "f0_avail_hist_sec", "Available historical observation before onset (up to 21,600s)"),
        ("F0", "f0_hist_coverage", "Complete 6h pre-onset rhythm coverage indicator"),
        ("F1", "w6h_burden", "Six-hour pre-onset AF burden fraction [0, 1]"),
        ("F2", "w6h_density", "Six-hour pre-onset Charitos AF density [0, 1], NaN if B=0 or B=1"),
        ("F2", "w6h_density_fill", "Six-hour Charitos AF density with state indicators for all-episode sensitivity"),
        ("F3", "w6h_log_runs", "log1p(number of historical 6h AF runs)"),
        ("F3", "w6h_log_recency", "log1p(time since prior AF termination in seconds)"),
        ("F3", "w6h_longest_share_fill", "Longest historical AF run fraction of 6h AF exposure"),
        ("F3", "log_exact_last_dur", "log1p(duration of immediately preceding completed AF episode)"),
        ("F3", "has_prior_af", "Indicator for >=1 prior AF run in 6h window"),
        ("F4", "f4_n_prior_resolved_60m", "Chronological count of prior 6m-landmark episodes with resolved 60m outcome before cur_tL"),
        ("F4", "f4_n_prior_term_60m", "Chronological count of prior episodes terminating within 60m"),
        ("F4", "f4_raw_prior_term_rate_60m", "Empirical prior 60m termination proportion (unsmoothed)"),
        ("F5", "f5_running_mean_w6h_density", "Strictly past-only running mean of patient w6h_density"),
        ("F5", "f5_delta_w6h_density_vs_running", "Current w6h_density minus running past-only patient mean"),
        ("F6", "vent_rate_bpm", "First-6m ventricular rate (bpm)"),
        ("F6", "rr_rmssd_ms", "First-6m ventricular RR RMSSD (ms)"),
        ("F6", "rr_sampen", "First-6m ventricular RR sample entropy"),
        ("F6", "sqi_pass_f", "First-6m ECG signal quality pass flag"),
        ("F7", "afr_hz", "Exploratory atrial fibrillatory rate (Hz)"),
        ("F7", "org_index", "Exploratory atrial spectral organization index"),
        ("F8", "f8_lad_mm", "SHDB-only left atrial diameter (mm)"),
    ]
    pd.DataFrame(feat_defs, columns=["block", "feature", "description"]).to_csv(OUT / "feature_dictionary.csv", index=False)

    avail = []
    for blk, feat, _ in feat_defs:
        n_ok = int(df[feat].notna().sum()) if feat in df.columns else 0
        avail.append({"block": blk, "feature": feat, "n_available": n_ok, "n_total": len(df), "pct_available": 100.0 * n_ok / len(df)})
    pd.DataFrame(avail).to_csv(OUT / "feature_availability.csv", index=False)

    print("=== COHORT INVENTORY ===")
    print(inv_df.to_string(index=False))
    print("\n=== DENSITY ELIGIBILITY ===")
    print(elig_df.to_string(index=False))


if __name__ == "__main__":
    main()
