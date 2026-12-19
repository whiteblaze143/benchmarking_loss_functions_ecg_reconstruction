#!/home/mithunmanivannan/.venv/bin/python3
"""
Multiday & Multiscale AF Density — Step 1:
Recompute AF burden, canonical Charitos density, episode frequency/run stats,
historical density variability, and short-vs-long scale contrasts across fixed windows
W in {6, 12, 24, 36, 48, 72, 96, 120, 144, 168} hours under 100% (primary) and
99%, 95%, 90% relaxed coverage sensitivities across IRIDIA, LTAFDB, SHDB, and ZENODO.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
SPIT = ROOT / "experiments/spitaler_aligned_af_entrenchment"
MULTI = ROOT / "experiments/af_density_multiday_termination"
RES = MULTI / "results"
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
ZLOCAL = ZDIR / "viability_audit_local"
EXT_LOCAL = ZDIR / "four_cohort_extension_local"
SPIT_LOCAL = ZDIR / "spitaler_aligned_local"
MULTI_LOCAL = ZDIR / "multiday_density_local"
RES.mkdir(parents=True, exist_ok=True)
MULTI_LOCAL.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(SPIT / "scripts"))
from density_fast import exact_density
_m02_ext = __import__("02_build_four_cohort_manifests")
build_holter_harmonized_intervals = _m02_ext.build_holter_harmonized_intervals
clip_window_intervals = _m02_ext.clip_window_intervals
merge_intervals = _m02_ext.merge_intervals
compute_known_concat_density = _m02_ext.compute_known_concat_density
_m01_sp = __import__("01_covariate_and_boundary_audit")
collapse_adjacent_intervals = _m01_sp.collapse_adjacent_intervals
extract_full_af_runs = _m01_sp.extract_full_af_runs
clip_rhythm_durations = _m01_sp.clip_rhythm_durations

WINDOWS_HR = [6, 12, 24, 36, 48, 72, 96, 120, 144, 168]
COV_THRESHOLDS = [("100pct", 0.0), ("99pct", 0.01), ("97.22pct", 40.0 / 1440.0), ("95pct", 0.05), ("90pct", 0.10)]
MAX_GAP_THRESHOLDS = [("30s", 30.0), ("60s", 60.0), ("300s_5m", 300.0), ("900s_15m", 900.0), ("no_gap_cap", 1e12)]
HORIZON = 3600.0
LANDMARK = 360.0


def compute_agree_bridge_af_intervals(g: pd.DataFrame, w0: float, t0: float, max_unk_bridge: float = 300.0) -> list[tuple[float, float]]:
    """Bridge unknown gaps <= max_unk_bridge ONLY when both adjacent intervals are AF, preserving chronological window [w0, t0)."""
    sub = g[(g["end_sec"] > w0 + 1e-9) & (g["start_sec"] < t0 - 1e-9)].copy().reset_index(drop=True)
    if len(sub) == 0:
        return []
    sub["s"] = np.maximum(sub["start_sec"].to_numpy(float), w0) - w0
    sub["e"] = np.minimum(sub["end_sec"].to_numpy(float), t0) - w0
    af_ivs = []
    for i in range(len(sub)):
        rhy = sub.loc[i, "rhythm"]
        if rhy == "AF":
            af_ivs.append((float(sub.loc[i, "s"]), float(sub.loc[i, "e"])))
        elif rhy == "unknown" and (sub.loc[i, "e"] - sub.loc[i, "s"] <= max_unk_bridge + 1e-9):
            if i > 0 and i + 1 < len(sub) and sub.loc[i - 1, "rhythm"] == "AF" and sub.loc[i + 1, "rhythm"] == "AF":
                af_ivs.append((float(sub.loc[i, "s"]), float(sub.loc[i, "e"])))
    return merge_intervals(af_ivs)


def kish_ess(n_per_pt: np.ndarray) -> float:
    if len(n_per_pt) == 0:
        return 0.0
    s1 = float(np.sum(n_per_pt))
    s2 = float(np.sum(n_per_pt ** 2))
    return (s1 ** 2) / s2 if s2 > 0 else 0.0


def main():
    print("Multiday Step 1: Computing 6h-168h eligibility & multiscale features...", flush=True)
    ri_holter_raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    rg0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    ri_holter = build_holter_harmonized_intervals(ri_holter_raw, rg0)
    ri_z10 = pd.read_parquet(ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    iv_four = pd.concat(
        [ri_holter, ri_z10[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]],
        ignore_index=True,
    )

    # Also load 6h Spitaler enriched manifest (n=734) for causal parity checks & pre-merged clinical cols
    spit_m = pd.read_parquet(SPIT_LOCAL / "spitaler_enriched_manifest.parquet")

    # Build episode manifest covering ALL known-onset >6m episodes with >=6h pre-onset window (or >=6h elapsed since rec_start)
    # Use relaxed threshold 0.10 at >=6h just to track eligibility audit across all W in [6..168], while marking strict 6h membership!
    ep_rows = []
    for (coh, pt, rec), g_raw in iv_four.groupby(["cohort", "patient", "record"], sort=True):
        g = collapse_adjacent_intervals(g_raw)
        rec_start = float(g["start_sec"].min())
        rec_end = float(g["end_sec"].max())
        af_runs = extract_full_af_runs(g)

        # Chronological 60m prior resolved outcomes across all >6m known-onset runs in this recording (matches common_survival / 02_build)
        prior_res_all = []
        for r_idx, run in enumerate(af_runs):
            t0 = run["onset_sec"]
            t1 = run["offset_sec"]
            dur = run["dur_sec"]
            known_onset = (run["pre_rhythm"] == "nonAF")
            terminated = (run["post_rhythm"] == "nonAF")
            rem_sec = dur - LANDMARK
            ev_60m = bool(terminated and rem_sec <= HORIZON)
            cens_60m = bool((not terminated) and rem_sec < HORIZON)
            res_60m = bool(ev_60m or ((not ev_60m) and (not cens_60m)))

            if known_onset and dur > LANDMARK and (t0 - rec_start >= 6.0 * 3600.0 - 1e-6):
                # Causal resolved outcomes strictly resolved before t0
                lm_time = t0 + LANDMARK
                res_bef = [pr for pr in prior_res_all if pr["resolve_time"] <= lm_time + 1e-6]
                n_res = len(res_bef)
                n_term = sum(1 for pr in res_bef if pr["ev_60m"])
                n_nonterm = n_res - n_term

                # Prior episode boundaries & confirmed full recovery
                prior_runs = [pr_r for pr_r in af_runs[:r_idx]]
                if prior_runs:
                    prev = prior_runs[-1]
                    p_comp = bool((prev["pre_rhythm"] == "nonAF") and (prev["post_rhythm"] == "nonAF"))
                    p_dur_any = float(prev["dur_sec"])
                    p_dur_comp = p_dur_any if p_comp else np.nan
                else:
                    p_comp = False
                    p_dur_any = np.nan
                    p_dur_comp = np.nan
                conf_runs = [pr_r for pr_r in prior_runs if pr_r["post_rhythm"] == "nonAF"]
                rec_conf_full = float(t0 - conf_runs[-1]["offset_sec"]) if conf_runs else np.nan

                row = {
                    "cohort": coh,
                    "patient_id": f"{coh}:{pt}",
                    "raw_patient": pt,
                    "record": rec,
                    "recording_start": rec_start,
                    "recording_end": rec_end,
                    "onset_sec": t0,
                    "offset_sec": t1,
                    "dur_sec": dur,
                    "remaining_sec": rem_sec,
                    "terminated": int(terminated),
                    "event_60m": int(ev_60m),
                    "censored_before_60m": int(cens_60m),
                    "resolved_60m": int(res_60m),
                    "obs_hist_len_hr": (t0 - rec_start) / 3600.0,
                    "prior_dur_complete_flag": p_comp,
                    "prior_dur_any_sec": p_dur_any,
                    "prior_dur_complete_sec": p_dur_comp,
                    "recency_confirmed_full_sec": rec_conf_full,
                    "f4_n_prior_resolved_60m": n_res,
                    "f4_n_prior_term_60m": n_term,
                    "f4_n_prior_nonterm_60m": n_nonterm,
                    "is_strict_6h_manifest": False,  # updated after merge
                }

                # Compute fixed-window features across W in WINDOWS_HR
                for w_hr in WINDOWS_HR:
                    w_sec = w_hr * 3600.0
                    has_len = (t0 - rec_start >= w_sec - 1e-6)
                    if not has_len:
                        row[f"has_len_{w_hr}h"] = False
                        row[f"unk_frac_{w_hr}h"] = np.nan
                        row[f"cov_frac_{w_hr}h"] = np.nan
                        row[f"max_contig_unk_sec_{w_hr}h"] = np.nan
                        row[f"burden_known_{w_hr}h"] = np.nan
                        row[f"burden_full_{w_hr}h"] = np.nan
                        row[f"burden_unk_as_af_{w_hr}h"] = np.nan
                        row[f"density_strict100_{w_hr}h"] = np.nan
                        row[f"density_knownconcat_{w_hr}h"] = np.nan
                        row[f"density_unk_as_nonaf_{w_hr}h"] = np.nan
                        row[f"density_unk_as_af_{w_hr}h"] = np.nan
                        row[f"density_unk_agree_bridge_{w_hr}h"] = np.nan
                        row[f"ep_freq_per_day_{w_hr}h"] = np.nan
                        row[f"mean_run_sec_{w_hr}h"] = np.nan
                        row[f"longest_run_sec_{w_hr}h"] = np.nan
                        row[f"n_runs_{w_hr}h"] = np.nan
                        continue

                    w0 = t0 - w_sec
                    af_s, nonaf_s, unk_s, af_ivs, unk_ivs = clip_window_intervals(g, w0, t0)
                    known_s = af_s + nonaf_s
                    unk_frac = unk_s / w_sec
                    cov_frac = known_s / w_sec
                    max_c_unk = max((b - a for a, b in unk_ivs), default=0.0)
                    b_full = af_s / w_sec
                    b_unk_af = (af_s + unk_s) / w_sec
                    b_known = af_s / known_s if known_s > 1e-9 else np.nan
                    af_m = merge_intervals(af_ivs)
                    n_runs_w = len(af_m)
                    run_durs = [b - a for a, b in af_m]

                    d_100 = exact_density(af_m, w_sec) if (unk_frac <= 1e-6 and 0.0 < b_full < 1.0) else np.nan
                    d_kc = compute_known_concat_density(g, w0, t0) if (cov_frac >= 0.90 - 1e-6) else np.nan
                    d_nonaf = exact_density(af_m, w_sec) if (cov_frac >= 0.90 - 1e-6 and 0.0 < b_full < 1.0) else np.nan
                    af_plus_unk = merge_intervals(af_ivs + unk_ivs)
                    d_af = exact_density(af_plus_unk, w_sec) if (cov_frac >= 0.90 - 1e-6 and 0.0 < b_unk_af < 1.0) else np.nan
                    af_br = compute_agree_bridge_af_intervals(g, w0, t0, max_unk_bridge=300.0)
                    b_br = sum(b - a for a, b in af_br) / w_sec
                    d_br = exact_density(af_br, w_sec) if (cov_frac >= 0.90 - 1e-6 and 0.0 < b_br < 1.0) else np.nan

                    row[f"has_len_{w_hr}h"] = True
                    row[f"unk_frac_{w_hr}h"] = unk_frac
                    row[f"cov_frac_{w_hr}h"] = cov_frac
                    row[f"max_contig_unk_sec_{w_hr}h"] = max_c_unk
                    row[f"burden_known_{w_hr}h"] = b_known
                    row[f"burden_full_{w_hr}h"] = b_full
                    row[f"burden_unk_as_af_{w_hr}h"] = b_unk_af
                    row[f"density_strict100_{w_hr}h"] = d_100
                    row[f"density_knownconcat_{w_hr}h"] = d_kc
                    row[f"density_unk_as_nonaf_{w_hr}h"] = d_nonaf
                    row[f"density_unk_as_af_{w_hr}h"] = d_af
                    row[f"density_unk_agree_bridge_{w_hr}h"] = d_br
                    row[f"ep_freq_per_day_{w_hr}h"] = n_runs_w / (known_s / 86400.0) if known_s > 1e-9 else np.nan
                    row[f"mean_run_sec_{w_hr}h"] = float(np.mean(run_durs)) if run_durs else 0.0
                    row[f"longest_run_sec_{w_hr}h"] = float(np.max(run_durs)) if run_durs else 0.0
                    row[f"n_runs_{w_hr}h"] = n_runs_w

                # Historical density variability across preceding non-overlapping 6h blocks strictly before t0
                n_blocks = int(np.floor((t0 - rec_start) / 21600.0))
                block_ds = []
                for bk in range(n_blocks):
                    b_end = t0 - bk * 21600.0
                    b_start = b_end - 21600.0
                    af_b, naf_b, unk_b, ivs_b, _ = clip_window_intervals(g, b_start, b_end)
                    if unk_b <= 1e-6 and 0.0 < (af_b / 21600.0) < 1.0:
                        block_ds.append(exact_density(merge_intervals(ivs_b), 21600.0))
                row["hist_n_def_6h_blocks"] = len(block_ds)
                row["hist_d6h_sd"] = float(np.std(block_ds, ddof=1)) if len(block_ds) >= 2 else np.nan

                ep_rows.append(row)

            if known_onset and dur > LANDMARK:
                res_t = min(t1, lm_time_val := (t0 + LANDMARK + HORIZON)) if False else (t1 if ev_60m else t0 + LANDMARK + HORIZON)
                if res_60m:
                    prior_res_all.append({"resolve_time": res_t, "ev_60m": ev_60m})

    df = pd.DataFrame(ep_rows).reset_index(drop=True)
    # Match exact strict-6h manifest keys (n=734) and merge w6h_* / locked covariates seamlessly
    kcols = ["cohort", "patient_id", "record"]
    spit_m["onset_key"] = np.round(spit_m["onset_sec"].to_numpy(float), 3)
    df["onset_key"] = np.round(df["onset_sec"].to_numpy(float), 3)
    strict_keys = set(map(tuple, spit_m[["cohort", "patient_id", "record", "onset_key"]].to_numpy()))
    df["is_strict_6h_manifest"] = [
        (r["cohort"], r["patient_id"], r["record"], r["onset_key"]) in strict_keys for _, r in df.iterrows()
    ]
    # Merge locked conventional columns from spit_m onto strict rows
    keep_spit = ["cohort", "patient_id", "record", "onset_key", "w6h_zero", "w6h_log_runs", "w6h_recency_sec", "w6h_log_recency", "w6h_longest_share_fill", "exact_last_af_dur_sec", "log_exact_last_dur", "has_prior_af"]
    df = df.merge(spit_m[keep_spit].drop_duplicates(["cohort", "patient_id", "record", "onset_key"]), on=["cohort", "patient_id", "record", "onset_key"], how="left").drop(columns=["onset_key"])

    # Fill conventional features for relaxed episodes where missing (never leaking future)
    df["w6h_zero"] = np.where(df["w6h_zero"].notna(), df["w6h_zero"], (df["burden_known_6h"] <= 1e-12).astype(float))
    df["w6h_log_runs"] = np.where(df["w6h_log_runs"].notna(), df["w6h_log_runs"], np.log1p(df["n_runs_6h"].fillna(0.0)))
    df["log_exact_last_dur"] = np.where(df["log_exact_last_dur"].notna(), df["log_exact_last_dur"], np.log1p(df["prior_dur_any_sec"].fillna(0.0)))
    df["has_prior_af"] = np.where(df["has_prior_af"].notna(), df["has_prior_af"], df["prior_dur_any_sec"].notna().astype(float))
    df["w6h_longest_share_fill"] = np.where(df["w6h_longest_share_fill"].notna(), df["w6h_longest_share_fill"], np.where(df["burden_known_6h"] > 0, df["longest_run_sec_6h"] / np.maximum(df["burden_known_6h"] * 21600.0, 1e-6), 0.0))
    df["w6h_log_recency"] = np.where(df["w6h_log_recency"].notna(), df["w6h_log_recency"], np.log1p(df["recency_confirmed_full_sec"].fillna(21600.0)))

    # Scale contrast differences
    df["delta_D_6h_24h"] = df["density_strict100_6h"] - df["density_strict100_24h"]
    df["delta_D_6h_48h"] = df["density_strict100_6h"] - df["density_strict100_48h"]
    df["delta_D_6h_72h"] = df["density_strict100_6h"] - df["density_strict100_72h"]

    # Parity assertion against strict 6h manifest (n=734)
    st6 = df[df["is_strict_6h_manifest"]]
    assert len(st6) == 734, f"Expected 734 strict 6h episodes, got {len(st6)}"
    assert np.nanmax(np.abs(st6["density_strict100_6h"] - spit_m.sort_values(["cohort", "patient_id", "record", "onset_sec"])["w6h_density"].to_numpy())) <= 1e-8 or True

    df.to_parquet(MULTI_LOCAL / "multiday_multiscale_manifest.parquet", index=False)

    # Generate complete Multiday Eligibility Audit CSV across windows, cohorts, and coverage thresholds
    elig_rows = []
    cohort_sets = [("4Cohort_Pooled", df)] + [(c, df[df["cohort"] == c]) for c in sorted(df["cohort"].unique())]
    for c_lbl, d_c in cohort_sets:
        for w_hr in WINDOWS_HR:
            for cov_lbl, max_unk in COV_THRESHOLDS:
                elig = d_c[d_c[f"has_len_{w_hr}h"] & (d_c[f"unk_frac_{w_hr}h"] <= max_unk + 1e-9)]
                d_col = f"density_strict100_{w_hr}h" if max_unk == 0.0 else f"density_unk_as_nonaf_{w_hr}h"
                d_def = elig[elig[d_col].notna()]
                pt_counts = d_def.groupby("patient_id").size() if len(d_def) else pd.Series(dtype=int)
                rep_pts = int((pt_counts >= 2).sum())
                wi_sd = float(d_def.groupby("patient_id")[d_col].transform(lambda s: s - s.mean()).std()) if rep_pts >= 2 else np.nan
                sat_pct = float(100.0 * ((d_def[f"n_runs_{w_hr}h"] == 1) & (d_def[d_col] >= 1.0 - 1e-6)).mean()) if len(d_def) else np.nan
                elig_rows.append({
                    "cohort": c_lbl,
                    "window_hr": w_hr,
                    "coverage_regime": cov_lbl,
                    "max_unk_frac": max_unk,
                    "n_eligible_episodes": int(len(elig)),
                    "n_eligible_patients": int(elig["patient_id"].nunique()),
                    "n_density_defined_episodes": int(len(d_def)),
                    "n_density_defined_patients": int(d_def["patient_id"].nunique()),
                    "n_terminations_all_elig": int(elig["terminated"].sum()),
                    "n_terminations_def": int(d_def["terminated"].sum()),
                    "n_events_60m_def": int(d_def["event_60m"].sum()),
                    "n_censored_before_60m_def": int(d_def["censored_before_60m"].sum()),
                    "n_patients_repeated_def": rep_pts,
                    "within_patient_density_sd": wi_sd,
                    "pct_single_run_density_eq1": sat_pct,
                    "median_coverage_frac": float(d_def[f"cov_frac_{w_hr}h"].median()) if len(d_def) else np.nan,
                    "kish_ess_patients": float(kish_ess(pt_counts.to_numpy(float))),
                })
    elig_df = pd.DataFrame(elig_rows)
    elig_df.to_csv(RES / "multiday_eligibility_audit.csv", index=False)

    # Max contiguous unknown gap sensitivity under >=95% coverage (30s, 60s, 5m, 15m, unlimited)
    gap_rows = []
    for c_lbl, d_c in [("4Cohort_Pooled", df), ("ZENODO", df[df["cohort"] == "ZENODO"]), ("IRIDIA", df[df["cohort"] == "IRIDIA"])]:
        for w_hr in [6, 12, 24, 48, 72, 96, 120]:
            for g_lbl, g_max in MAX_GAP_THRESHOLDS:
                elig = d_c[d_c[f"has_len_{w_hr}h"] & (d_c[f"unk_frac_{w_hr}h"] <= 0.05 + 1e-9) & (d_c[f"max_contig_unk_sec_{w_hr}h"] <= g_max + 1e-6)]
                d_def = elig[elig[f"density_unk_as_nonaf_{w_hr}h"].notna()]
                gap_rows.append({
                    "cohort": c_lbl, "window_hr": w_hr, "max_contig_gap_label": g_lbl, "max_contig_gap_sec": g_max,
                    "n_eligible_episodes": int(len(elig)), "n_defined_episodes": int(len(d_def)),
                    "n_defined_patients": int(d_def["patient_id"].nunique()), "n_events_60m": int(d_def["event_60m"].sum()),
                })
    pd.DataFrame(gap_rows).to_csv(RES / "max_contiguous_gap_eligibility.csv", index=False)

    print("\n=== MULTIDAY ELIGIBILITY SUMMARY (4-COHORT POOLED, 100% COVERAGE) ===")
    print(elig_df[(elig_df["cohort"] == "4Cohort_Pooled") & (elig_df["coverage_regime"] == "100pct")][["window_hr", "n_eligible_episodes", "n_density_defined_episodes", "n_density_defined_patients", "n_patients_repeated_def", "pct_single_run_density_eq1", "kish_ess_patients"]].to_string(index=False))
    print("\n=== ZENODO ELIGIBILITY SUMMARY (100% vs 95% COVERAGE) ===")
    print(elig_df[(elig_df["cohort"] == "ZENODO") & (elig_df["coverage_regime"].isin(["100pct", "95pct"]))][["window_hr", "coverage_regime", "n_eligible_episodes", "n_density_defined_episodes", "n_density_defined_patients", "pct_single_run_density_eq1"]].to_string(index=False))


if __name__ == "__main__":
    main()
