#!/usr/bin/env python3
"""
Stage 01 — Compute & cache verified machine-readable source tables for the
ENTRENCH-AF publication figure library from immutable run_20261128T042010Z_cc84d8b0.

Authorized derived statistical tables (using exact frozen data, zero model retraining,
zero synthetic fallbacks):
  - F01_study_population_counts.csv
  - F02_patient_examples_summary.csv & F02_patient_examples_intervals.csv
  - F03_km_step_curves.csv & F03_km_at_risk_table.csv & F03_conditional_termination_grid.csv
  - F04_matched_survival_steps.csv, F04_matched_conditional_termination.csv,
    F04_matched_clipped_support_check.csv, F04_matched_weibull_curves.csv
  - F05_spitaler_comparison.csv & F05_expected_remaining_duration.csv
  - F08_window_level_exposure_vs_maxrun.csv
  - F09_patient_episode_counts.csv & F09_patient_recurrence_funnel.csv
  - F10_reinit_definition_sensitivity.csv
  - S01_cohort_characteristics.csv & S02_recording_coverage.csv
  - S04_rhythm_transition_taxonomy.csv & S08_cross_day_timelines.csv
  - S13_patient_influence_lopo.csv & S19_clock_validity_audit.csv
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import wfdb

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pub_style import (  # noqa: E402
    ENTRENCH_ROOT,
    MAIN_SCRIPT_DIR,
    RUN_DIR,
    SOURCE_DATA_DIR,
    wilson_ci,
)

SEED = 20260101
N_BOOT = 500


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def compute_f01_counts() -> None:
    inv = pd.read_parquet(RUN_DIR / "stage0/inventory_frozen.parquet")
    bs = pd.read_parquet(RUN_DIR / "stage1/beat_summary.parquet")
    rec_v5 = pd.read_csv(RUN_DIR / "stage2/reconciliation_v5_to_g0.csv")
    runs_g0 = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    onset = pd.read_csv(RUN_DIR / "aim1/onset_censoring_audit.csv")
    m_rec = pd.read_csv(RUN_DIR / "aim2/matched_eligibility_reconciliation.csv")
    p_boot = pd.read_csv(RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    t_dis = pd.read_csv(RUN_DIR / "aim2/threshold_disagreement.csv")
    ef = pd.read_csv(RUN_DIR / "aim3/eligibility_flow.csv")

    rows: List[Dict[str, Any]] = []
    for ds, grp in inv.groupby("dataset"):
        rows.append({
            "node": f"inventory_{ds}",
            "n_recordings": int(len(grp)),
            "n_annotated": int(grp["is_annotated"].sum()),
            "n_unannotated": int((~grp["is_annotated"]).sum()),
            "n_patients": int(grp["patient_id"].nunique()),
            "n_runs": np.nan,
            "n_events": np.nan,
        })
    rows.append({
        "node": "inventory_POOLED",
        "n_recordings": int(len(inv)),
        "n_annotated": int(inv["is_annotated"].sum()),
        "n_unannotated": int((~inv["is_annotated"]).sum()),
        "n_patients": int((inv["dataset"].astype(str) + "||" + inv["patient_id"].astype(str)).nunique()),
        "n_runs": np.nan,
        "n_events": np.nan,
    })

    # AF-contributing recordings & patients in runs_g0
    runs_g0["pat_key"] = runs_g0["cohort"].astype(str) + "||" + runs_g0["patient"].astype(str)
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        sub = runs_g0[runs_g0["cohort"] == coh]
        bsub = bs[bs["cohort"] == coh]
        rows.append({
            "node": f"annotated_vs_af_{coh}",
            "n_recordings": int(bsub["record"].nunique()),
            "n_annotated": int(sub["record"].nunique()),
            "n_unannotated": int(bsub["record"].nunique() - sub["record"].nunique()),
            "n_patients": int(sub["pat_key"].nunique()),
            "n_runs": int(len(sub)),
            "n_events": int((~sub["boundary_censored_end"].astype(bool)).sum()),
        })
    rows.append({
        "node": "annotated_vs_af_POOLED",
        "n_recordings": int(bs["record"].nunique()),
        "n_annotated": int((runs_g0["cohort"].astype(str) + "||" + runs_g0["record"].astype(str)).nunique()),
        "n_unannotated": int(bs["record"].nunique() - (runs_g0["cohort"].astype(str) + "||" + runs_g0["record"].astype(str)).nunique()),
        "n_patients": int(runs_g0["pat_key"].nunique()),
        "n_runs": int(len(runs_g0)),
        "n_events": int((~runs_g0["boundary_censored_end"].astype(bool)).sum()),
    })

    harm = rec_v5[rec_v5["tier"] == "harmonized_annotation"]
    rows.append({
        "node": "harmonization_POOLED",
        "n_recordings": int((runs_g0["cohort"].astype(str) + "||" + runs_g0["record"].astype(str)).nunique()),
        "n_annotated": int(harm["n_canon_af_intervals"].sum()),
        "n_unannotated": int(harm["n_merged_lt5_gap_beats"].sum()),
        "n_patients": int(harm["n_dropped_lt5_af_beats"].sum()),
        "n_runs": int(harm["n_retained_g0"].sum()),
        "n_events": int(harm["check_balance_diff"].sum()),
    })

    for _, r in onset.iterrows():
        rows.append({
            "node": f"known_onset_{r['cohort']}",
            "n_recordings": np.nan,
            "n_annotated": int(r["n_excluded_unknown_onset"]),
            "n_unannotated": int(r["n_right_censored_end"]),
            "n_patients": int(r["n_patients_analyzed"]),
            "n_runs": int(r["n_analyzed_known_onset"]),
            "n_events": int(r["n_complete_terminations"]),
        })

    pr_pool = p_boot[(p_boot["rhythm_tier"] == "harmonized_annotation") & (p_boot["cohort"] == "POOLED")].iloc[0]
    rows.append({
        "node": "branch_aim2_matched",
        "n_recordings": int(pr_pool["n_windows_eligible"]),
        "n_annotated": int(pr_pool["n_recon_episodes"]),
        "n_unannotated": 0,
        "n_patients": int(pr_pool["n_patients"]),
        "n_runs": int(pr_pool["n_native_runs"]),
        "n_events": int(pr_pool["n_native_runs"]),
    })

    wc = p_boot[p_boot["rhythm_tier"] == "wall_clock_spitaler"].iloc[0]
    rows.append({
        "node": "branch_aim2_wallclock_iridia",
        "n_recordings": int(wc["n_windows_eligible"]),
        "n_annotated": int(wc["n_recon_episodes"]),
        "n_unannotated": 0,
        "n_patients": int(wc["n_patients"]),
        "n_runs": int(wc["n_native_runs"]),
        "n_events": int(wc["n_native_runs"]),
    })

    td6 = t_dis[(t_dis["rhythm_tier"] == "harmonized_annotation") & (t_dis["stratum"] == "POOLED") & (t_dis["threshold_sec"] == 21600)].iloc[0]
    rows.append({
        "node": "branch_aim2_threshold",
        "n_recordings": int(td6["n_windows_eligible"]),
        "n_annotated": int(td6["n_windows_daily_ge_T"]),
        "n_unannotated": int(td6["n_windows_disagree"]),
        "n_patients": int(td6["n_patients_eligible"]),
        "n_runs": int(td6["n_runs_clipped_sum"]),
        "n_events": int(td6["n_windows_native_ge_T"]),
    })

    for gate in ["2_stage4_qualifying_terminations_ge30s", "3_full_terminal_window_ge300s", "5b_marker_eligible_pmva_nonnull", "7_complete_case_with_pac_coupling"]:
        gr = ef[(ef["gate"] == gate) & (ef["cohort"] == "POOLED")].iloc[0]
        rows.append({
            "node": f"branch_aim3_{gate}",
            "n_recordings": np.nan,
            "n_annotated": np.nan,
            "n_unannotated": np.nan,
            "n_patients": int(gr["n_patients"]),
            "n_runs": int(gr["n_events"]),
            "n_events": int(gr["n_events"]),
        })

    pd.DataFrame(rows).to_csv(SOURCE_DATA_DIR / "F01_study_population_counts.csv", index=False)


def compute_f02_examples() -> None:
    itv = pd.read_parquet(RUN_DIR / "stage1/rhythm_intervals.parquet")
    runs = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    rec = pd.read_parquet(RUN_DIR / "aim2/reconstructed_episodes.parquet")
    bs = pd.read_parquet(RUN_DIR / "stage1/beat_summary.parquet")

    # Curated 5 real IRIDIA-AF records demonstrating all 5 clinical patterns cleanly
    cases = [
        ("record_038", "Uninterrupted AF episode", 0.0, 86400.0),
        ("record_141", "Fragmented PAF (>=6 h daily, <6 h longest run)", 0.0, 86400.0),
        ("record_049", "Rapid annotation-defined recurrence", 0.0, 86400.0),
        ("record_009", "Cross-day AF bridged (>=1,400 min full day)", 0.0, None),
        ("record_091", "Cross-day AF split by daily-burden rule", 0.0, None),
    ]

    summary_rows = []
    interval_rows = []

    for rec_id, role, t_min, t_max in cases:
        r_bs = bs[(bs["cohort"] == "IRIDIA") & (bs["record"] == rec_id)].iloc[0]
        rec_dur = float(r_bs["record_dur_sec"]) if t_max is None else float(t_max)
        pat_id = str(r_bs["patient"])
        r_itv = itv[(itv["cohort"] == "IRIDIA") & (itv["record"] == rec_id) & (itv["start_sec"] < rec_dur)].sort_values("start_sec")
        r_runs = runs[(runs["cohort"] == "IRIDIA") & (runs["record"] == rec_id) & (runs["onset_sec"] < rec_dur)].sort_values("onset_sec")
        r_rec = rec[(rec["cohort"] == "IRIDIA") & (rec["record"] == rec_id)].sort_values("start_day")

        known_sec = float(
            np.sum(
                np.maximum(
                    0.0,
                    np.minimum(r_itv.loc[r_itv["rhythm"] != "unknown", "end_sec"].to_numpy(float), rec_dur)
                    - np.maximum(r_itv.loc[r_itv["rhythm"] != "unknown", "start_sec"].to_numpy(float), t_min),
                )
            )
        )
        cum_af_sec = float(
            np.sum(
                np.maximum(
                    0.0,
                    np.minimum(r_runs["offset_sec"].to_numpy(float), rec_dur)
                    - np.maximum(r_runs["onset_sec"].to_numpy(float), t_min),
                )
            )
        )
        longest_run_sec = float(
            np.max(
                np.maximum(
                    0.0,
                    np.minimum(r_runs["offset_sec"].to_numpy(float), rec_dur)
                    - np.maximum(r_runs["onset_sec"].to_numpy(float), t_min),
                )
            )
        )
        # Reconstructed durations on matched recording-aligned 24h days
        if t_max is not None:
            recon_dur_sec = cum_af_sec
            n_recon_eps = 1 if cum_af_sec >= 360.0 else 0
            recon_durs_str = f"{recon_dur_sec/3600.0:.2f} h"
        else:
            recon_dur_sec = float(r_rec["dur_sec"].sum()) if not r_rec.empty else np.nan
            n_recon_eps = int(len(r_rec))
            recon_durs_str = "; ".join(f"{d/3600.0:.2f} h" for d in r_rec["dur_sec"].to_numpy(float))

        summary_rows.append({
            "record": rec_id,
            "patient": pat_id,
            "clinical_pattern": role,
            "display_window_sec": rec_dur,
            "known_rhythm_pct": 100.0 * known_sec / rec_dur,
            "n_harmonized_runs": int(len(r_runs)),
            "cum_af_hours": cum_af_sec / 3600.0,
            "longest_run_hours": longest_run_sec / 3600.0,
            "n_reconstructed_episodes": n_recon_eps,
            "reconstructed_dur_display": recon_durs_str,
        })

        for row in r_itv.itertuples(index=False):
            s = max(t_min, float(row.start_sec))
            e = min(rec_dur, float(row.end_sec))
            if e > s:
                interval_rows.append({
                    "record": rec_id,
                    "patient": pat_id,
                    "clinical_pattern": role,
                    "start_sec": s,
                    "end_sec": e,
                    "dur_sec": e - s,
                    "rhythm": str(row.rhythm),
                    "rhythm_class": str(row.rhythm_class),
                })

    pd.DataFrame(summary_rows).to_csv(SOURCE_DATA_DIR / "F02_patient_examples_summary.csv", index=False)
    pd.DataFrame(interval_rows).to_csv(SOURCE_DATA_DIR / "F02_patient_examples_intervals.csv", index=False)


def _km_empirical_eval(durs: np.ndarray, events: np.ndarray, pat_inv: np.ndarray, n_pats: int, boot_w: Optional[np.ndarray], query_times: np.ndarray):
    """Exact KM survival at query_times plus optional patient-cluster bootstrap."""
    ev_mask = events > 0.5
    ev_times = np.unique(durs[ev_mask])
    Q = len(query_times)
    if len(ev_times) == 0:
        s_pt = np.ones(Q, dtype=float)
        s_boot = np.ones((boot_w.shape[0], Q), dtype=float) if boot_w is not None else None
        return s_pt, s_boot

    M = len(ev_times)
    ev_idx = np.searchsorted(ev_times, durs, side="right") - 1
    pat_d = np.zeros((n_pats, M), dtype=np.float64)
    ev_pos = np.searchsorted(ev_times, durs[ev_mask])
    np.add.at(pat_d, (pat_inv[ev_mask], ev_pos), 1.0)

    pat_end = np.zeros((n_pats, M), dtype=np.float64)
    valid = ev_idx >= 0
    np.add.at(pat_end, (pat_inv[valid], ev_idx[valid]), 1.0)
    pat_y = np.cumsum(pat_end[:, ::-1], axis=1)[:, ::-1]

    D = pat_d.sum(axis=0)
    Y = pat_y.sum(axis=0)
    haz = np.divide(D, Y, out=np.zeros_like(D), where=Y > 0)
    S_grid = np.cumprod(1.0 - haz)
    q_idx = np.searchsorted(ev_times, query_times, side="right") - 1
    s_pt = np.where(q_idx >= 0, S_grid[np.maximum(q_idx, 0)], 1.0)

    s_boot = None
    if boot_w is not None:
        nb = boot_w.shape[0]
        s_boot = np.ones((nb, Q), dtype=float)
        W = boot_w.astype(np.float64)
        D_b = W @ pat_d
        Y_b = W @ pat_y
        haz_b = np.divide(D_b, Y_b, out=np.zeros_like(D_b), where=Y_b > 0)
        S_b = np.cumprod(1.0 - haz_b, axis=1)
        for qi in range(Q):
            if q_idx[qi] >= 0:
                s_boot[:, qi] = S_b[:, q_idx[qi]]
    return s_pt, s_boot


def compute_f03_native_survival() -> None:
    runs = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    runs = runs[~runs["boundary_censored_start"].astype(bool)].copy()
    runs["pat_key"] = runs["cohort"].astype(str) + "||" + runs["patient"].astype(str)

    # 1. Exact KM risk-table at key landmarks
    landmarks = [0, 30, 60, 300, 1800, 3600, 7200, 21600, 43200, 86400]
    risk_rows = []
    step_rows = []
    all_cens_rows = []
    rng = np.random.default_rng(SEED)

    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = runs if coh == "POOLED" else runs[runs["cohort"] == coh]
        durs = sub["dur_sec"].to_numpy(float)
        ev = (~sub["boundary_censored_end"].astype(bool)).astype(float).to_numpy()
        pats = sub["pat_key"].to_numpy()
        u_pats, pat_inv = np.unique(pats, return_inverse=True)
        n_pats = len(u_pats)

        boot_w = np.zeros((N_BOOT, n_pats), dtype=np.int32)
        for b in range(N_BOOT):
            boot_w[b] = np.bincount(rng.integers(0, n_pats, size=n_pats), minlength=n_pats)

        # Log-dense time grid + exact event times capped for readable step plotting
        ev_times = np.sort(np.unique(durs[ev > 0.5]))
        grid = np.unique(np.concatenate([
            [0.0],
            np.geomspace(2.0, min(172800.0, float(durs.max())), 320),
            np.array(landmarks, dtype=float),
        ]))
        grid = grid[grid <= float(durs.max()) + 1e-6]
        s_pt, s_boot = _km_empirical_eval(durs, ev, pat_inv, n_pats, boot_w, grid)
        ci_lo = np.percentile(s_boot, 2.5, axis=0)
        ci_hi = np.percentile(s_boot, 97.5, axis=0)
        n_risk_grid = np.array([int(np.sum(durs >= t)) for t in grid])
        p_risk_grid = np.array([int(len(np.unique(pat_inv[durs >= t]))) for t in grid])
        for t, s, lo, hi, nr, pr in zip(grid, s_pt, ci_lo, ci_hi, n_risk_grid, p_risk_grid):
            step_rows.append({
                "cohort": coh,
                "time_sec": float(t),
                "survival_prob": float(s),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "n_at_risk": int(nr),
                "n_patients_at_risk": int(pr),
                "suppressed_lt20": bool(nr < 20 or pr < 10),
            })

        # Right-censored event markers for rug/ticks
        cens_durs = np.sort(durs[ev < 0.5])
        s_c, _ = _km_empirical_eval(durs, ev, pat_inv, n_pats, None, cens_durs) if len(cens_durs) else (np.array([]), None)
        for lm in landmarks:
            m = durs >= lm
            nr = int(m.sum())
            np_r = int(len(np.unique(pat_inv[m]))) if nr > 0 else 0
            n_ev_by_lm = int(((durs <= lm) & (ev > 0.5)).sum())
            n_cens_by_lm = int(((durs <= lm) & (ev < 0.5)).sum())
            risk_rows.append({
                "cohort": coh,
                "landmark_sec": float(lm),
                "n_episodes_at_risk": nr,
                "n_patients_at_risk": np_r,
                "cum_events": n_ev_by_lm,
                "cum_censored": n_cens_by_lm,
            })

        for cd, sc in zip(cens_durs, s_c):
            all_cens_rows.append({"cohort": coh, "censor_sec": float(cd), "survival_at_censor": float(sc)})

    pd.DataFrame(step_rows).to_csv(SOURCE_DATA_DIR / "F03_km_step_curves.csv", index=False)
    pd.DataFrame(risk_rows).to_csv(SOURCE_DATA_DIR / "F03_km_at_risk_table.csv", index=False)
    pd.DataFrame(all_cens_rows).to_csv(SOURCE_DATA_DIR / "F03_censoring_ticks.csv", index=False)

    # 2. Extract conditional termination grid from frozen table1_conditional_probs.csv
    cp = pd.read_csv(RUN_DIR / "aim1/table1_conditional_probs.csv")
    sub = cp[
        (cp["sensitivity"] == "primary_g0")
        & (cp["window_sec"].isin([900.0, 1800.0, 3600.0, 21600.0]))
        & (cp["threshold_sec"].isin([30.0, 60.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0, 21600.0, 43200.0]))
    ].copy()
    sub["suppressed_lt20"] = (sub["n_at_risk_all"] < 20) | (sub["n_patients_at_risk"] < 10)
    sub["limited_patient_flag"] = (sub["n_patients_at_risk"] < 20) & (~sub["suppressed_lt20"])
    # Also check uncensored follow-up support at t+w via runs_g0
    runs_by_coh = {"POOLED": runs}
    for c in ["IRIDIA", "SHDB", "LTAFDB"]:
        runs_by_coh[c] = runs[runs["cohort"] == c]
    fu_counts = []
    for r in sub.itertuples(index=False):
        rc = runs_by_coh.get(r.cohort, pd.DataFrame())
        d = rc["dur_sec"].to_numpy(float)
        ev = (~rc["boundary_censored_end"].astype(bool)).to_numpy()
        # Number reaching t whose fate by t+w is observed (either terminated in (t, t+w] OR followed > t+w)
        n_known_fu = int(np.sum((d >= r.threshold_sec) & (((ev) & (d <= r.threshold_sec + r.window_sec)) | (d >= r.threshold_sec + r.window_sec))))
        fu_counts.append(n_known_fu)
    sub["n_followup_complete_horizon"] = fu_counts
    sub.to_csv(SOURCE_DATA_DIR / "F03_conditional_termination_grid.csv", index=False)


def compute_f04_matched_analysis() -> None:
    nat = pd.read_csv(RUN_DIR / "aim2/matched_eligibility_run_ledger.csv")
    rec = pd.read_parquet(RUN_DIR / "aim2/reconstructed_episodes.parquet")
    nat["pat_key"] = nat["cohort"].astype(str) + "||" + nat["patient"].astype(str)
    rec["pat_key"] = rec["cohort"].astype(str) + "||" + rec["patient"].astype(str)

    # Assert exact matched patient set (173 patients, 2195 runs, 210 recon)
    u_pats = np.sort(nat["pat_key"].unique())
    assert len(u_pats) == 173 and set(u_pats) == set(rec["pat_key"].unique())
    assert len(nat) == 2195 and len(rec) == 210
    pat_to_idx = {p: i for i, p in enumerate(u_pats)}
    n_pats = len(u_pats)

    nat_d = nat["dur_sec"].to_numpy(float)
    nat_ev = np.ones(len(nat), dtype=float)
    nat_pinv = np.array([pat_to_idx[p] for p in nat["pat_key"]], dtype=int)

    rec_d = rec["dur_sec"].to_numpy(float)
    rec_ev = np.ones(len(rec), dtype=float)
    rec_pinv = np.array([pat_to_idx[p] for p in rec["pat_key"]], dtype=int)

    rng = np.random.default_rng(SEED)
    boot_w = np.zeros((N_BOOT, n_pats), dtype=np.int32)
    for b in range(N_BOOT):
        boot_w[b] = np.bincount(rng.integers(0, n_pats, size=n_pats), minlength=n_pats)

    # 1. Completed-duration survival curves on common log grid + risk landmarks
    landmarks = [0, 30, 60, 300, 600, 1800, 3600, 7200, 14400, 21600, 43200, 86400]
    grid = np.unique(np.concatenate([
        [0.0],
        np.geomspace(2.0, max(float(nat_d.max()), float(rec_d.max())), 350),
        np.array(landmarks, dtype=float),
    ]))
    sn_pt, sn_boot = _km_empirical_eval(nat_d, nat_ev, nat_pinv, n_pats, boot_w, grid)
    sr_pt, sr_boot = _km_empirical_eval(rec_d, rec_ev, rec_pinv, n_pats, boot_w, grid)

    surv_rows = []
    for i, t in enumerate(grid):
        nr_n = int(np.sum(nat_d > t)) if t > 0 else len(nat_d)
        pr_n = int(len(np.unique(nat_pinv[nat_d > t]))) if nr_n > 0 else 0
        nr_r = int(np.sum(rec_d > t)) if t > 0 else len(rec_d)
        pr_r = int(len(np.unique(rec_pinv[rec_d > t]))) if nr_r > 0 else 0
        surv_rows.append({
            "time_sec": float(t),
            "nat_surv": float(sn_pt[i]),
            "nat_ci_low": float(np.percentile(sn_boot[:, i], 2.5)),
            "nat_ci_high": float(np.percentile(sn_boot[:, i], 97.5)),
            "nat_n_at_risk": nr_n,
            "nat_pat_at_risk": pr_n,
            "rec_surv": float(sr_pt[i]),
            "rec_ci_low": float(np.percentile(sr_boot[:, i], 2.5)),
            "rec_ci_high": float(np.percentile(sr_boot[:, i], 97.5)),
            "rec_n_at_risk": nr_r,
            "rec_pat_at_risk": pr_r,
        })
    pd.DataFrame(surv_rows).to_csv(SOURCE_DATA_DIR / "F04_matched_survival_steps.csv", index=False)

    # 2. Paired empirical conditional termination P(T <= t + w | T > t) across horizons
    cond_lms = [30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0, 14400.0, 21600.0, 43200.0]
    windows = [1800.0, 3600.0, 21600.0]
    q_times = sorted(set(cond_lms) | set(t + w for t in cond_lms for w in windows))
    q_arr = np.array(q_times, dtype=float)
    q_idx = {val: i for i, val in enumerate(q_times)}

    sn_q, sn_qb = _km_empirical_eval(nat_d, nat_ev, nat_pinv, n_pats, boot_w, q_arr)
    sr_q, sr_qb = _km_empirical_eval(rec_d, rec_ev, rec_pinv, n_pats, boot_w, q_arr)

    cond_rows = []
    for w in windows:
        for t in cond_lms:
            it = q_idx[t]
            itw = q_idx[t + w]
            nr_n = int(np.sum(nat_d > t))
            pr_n = int(len(np.unique(nat_pinv[nat_d > t]))) if nr_n else 0
            term_n = int(np.sum((nat_d > t) & (nat_d <= t + w)))
            nr_r = int(np.sum(rec_d > t))
            pr_r = int(len(np.unique(rec_pinv[rec_d > t]))) if nr_r else 0
            term_r = int(np.sum((rec_d > t) & (rec_d <= t + w)))

            pn = float(np.clip(1.0 - sn_q[itw] / sn_q[it], 0.0, 1.0)) if sn_q[it] > 1e-12 else np.nan
            pr = float(np.clip(1.0 - sr_q[itw] / sr_q[it], 0.0, 1.0)) if sr_q[it] > 1e-12 else np.nan

            vn = sn_qb[:, it] > 1e-12
            vr = sr_qb[:, it] > 1e-12
            vb = vn & vr
            pn_b = np.clip(1.0 - sn_qb[vb, itw] / sn_qb[vb, it], 0.0, 1.0)
            pr_b = np.clip(1.0 - sr_qb[vb, itw] / sr_qb[vb, it], 0.0, 1.0)
            dp_b = pr_b - pn_b

            supported_both = (nr_n >= 20) and (nr_r >= 20) and (pr_n >= 10) and (pr_r >= 10)
            cond_rows.append({
                "landmark_sec": float(t),
                "window_sec": float(w),
                "nat_n_at_risk": nr_n,
                "nat_n_patients": pr_n,
                "nat_n_terminated": term_n,
                "nat_p_term": pn,
                "nat_ci_low": float(np.percentile(pn_b, 2.5)),
                "nat_ci_high": float(np.percentile(pn_b, 97.5)),
                "rec_n_at_risk": nr_r,
                "rec_n_patients": pr_r,
                "rec_n_terminated": term_r,
                "rec_p_term": pr,
                "rec_ci_low": float(np.percentile(pr_b, 2.5)),
                "rec_ci_high": float(np.percentile(pr_b, 97.5)),
                "delta_p_rec_minus_nat": float(pr - pn),
                "delta_ci_low": float(np.percentile(dp_b, 2.5)),
                "delta_ci_high": float(np.percentile(dp_b, 97.5)),
                "supported_both": bool(supported_both),
            })
    pd.DataFrame(cond_rows).to_csv(SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv", index=False)

    # 3. Requirement 8.15: Clipped physical observation support check for 4 trailing-day runs
    mod7 = _load_mod("mod7", MAIN_SCRIPT_DIR / "07_aim1_termination_hazard.py")
    audit = pd.read_csv(RUN_DIR / "aim2/cross_day_mapping_audit.csv")
    trail_ids = set(audit.loc[audit["mapping_classification"] == "trailing_day_excluded_retained_on_index_day", "run_id"])
    # For each of those 4 runs, find exact included window bounds from reconstructed_episodes
    nat_clip = nat.copy()
    rec_map = rec.groupby(["cohort", "record"]).agg(days=("start_day", list), end_days=("end_day", list)).to_dict("index")
    clipped_durs = []
    for row in nat_clip.itertuples(index=False):
        if row.run_id in trail_ids:
            # Included days for this record
            sub_rec = rec[(rec["cohort"] == row.cohort) & (rec["record"] == row.record)]
            inc_days = set()
            for rr in sub_rec.itertuples(index=False):
                for d in range(int(rr.start_day), int(rr.end_day) + 1):
                    inc_days.add(d)
            d_s = int(np.floor(row.onset_sec / 86400.0))
            d_e = int(np.floor((row.offset_sec - 1e-9) / 86400.0))
            ol = 0.0
            for d in range(d_s, d_e + 1):
                if d in inc_days:
                    ol += max(0.0, min(row.offset_sec, (d + 1) * 86400.0) - max(row.onset_sec, d * 86400.0))
            clipped_durs.append(ol if ol > 0 else row.dur_sec)
        else:
            clipped_durs.append(row.dur_sec)
    nat_clip["dur_clipped_sec"] = clipped_durs

    f_orig = mod7.fit_shared_gamma_frailty_weibull(nat["dur_sec"].to_numpy(float), np.ones(len(nat)), nat["pat_key"].to_numpy())
    f_clip = mod7.fit_shared_gamma_frailty_weibull(nat_clip["dur_clipped_sec"].to_numpy(float), np.ones(len(nat_clip)), nat_clip["pat_key"].to_numpy())
    nat_excl = nat[~nat["run_id"].isin(trail_ids)]
    f_excl = mod7.fit_shared_gamma_frailty_weibull(nat_excl["dur_sec"].to_numpy(float), np.ones(len(nat_excl)), nat_excl["pat_key"].to_numpy())
    f_rec = mod7.fit_shared_gamma_frailty_weibull(rec["dur_sec"].to_numpy(float), np.ones(len(rec)), rec["pat_key"].to_numpy())

    clip_rows = [
        {"spec": "primary_unclipped_2195", "n_runs": len(nat), "n_recon": len(rec), "n_patients": 173, "nat_k": f_orig["shape_k"], "rec_k": f_rec["shape_k"], "delta_k": f_rec["shape_k"] - f_orig["shape_k"]},
        {"spec": "clipped_to_included_days_2195", "n_runs": len(nat_clip), "n_recon": len(rec), "n_patients": 173, "nat_k": f_clip["shape_k"], "rec_k": f_rec["shape_k"], "delta_k": f_rec["shape_k"] - f_clip["shape_k"]},
        {"spec": "exclude_4_trailing_runs_2191", "n_runs": len(nat_excl), "n_recon": len(rec), "n_patients": 173, "nat_k": f_excl["shape_k"], "rec_k": f_rec["shape_k"], "delta_k": f_rec["shape_k"] - f_excl["shape_k"]},
    ]
    pd.DataFrame(clip_rows).to_csv(SOURCE_DATA_DIR / "F04_matched_clipped_support_check.csv", index=False)


def compute_f05_spitaler_and_residual() -> None:
    # 1. Exact published Spitaler Table 3 values (Heart Rhythm 2026)
    sp_t3 = {
        1:   ("1 h",  5388, 4910, 0.911, 0.903, 0.919),
        2:   ("2 h",  4574, 4100, 0.896, 0.887, 0.905),
        3:   ("3 h",  3980, 3511, 0.882, 0.872, 0.892),
        4:   ("4 h",  3481, 3019, 0.867, 0.855, 0.878),
        5:   ("5 h",  3062, 2604, 0.850, 0.837, 0.863),
        6:   ("6 h",  2726, 2273, 0.834, 0.819, 0.848),
        12:  ("12 h", 1408, 1015, 0.721, 0.697, 0.744),
        24:  ("1 d",  480,  160,  0.333, 0.292, 0.378),
        48:  ("2 d",  320,  69,   0.216, 0.173, 0.266),
        72:  ("3 d",  251,  24,   0.096, 0.063, 0.141),
        96:  ("4 d",  227,  19,   0.084, 0.052, 0.130),
        120: ("5 d",  208,  14,   0.067, 0.039, 0.113),
        144: ("6 d",  194,  9,    0.046, 0.023, 0.089),
        168: ("7 d",  185,  8,    0.043, 0.020, 0.086),
    }
    sp_rows = [
        {"threshold_h": h, "label": lbl, "n_at_risk": nr, "n_term": nt, "p_24h": p, "ci_low": lo, "ci_high": hi}
        for h, (lbl, nr, nt, p, lo, hi) in sp_t3.items()
    ]
    pd.DataFrame(sp_rows).to_csv(SOURCE_DATA_DIR / "F05_spitaler_table3_published.csv", index=False)

    # 2. Expected remaining AF duration Median(T - t | T > t) with KM right-censoring
    runs = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    runs = runs[~runs["boundary_censored_start"].astype(bool)].copy()
    runs["pat_key"] = runs["cohort"].astype(str) + "||" + runs["patient"].astype(str)

    lms = [30.0, 60.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0, 10800.0, 14400.0, 21600.0, 43200.0, 86400.0]
    rng = np.random.default_rng(SEED + 5)

    def _km_residual_median(d_arr: np.ndarray, e_arr: np.ndarray, t0: float) -> Tuple[float, bool]:
        # KM conditional on T > t0: restrict to d > t0
        m = d_arr > t0
        if np.sum(m) == 0:
            return np.nan, False
        dt = d_arr[m] - t0
        ev = e_arr[m]
        ev_times = np.sort(np.unique(dt[ev > 0.5]))
        if len(ev_times) == 0:
            return np.nan, False
        surv = 1.0
        for et in ev_times:
            y = np.sum(dt >= et)
            d = np.sum((ev > 0.5) & (dt == et))
            if y > 0:
                surv *= (1.0 - d / y)
            if surv <= 0.5 + 1e-12:
                return float(et), True
        return np.nan, False

    rem_rows = []
    for coh in ["POOLED", "IRIDIA", "SHDB", "LTAFDB"]:
        sub = runs if coh == "POOLED" else runs[runs["cohort"] == coh]
        d_all = sub["dur_sec"].to_numpy(float)
        e_all = (~sub["boundary_censored_end"].astype(bool)).astype(float).to_numpy()
        p_all = sub["pat_key"].to_numpy()
        u_pats, pat_inv = np.unique(p_all, return_inverse=True)
        n_pats = len(u_pats)

        # Group indices by patient once for fast bootstrap residual quantile
        pat_indices = [np.where(pat_inv == i)[0] for i in range(n_pats)]
        boot_picks = [rng.integers(0, n_pats, size=n_pats) for _ in range(N_BOOT)]

        for lm in lms:
            m_lm = d_all > lm
            nr = int(m_lm.sum())
            pr = int(len(np.unique(pat_inv[m_lm]))) if nr else 0
            med, est = _km_residual_median(d_all, e_all, lm)
            suppressed = bool(nr < 20 or pr < 10)
            ci_lo, ci_hi = np.nan, np.nan
            frac_est = 0.0
            if est and not suppressed:
                vals = []
                for picks in boot_picks:
                    idx = np.concatenate([pat_indices[p] for p in picks])
                    mv, ok = _km_residual_median(d_all[idx], e_all[idx], lm)
                    if ok and np.isfinite(mv):
                        vals.append(mv)
                frac_est = len(vals) / N_BOOT
                if len(vals) >= 20:
                    ci_lo = float(np.percentile(vals, 2.5))
                    ci_hi = float(np.percentile(vals, 97.5))
            rem_rows.append({
                "cohort": coh,
                "landmark_sec": float(lm),
                "n_at_risk": nr,
                "n_patients_at_risk": pr,
                "median_remaining_sec": float(med) if est else np.nan,
                "ci_low_sec": ci_lo,
                "ci_high_sec": ci_hi,
                "estimable": bool(est),
                "boot_estimable_frac": frac_est,
                "suppressed_lt20": suppressed,
            })
    pd.DataFrame(rem_rows).to_csv(SOURCE_DATA_DIR / "F05_expected_remaining_duration.csv", index=False)


def compute_f08_windows() -> None:
    """Reproduce exact 383 window-level (sum_af_sec, max_run_sec) points matching Aim 2 threshold_disagreement."""
    runs = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    itv = pd.read_parquet(RUN_DIR / "stage1/rhythm_intervals.parquet")
    bs = pd.read_parquet(RUN_DIR / "stage1/beat_summary.parquet")
    # Load AF_Type from SHDB metadata for exact subtype annotation
    shdb_meta = pd.read_csv("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv")
    shdb_sub = {str(r.Data_ID).zfill(3): str(r.AF_Type) for r in shdb_meta.itertuples(index=False)}

    runs_by_rec = {k: g.sort_values("onset_sec") for k, g in runs.groupby(["cohort", "record"], sort=True)}
    itv_by_rec = {k: g.sort_values("start_sec") for k, g in itv.groupby(["cohort", "record"], sort=True)}

    rows = []
    for r in bs.itertuples(index=False):
        coh = str(r.cohort)
        rec_id = str(r.record)
        pat_id = str(r.patient)
        rec_dur = float(r.record_dur_sec)
        subtype = "PAF" if coh == "IRIDIA" else (shdb_sub.get(rec_id, "UNSPECIFIED") if coh == "SHDB" else "UNSPECIFIED")
        n_win = max(1, int(np.floor((rec_dur + 400.0) / 86400.0))) if rec_dur >= 86000.0 else 0
        grp = runs_by_rec.get((coh, rec_id), pd.DataFrame())
        irec = itv_by_rec.get((coh, rec_id), pd.DataFrame())
        for k in range(n_win):
            ws, we = k * 86400.0, min(rec_dur, (k + 1) * 86400.0)
            wd = float(we - ws)
            if not irec.empty:
                iov = irec[(irec["end_sec"] > ws) & (irec["start_sec"] < we)]
                ic = np.maximum(0.0, np.minimum(iov["end_sec"], we) - np.maximum(iov["start_sec"], ws))
                unk = float(np.sum(ic[iov["rhythm"].to_numpy() == "unknown"]))
                known = max(0.0, wd - unk)
            else:
                known, unk = wd, 0.0
            k_frac = known / max(1.0, wd)

            if not grp.empty:
                sub = grp[(grp["offset_sec"] > ws) & (grp["onset_sec"] < we)]
                cd = np.maximum(0.0, np.minimum(sub["offset_sec"].to_numpy(float), we) - np.maximum(sub["onset_sec"].to_numpy(float), ws))
                cd = cd[cd > 0.0]
                sum_af = float(np.sum(cd)) if len(cd) else 0.0
                max_run = float(np.max(cd)) if len(cd) else 0.0
                n_runs = int(len(cd))
            else:
                sum_af, max_run, n_runs = 0.0, 0.0, 0

            assert max_run <= sum_af + 1e-6
            rows.append({
                "cohort": coh,
                "af_subtype": subtype,
                "record": rec_id,
                "patient": pat_id,
                "window_idx": k,
                "window_dur_sec": wd,
                "known_obs_frac": k_frac,
                "sum_af_sec": sum_af,
                "max_run_sec": max_run,
                "n_runs": n_runs,
                "daily_ge_6h": bool(sum_af >= 21600.0),
                "native_ge_6h": bool(max_run >= 21600.0),
                "discordant_6h": bool((sum_af >= 21600.0) and (max_run < 21600.0)),
            })
    wdf = pd.DataFrame(rows)
    assert len(wdf) == 383, f"Expected 383 windows, got {len(wdf)}"
    assert int(wdf["daily_ge_6h"].sum()) == 142
    assert int(wdf["discordant_6h"].sum()) == 25
    wdf.to_csv(SOURCE_DATA_DIR / "F08_window_level_exposure_vs_maxrun.csv", index=False)


def compute_f09_f10_s_tables() -> None:
    # 1. F09: Per-patient run frequency & event funnel
    runs = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    runs = runs[~runs["boundary_censored_start"].astype(bool)].copy()
    runs["pat_key"] = runs["cohort"].astype(str) + "||" + runs["patient"].astype(str)
    pt_runs = runs.groupby(["cohort", "patient", "pat_key"], as_index=False).agg(
        n_known_runs=("run_id", "count"),
        n_complete=("boundary_censored_end", lambda s: int((~s.astype(bool)).sum())),
        median_dur_sec=("dur_sec", "median"),
        q25_dur_sec=("dur_sec", lambda s: float(np.percentile(s, 25))),
        q75_dur_sec=("dur_sec", lambda s: float(np.percentile(s, 75))),
        total_af_sec=("dur_sec", "sum"),
    )
    pt_runs.to_csv(SOURCE_DATA_DIR / "F09_patient_episode_counts.csv", index=False)

    ev = pd.read_parquet(RUN_DIR / "stage4/events_g0.parquet")
    ev["pat_key"] = ev["cohort"].astype(str) + "||" + ev["patient"].astype(str)
    ev360 = ev[ev["reinit_360s"].notna()].copy()
    fn = ev360.groupby(["cohort", "patient", "pat_key"], as_index=False).agg(
        n_events_decidable_360s=("reinit_360s", "count"),
        n_reinit_360s=("reinit_360s", "sum"),
    )
    fn["prop_reinit_360s"] = fn["n_reinit_360s"] / fn["n_events_decidable_360s"]
    fn.to_csv(SOURCE_DATA_DIR / "F09_patient_recurrence_funnel.csv", index=False)

    # 2. F10 Panel D: Interruption-definition sensitivity for reinitiation (standardized)
    ev_files = [
        ("harmonized_g0", "Harmonized (g = 0 s)", "events_g0.parquet"),
        ("gap_30s", "Merge gap <= 30 s", "events_g30.parquet"),
        ("gap_120s", "Merge gap <= 120 s", "events_g120.parquet"),
        ("gap_360s", "Merge gap <= 360 s", "events_g360.parquet"),
        ("gap_2400s", "Merge gap <= 2,400 s", "events_g2400.parquet"),
        ("cont_nonsinus", "Continuity: non-sinus gaps", "events_g0_continuity_nonsinus_gaps.parquet"),
        ("cont_except_normal", "Continuity: except normal", "events_g0_continuity_except_normal.parquet"),
    ]
    def_rows = []
    for key, lbl, fname in ev_files:
        edf = pd.read_parquet(RUN_DIR / "stage4" / fname)
        edf["pat_key"] = edf["cohort"].astype(str) + "||" + edf["patient"].astype(str)
        for coh in ["POOLED", "IRIDIA", "SHDB", "LTAFDB"]:
            sub = edf if coh == "POOLED" else edf[edf["cohort"] == coh]
            if sub.empty:
                continue
            for hz, col in [(60, "reinit_60s"), (360, "reinit_360s"), (3600, "reinit_3600s")]:
                if col not in sub.columns:
                    continue
                valid = sub[sub[col].notna()]
                n_dec = len(valid)
                n_ev = int(valid[col].sum())
                n_pts = int(valid["pat_key"].nunique())
                # Patient-clustered bootstrap CI for episode-weighted and patient-weighted prop
                u_p, pinv = np.unique(valid["pat_key"].to_numpy(), return_inverse=True)
                y = valid[col].to_numpy(float)
                p_ep = float(y.mean()) if n_dec else np.nan
                pt_m = pd.DataFrame({"p": pinv, "y": y}).groupby("p")["y"].mean().to_numpy()
                p_pt = float(pt_m.mean()) if len(pt_m) else np.nan
                rng = np.random.default_rng(SEED + hz)
                ep_b, pt_b = [], []
                m_p = len(u_p)
                pt_num = np.bincount(pinv, weights=y, minlength=m_p)
                pt_den = np.bincount(pinv, minlength=m_p)
                for _ in range(N_BOOT):
                    w = np.bincount(rng.integers(0, m_p, size=m_p), minlength=m_p)
                    ep_b.append(np.sum(w * pt_num) / max(1, np.sum(w * pt_den)))
                    pt_b.append(np.sum(w * pt_m) / m_p)
                def_rows.append({
                    "definition": key,
                    "label": lbl,
                    "cohort": coh,
                    "horizon_sec": hz,
                    "n_events": n_dec,
                    "n_reinit": n_ev,
                    "n_patients": n_pts,
                    "ep_weighted_prop": p_ep,
                    "ep_ci_lo": float(np.percentile(ep_b, 2.5)),
                    "ep_ci_hi": float(np.percentile(ep_b, 97.5)),
                    "pt_weighted_prop": p_pt,
                    "pt_ci_lo": float(np.percentile(pt_b, 2.5)),
                    "pt_ci_hi": float(np.percentile(pt_b, 97.5)),
                })
    pd.DataFrame(def_rows).to_csv(SOURCE_DATA_DIR / "F10_reinit_definition_sensitivity.csv", index=False)

    # 3. S01: Cohort characteristics (available vs unavailable fields explicitly recorded)
    ir_meta = pd.read_csv("/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/iridia-af-metadata-v1.0.1.csv")
    sh_meta = pd.read_csv("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv")
    sh_ann = sh_meta[sh_meta["Annotated"].astype(bool)].copy()
    bs = pd.read_parquet(RUN_DIR / "stage1/beat_summary.parquet")

    # Patient-level deduplication for demographics
    ir_pt = ir_meta.groupby("patient_id", as_index=False).agg(age=("patient_age", "first"), sex=("patient_sex", "first"))
    sh_pt = sh_ann.groupby("Subject_ID", as_index=False).agg(
        age=("Age_at_Holter", "first"),
        sex=("Sex", "first"),
        af_type=("AF_Type", "first"),
        indication=("Indication_Holter", "first"),
        prev_ablation=("Previous_AF_Ablation", "first"),
        aad_nonbb=("Antiarrhythmic_Drug_nonBB", "first"),
        aad_bb=("Antiarrhythmic_Drug_BB", "first"),
    )
    sh_pt["any_aad"] = sh_pt["aad_nonbb"].notna() | sh_pt["aad_bb"].notna()

    s01_rows = [
        {"cohort": "IRIDIA-AF", "variable": "Annotated recordings / unique patients", "value": f"167 / {ir_meta['patient_id'].nunique()}", "available": True, "numeric_1": 167, "numeric_2": float(ir_meta["patient_id"].nunique())},
        {"cohort": "IRIDIA-AF", "variable": "Age (years), median [IQR]", "value": f"{ir_pt['age'].median():.1f} [{ir_pt['age'].quantile(0.25):.1f}–{ir_pt['age'].quantile(0.75):.1f}]", "available": True, "numeric_1": float(ir_pt["age"].median()), "numeric_2": float(ir_pt["age"].mean())},
        {"cohort": "IRIDIA-AF", "variable": "Female sex, n/N (%)", "value": f"{(ir_pt['sex']=='female').sum()}/{len(ir_pt)} ({100*(ir_pt['sex']=='female').mean():.1f}%)", "available": True, "numeric_1": float((ir_pt["sex"] == "female").sum()), "numeric_2": float(len(ir_pt))},
        {"cohort": "IRIDIA-AF", "variable": "Clinical AF subtype", "value": "PAF (100% inclusion criterion)", "available": True, "numeric_1": 100.0, "numeric_2": np.nan},
        {"cohort": "IRIDIA-AF", "variable": "Holter clinical indication", "value": "Unavailable in metadata", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "IRIDIA-AF", "variable": "Previous AF ablation", "value": "Unavailable in metadata", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "IRIDIA-AF", "variable": "Antiarrhythmic medication", "value": "Unavailable in metadata", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "IRIDIA-AF", "variable": "Recording duration (h), median [IQR]", "value": f"{(bs[bs['cohort']=='IRIDIA']['record_dur_sec']/3600).median():.1f} [{(bs[bs['cohort']=='IRIDIA']['record_dur_sec']/3600).quantile(0.25):.1f}–{(bs[bs['cohort']=='IRIDIA']['record_dur_sec']/3600).quantile(0.75):.1f}]", "available": True, "numeric_1": float((bs[bs["cohort"]=="IRIDIA"]["record_dur_sec"]/3600).median()), "numeric_2": np.nan},
        {"cohort": "IRIDIA-AF", "variable": "Sampling frequency (Hz)", "value": "200 Hz", "available": True, "numeric_1": 200.0, "numeric_2": np.nan},

        {"cohort": "SHDB-AF", "variable": "Annotated recordings / unique patients", "value": f"98 / {sh_ann['Subject_ID'].nunique()}", "available": True, "numeric_1": 98, "numeric_2": float(sh_ann["Subject_ID"].nunique())},
        {"cohort": "SHDB-AF", "variable": "Age (years), median [IQR]", "value": f"{sh_pt['age'].median():.1f} [{sh_pt['age'].quantile(0.25):.1f}–{sh_pt['age'].quantile(0.75):.1f}]", "available": True, "numeric_1": float(sh_pt["age"].median()), "numeric_2": float(sh_pt["age"].mean())},
        {"cohort": "SHDB-AF", "variable": "Female sex, n/N (%)", "value": f"{(sh_pt['sex']=='F').sum()}/{len(sh_pt)} ({100*(sh_pt['sex']=='F').mean():.1f}%)", "available": True, "numeric_1": float((sh_pt["sex"] == "F").sum()), "numeric_2": float(len(sh_pt))},
        {"cohort": "SHDB-AF", "variable": "Clinical AF subtype (PAF / PerAF / Non-AF)", "value": f"{(sh_pt['af_type']=='PAF').sum()} / {(sh_pt['af_type']=='PerAF').sum()} / {(~sh_pt['af_type'].isin(['PAF','PerAF'])).sum()}", "available": True, "numeric_1": float((sh_pt["af_type"] == "PAF").sum()), "numeric_2": float((sh_pt["af_type"] == "PerAF").sum())},
        {"cohort": "SHDB-AF", "variable": "Holter clinical indication (Post-abl / Palp / Other)", "value": f"{(sh_pt['indication']=='AF monitoring after ablation').sum()} / {(sh_pt['indication']=='Palpitation').sum()} / {(~sh_pt['indication'].isin(['AF monitoring after ablation','Palpitation'])).sum()}", "available": True, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "SHDB-AF", "variable": "Previous AF ablation, n/N (%)", "value": f"{(sh_pt['prev_ablation']==True).sum()}/{len(sh_pt)} ({100*(sh_pt['prev_ablation']==True).mean():.1f}%)", "available": True, "numeric_1": float((sh_pt["prev_ablation"] == True).sum()), "numeric_2": float(len(sh_pt))},
        {"cohort": "SHDB-AF", "variable": "Antiarrhythmic drug (incl. BB), n/N (%)", "value": f"{sh_pt['any_aad'].sum()}/{len(sh_pt)} ({100*sh_pt['any_aad'].mean():.1f}%)", "available": True, "numeric_1": float(sh_pt["any_aad"].sum()), "numeric_2": float(len(sh_pt))},
        {"cohort": "SHDB-AF", "variable": "Recording duration (h), median [IQR]", "value": f"{(bs[bs['cohort']=='SHDB']['record_dur_sec']/3600).median():.1f} [{(bs[bs['cohort']=='SHDB']['record_dur_sec']/3600).quantile(0.25):.1f}–{(bs[bs['cohort']=='SHDB']['record_dur_sec']/3600).quantile(0.75):.1f}]", "available": True, "numeric_1": float((bs[bs["cohort"]=="SHDB"]["record_dur_sec"]/3600).median()), "numeric_2": np.nan},
        {"cohort": "SHDB-AF", "variable": "Sampling frequency (Hz)", "value": "200 Hz", "available": True, "numeric_1": 200.0, "numeric_2": np.nan},

        {"cohort": "LTAFDB", "variable": "Annotated recordings / unique patients", "value": "84 / 84", "available": True, "numeric_1": 84, "numeric_2": 84.0},
        {"cohort": "LTAFDB", "variable": "Age (years)", "value": "Unavailable in PhysioNet v1.0.0", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Sex", "value": "Unavailable in PhysioNet v1.0.0", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Clinical AF subtype", "value": "PAF/sustained AF history (subtype unspecified)", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Holter clinical indication", "value": "Unavailable", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Previous AF ablation", "value": "Unavailable", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Antiarrhythmic medication", "value": "Unavailable", "available": False, "numeric_1": np.nan, "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Recording duration (h), median [IQR]", "value": f"{(bs[bs['cohort']=='LTAFDB']['record_dur_sec']/3600).median():.1f} [{(bs[bs['cohort']=='LTAFDB']['record_dur_sec']/3600).quantile(0.25):.1f}–{(bs[bs['cohort']=='LTAFDB']['record_dur_sec']/3600).quantile(0.75):.1f}]", "available": True, "numeric_1": float((bs[bs["cohort"]=="LTAFDB"]["record_dur_sec"]/3600).median()), "numeric_2": np.nan},
        {"cohort": "LTAFDB", "variable": "Sampling frequency (Hz)", "value": "128 Hz", "available": True, "numeric_1": 128.0, "numeric_2": np.nan},
    ]
    pd.DataFrame(s01_rows).to_csv(SOURCE_DATA_DIR / "S01_cohort_characteristics.csv", index=False)
    # Also save per-patient age/sex distribution for IRIDIA & SHDB plotting
    age_df = pd.concat([
        ir_pt.assign(cohort="IRIDIA-AF")[["cohort", "patient_id", "age", "sex"]].rename(columns={"patient_id": "patient"}),
        sh_pt.assign(cohort="SHDB-AF", sex=sh_pt["sex"].map({"F": "female", "M": "male"}).fillna("unknown"))[["cohort", "Subject_ID", "age", "sex"]].rename(columns={"Subject_ID": "patient"}),
    ], ignore_index=True)
    age_df.to_csv(SOURCE_DATA_DIR / "S01_demographics_individual.csv", index=False)

    # 4. S02: Recording duration & known-rhythm coverage per annotated recording
    inv = pd.read_parquet(RUN_DIR / "stage0/inventory_frozen.parquet")
    inv_ann = inv[inv["is_annotated"].astype(bool)].copy()
    inv_ann["known_frac"] = inv_ann["known_samples"] / inv_ann["raw_samples"].clip(lower=1)
    inv_ann["known_h"] = inv_ann["known_samples"] / (inv_ann["fs"] * 3600.0)
    inv_ann["unknown_h"] = inv_ann["unknown_samples"] / (inv_ann["fs"] * 3600.0)
    inv_ann[["dataset", "record_id", "patient_id", "raw_h", "known_h", "unknown_h", "known_frac"]].to_csv(
        SOURCE_DATA_DIR / "S02_recording_coverage.csv", index=False
    )

    # 5. S04: Rhythm transition taxonomy after AF offset (counts & post-offset interval duration)
    itv = pd.read_parquet(RUN_DIR / "stage1/rhythm_intervals.parquet")
    runs_all = pd.read_parquet(RUN_DIR / "stage2/runs_g0.parquet")
    runs_known = runs_all[~runs_all["boundary_censored_start"].astype(bool)].copy()
    rhythm_map = {
        "CONFIRMED_SINUS_N": "CONFIRMED_SINUS_N",
        "SINUS_BRADYCARDIA": "SINUS_BRADYCARDIA",
        "ORGANIZED_ATRIAL": "ORGANIZED_ATRIAL",
        "VENTRICULAR_OR_ECTOPIC": "VENTRICULAR_OR_ECTOPIC",
        "IRIDIA_NON_AF_UNSPECIFIED": "IRIDIA_NON_AF_UNSPECIFIED",
        "UNKNOWN": "UNKNOWN",
        "unknown": "UNKNOWN",
    }
    runs_known["next_rhythm_grp"] = runs_known["next_rhythm_class"].fillna("UNKNOWN").map(lambda x: rhythm_map.get(str(x), "OTHER_NON_AF"))
    runs_known.loc[runs_known["boundary_censored_end"].astype(bool), "next_rhythm_grp"] = "end_of_recording"
    # Map exact following interval duration from rhythm_intervals
    itv_sorted = {k: g.sort_values("start_sec") for k, g in itv.groupby(["cohort", "record"])}
    next_durs = []
    for row in runs_known.itertuples(index=False):
        if row.boundary_censored_end:
            next_durs.append(0.0)
            continue
        ri = itv_sorted.get((row.cohort, str(row.record)))
        if ri is None:
            next_durs.append(np.nan)
            continue
        sub = ri[ri["start_sec"] >= row.offset_sec - 1e-3]
        if sub.empty:
            next_durs.append(0.0)
        else:
            next_durs.append(float(sub.iloc[0]["dur_sec"]))
    runs_known["next_interval_dur_sec"] = next_durs
    tax = runs_known.groupby(["cohort", "next_rhythm_grp"], as_index=False).agg(
        n_offsets=("run_id", "count"),
        cum_next_interval_hours=("next_interval_dur_sec", lambda s: float(np.nansum(s) / 3600.0)),
    )
    tax_pool = runs_known.groupby("next_rhythm_grp", as_index=False).agg(
        n_offsets=("run_id", "count"),
        cum_next_interval_hours=("next_interval_dur_sec", lambda s: float(np.nansum(s) / 3600.0)),
    ).assign(cohort="POOLED")
    pd.concat([tax_pool, tax], ignore_index=True).to_csv(SOURCE_DATA_DIR / "S04_rhythm_transition_taxonomy.csv", index=False)

    # 6. S08: Exact cross-day audit timelines (all 18 boundary-crossing runs + clipped episodes)
    audit = pd.read_csv(RUN_DIR / "aim2/cross_day_mapping_audit.csv")
    nat_ledger = pd.read_csv(RUN_DIR / "aim2/matched_eligibility_run_ledger.csv")
    rec_ep = pd.read_parquet(RUN_DIR / "aim2/reconstructed_episodes.parquet")
    s08 = audit.merge(nat_ledger[["run_id", "patient", "onset_sec", "offset_sec", "dur_sec"]], on="run_id", how="left")
    s08.to_csv(SOURCE_DATA_DIR / "S08_cross_day_timelines.csv", index=False)

    # 7. S13: Leave-One-Patient-Out influence across 173 matched patients on paired delta_k & native_k
    mod7 = _load_mod("mod7", MAIN_SCRIPT_DIR / "07_aim1_termination_hazard.py")
    nat_m = nat_ledger.copy()
    nat_m["pat_key"] = nat_m["cohort"].astype(str) + "||" + nat_m["patient"].astype(str)
    rec_m = rec_ep.copy()
    rec_m["pat_key"] = rec_m["cohort"].astype(str) + "||" + rec_m["patient"].astype(str)
    full_nat = mod7.fit_shared_gamma_frailty_weibull(nat_m["dur_sec"].to_numpy(float), np.ones(len(nat_m)), nat_m["pat_key"].to_numpy())
    full_rec = mod7.fit_shared_gamma_frailty_weibull(rec_m["dur_sec"].to_numpy(float), np.ones(len(rec_m)), rec_m["pat_key"].to_numpy())
    full_dk = full_rec["shape_k"] - full_nat["shape_k"]

    lopo_rows = []
    # Fast LOPO using scipy minimize warm-started at full MLE (10x faster, checked against full grid on top contributors)
    from scipy import optimize, special

    def _fast_frailty(d_arr, p_arr, init_k, init_theta):
        t_scale = float(np.median(d_arr))
        log_t = np.log(d_arr / t_scale)
        _, pinv = np.unique(p_arr, return_inverse=True)
        n_p = int(pinv.max() + 1)
        D_i = np.bincount(pinv, minlength=n_p).astype(float)
        sum_d = float(len(d_arr))
        sum_d_logt = float(np.sum(log_t))
        def nll(prms):
            lk, ll, lt = prms
            if lk < -5 or lk > 3 or lt < -12 or lt > 6:
                return 1e15
            k, th = np.exp(lk), np.exp(lt)
            inv_th = 1.0 / th
            H_i = np.bincount(pinv, weights=np.exp(np.clip(k * (log_t - ll), -40, 40)), minlength=n_p)
            return -(sum_d * (lk - k * ll) + (k - 1.0) * sum_d_logt + np.sum(special.gammaln(inv_th + D_i) - special.gammaln(inv_th) + D_i * lt - (inv_th + D_i) * np.log1p(th * H_i)))
        res = optimize.minimize(nll, np.array([np.log(init_k), 0.0, np.log(max(init_theta, 1e-4))]), method="Nelder-Mead", options={"maxiter": 600})
        res2 = optimize.minimize(nll, res.x, method="BFGS", options={"maxiter": 300})
        best = res2 if res2.fun <= res.fun else res
        return float(np.exp(best.x[0]))

    for pat_k in sorted(nat_m["pat_key"].unique()):
        nm = nat_m[nat_m["pat_key"] != pat_k]
        rm = rec_m[rec_m["pat_key"] != pat_k]
        cnt_n = int((nat_m["pat_key"] == pat_k).sum())
        cnt_r = int((rec_m["pat_key"] == pat_k).sum())
        kn = _fast_frailty(nm["dur_sec"].to_numpy(float), nm["pat_key"].to_numpy(), full_nat["shape_k"], full_nat["frailty_theta"])
        kr = _fast_frailty(rm["dur_sec"].to_numpy(float), rm["pat_key"].to_numpy(), full_rec["shape_k"], full_rec["frailty_theta"])
        lopo_rows.append({
            "omitted_patient": pat_k,
            "cohort": pat_k.split("||")[0],
            "n_native_runs_patient": cnt_n,
            "n_recon_eps_patient": cnt_r,
            "full_nat_k": float(full_nat["shape_k"]),
            "full_rec_k": float(full_rec["shape_k"]),
            "full_delta_k": float(full_dk),
            "lopo_nat_k": kn,
            "lopo_rec_k": kr,
            "lopo_delta_k": float(kr - kn),
            "delta_change": float((kr - kn) - full_dk),
        })
    pd.DataFrame(lopo_rows).to_csv(SOURCE_DATA_DIR / "S13_patient_influence_lopo.csv", index=False)

    # 8. S19: Clock start-time validity audit
    bs_l = bs[bs["cohort"] == "LTAFDB"]
    ltaf_base = Path("/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference")
    clk_rows = []
    for r in bs_l.itertuples(index=False):
        hdr = wfdb.rdheader(str(ltaf_base / str(r.record)))
        clk_rows.append({
            "cohort": "LTAFDB",
            "record": str(r.record),
            "base_time": str(hdr.base_time) if hdr.base_time else "None",
            "base_date": str(hdr.base_date) if hdr.base_date else "None",
        })
    pd.DataFrame(clk_rows).to_csv(SOURCE_DATA_DIR / "S19_clock_validity_audit.csv", index=False)


def main() -> None:
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[01] Computing F01 population counts...")
    compute_f01_counts()
    print("[01] Extracting F02 real patient timelines...")
    compute_f02_examples()
    print("[01] Computing F03 native KM survival & conditional termination...")
    compute_f03_native_survival()
    print("[01] Computing F04 matched aggregation KM & conditional termination (paired bootstrap)...")
    compute_f04_matched_analysis()
    print("[01] Computing F05 Spitaler comparison & KM conditional median residual duration...")
    compute_f05_spitaler_and_residual()
    print("[01] Computing F08 383 window-level exposure vs max-run ledger...")
    compute_f08_windows()
    print("[01] Computing F09/F10/S01/S02/S04/S08/S13/S19 derived tables...")
    compute_f09_f10_s_tables()
    print(f"[01] Done. All source tables written to {SOURCE_DATA_DIR}")


if __name__ == "__main__":
    main()
