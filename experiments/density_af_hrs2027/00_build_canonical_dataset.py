#!/usr/bin/env python3
"""Experiment 0: Build canonical DENSITY-AF dataset, eligibility ledger, and landmark manifest."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN = REPO_ROOT / "experiments" / "entrench_af" / "results" / "run_20261128T042010Z_cc84d8b0"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "experiments" / "af_density_termination"))
from density_fast import exact_density  # noqa: E402

TOL = 1e-6
HOUR = 3600.0
PRIMARY_LOOKBACK = 6 * HOUR
SUB_WINDOWS = {"30m": 1800.0, "1h": 3600.0, "3h": 10800.0, "6h": 21600.0}
TAUS_SEC = {"5m": 300.0, "15m": 900.0, "30m": 1800.0, "60m": 3600.0, "180m": 10800.0}
LANDMARKS_SEC = [360, 1800, 3600, 7200]


def clip_runs(runs: list[tuple[float, float]], start: float, end: float) -> list[tuple[float, float]]:
    return [(max(start, x), min(end, y)) for x, y in runs if x < end and y > start]


def overlap_sec(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)


def compute_window_stats(
    runs: list[tuple[float, float]],
    unknown: list[tuple[float, float]],
    start: float,
    end: float,
) -> dict:
    dur = end - start
    if start < -TOL or dur <= 0:
        return dict(
            af_sec=np.nan,
            unknown_sec=np.nan,
            burden=np.nan,
            density=np.nan,
            aggregation=np.nan,
            status="incomplete_lookback",
            runs=0,
            longest_sec=0.0,
            longest_share=np.nan,
            median_sec=np.nan,
            gap_median_sec=np.nan,
            recency_sec=np.nan,
            last_af_dur_sec=np.nan,
            last_nonaf_gap_sec=np.nan,
        )
    missing = overlap_sec(unknown, start, end)
    clips = clip_runs(runs, start, end)
    times = np.asarray([b - a for a, b in clips], dtype=float)
    af = float(times.sum()) if len(times) else 0.0
    if missing > TOL:
        status, density = "insufficient_known_rhythm", np.nan
    elif af <= TOL:
        status, density = "zero_af_burden", np.nan
    elif dur - af <= TOL:
        status, density = "continuous_af", np.nan
    else:
        status = "defined"
        density = float(np.clip(exact_density(clips, dur), 0.0, 1.0))

    gaps = [b[0] - a[1] for a, b in zip(clips, clips[1:])]
    burden = af / dur
    longest_sec = float(times.max()) if len(times) else 0.0
    longest_share = (longest_sec / af) if af > TOL else np.nan
    # Aggregation index: (density - burden) / (1 - burden) when burden < 1 and density defined, else NaN
    aggregation = (
        (density - burden) / (1.0 - burden)
        if np.isfinite(density) and (1.0 - burden) > TOL
        else np.nan
    )
    return dict(
        af_sec=af,
        unknown_sec=missing,
        burden=burden,
        density=density,
        aggregation=aggregation,
        status=status,
        runs=len(clips),
        longest_sec=longest_sec,
        longest_share=longest_share,
        median_sec=float(np.median(times)) if len(times) else np.nan,
        gap_median_sec=float(np.median(gaps)) if gaps else np.nan,
        recency_sec=(end - clips[-1][1]) if clips else np.nan,
        last_af_dur_sec=float(clips[-1][1] - clips[-1][0]) if clips else np.nan,
        last_nonaf_gap_sec=(end - clips[-1][1]) if clips else np.nan,
    )


def compute_exp_memory(runs: list[tuple[float, float]], t_ref: float, lookback: float) -> dict:
    """Compute exponentially decaying AF occupancy and transition memory on [t_ref - lookback, t_ref]."""
    win_start = t_ref - lookback
    clips = clip_runs(runs, win_start, t_ref)
    out = {}
    for label, tau in TAUS_SEC.items():
        if not clips:
            out[f"exp_occ_{label}"] = 0.0
            out[f"exp_trans_{label}"] = 0.0
            continue
        norm = 1.0 - math.exp(-lookback / tau)
        occ = 0.0
        trans = 0.0
        for a, b in clips:
            # Integral of (1/tau) * exp(-(t_ref - s)/tau) ds from a to b
            occ += math.exp(-(t_ref - b) / tau) - math.exp(-(t_ref - a) / tau)
            # Transition memory: onsets and offsets inside (win_start, t_ref)
            if a > win_start + TOL:
                trans += math.exp(-(t_ref - a) / tau)
            if b < t_ref - TOL:
                trans += math.exp(-(t_ref - b) / tau)
        out[f"exp_occ_{label}"] = float(occ / norm) if norm > 0 else 0.0
        out[f"exp_trans_{label}"] = float(trans)
    return out


def main() -> None:
    recordings = pd.read_parquet(FROZEN / "stage1" / "beat_summary.parquet")
    rhythms = pd.read_parquet(FROZEN / "stage1" / "rhythm_intervals.parquet")
    episodes = pd.read_parquet(FROZEN / "stage2" / "runs_g0.parquet")

    # 1. Reconciliation summary
    raw_af_counts = rhythms[rhythms["rhythm"] == "AF"].groupby("cohort").size().to_dict()
    rec_counts = recordings.groupby("cohort").agg(
        recordings=("record", "size"),
        patients=("patient", "nunique"),
        total_hours=("record_dur_sec", lambda x: float(x.sum() / 3600.0)),
    )

    # Map record -> unknown intervals and runs
    unknown_by_rec = {}
    for key, g in rhythms.groupby(["cohort", "record"]):
        g = g.sort_values("start_sec")
        unknown_by_rec[key] = list(
            g.loc[g["rhythm"] == "unknown", ["start_sec", "end_sec"]].itertuples(index=False, name=None)
        )

    runs_by_rec = {}
    for key, g in episodes.groupby(["cohort", "record"]):
        g = g.sort_values("onset_sec")
        runs_by_rec[key] = list(zip(g["onset_sec"].astype(float), g["offset_sec"].astype(float)))

    # 2. Build episode-level table for all known-onset episodes
    ep_rows = []
    for row in episodes.itertuples(index=False):
        if row.boundary_censored_start:
            continue
        key = (row.cohort, row.record)
        patient_uid = f"{row.cohort}:{row.patient}"
        unknown = unknown_by_rec.get(key, [])
        runs = runs_by_rec.get(key, [])
        t_on = float(row.onset_sec)
        t_off = float(row.offset_sec)

        # Primary 6h pre-onset
        w6 = compute_window_stats(runs, unknown, t_on - PRIMARY_LOOKBACK, t_on)
        full_6h = (t_on >= PRIMARY_LOOKBACK - TOL) and (w6["status"] != "incomplete_lookback") and (
            pd.notna(w6["unknown_sec"]) and w6["unknown_sec"] <= TOL
        )

        # Full-record / exact last episode before t_on (even if >6h ago)
        prior_runs = [(a, b) for a, b in runs if b <= t_on + TOL]
        if prior_runs:
            last_a, last_b = prior_runs[-1]
            # Check if any unknown interval lies between last_b and t_on
            gap_unk = overlap_sec(unknown, last_b, t_on)
            exact_last_dur = float(last_b - last_a) if gap_unk <= TOL else np.nan
            exact_last_gap = float(t_on - last_b) if gap_unk <= TOL else np.nan
        else:
            exact_last_dur = np.nan
            exact_last_gap = np.nan

        rec = dict(
            cohort=row.cohort,
            record=row.record,
            patient=patient_uid,
            run_id=row.run_id,
            onset_sec=t_on,
            offset_sec=t_off,
            dur_sec=float(row.dur_sec),
            terminated=not bool(row.boundary_censored_end),
            boundary_censored_end=bool(row.boundary_censored_end),
            terminates_to_confirmed_sinus=bool(row.terminates_to_confirmed_sinus),
            next_rhythm_class=row.next_rhythm_class,
            next_rhythm_native=row.next_rhythm_native,
            termination_type=(
                "right_censored"
                if row.boundary_censored_end
                else ("AF_to_sinus" if row.terminates_to_confirmed_sinus else "AF_to_other_nonAF")
            ),
            full_6h_preonset=bool(full_6h),
            raw_af_intervals_in_cohort=int(raw_af_counts.get(row.cohort, 0)),
            exact_last_af_dur_sec=exact_last_dur,
            exact_last_nonaf_gap_sec=exact_last_gap,
        )

        # Store 6h stats cleanly with no prefix for primary, plus 6h_ prefix
        for k, v in w6.items():
            rec[k] = v
            rec[f"w6h_{k}"] = v

        # Sub-windows (30m, 1h, 3h)
        for label, width in SUB_WINDOWS.items():
            if label == "6h":
                continue
            ws = compute_window_stats(runs, unknown, t_on - width, t_on)
            for k, v in ws.items():
                rec[f"w{label}_{k}"] = v

        # Exponential memory on 6h lookback
        if full_6h:
            rec.update(compute_exp_memory(runs, t_on, PRIMARY_LOOKBACK))
        else:
            for label in TAUS_SEC:
                rec[f"exp_occ_{label}"] = np.nan
                rec[f"exp_trans_{label}"] = np.nan

        # Pre-offset 6h history (for Experiment 3 recurrence analysis)
        if not row.boundary_censored_end and t_off >= PRIMARY_LOOKBACK - TOL:
            wo = compute_window_stats(runs, unknown, t_off - PRIMARY_LOOKBACK, t_off)
            rec["full_6h_preoffset"] = bool(pd.notna(wo["unknown_sec"]) and wo["unknown_sec"] <= TOL)
            rec["preoffset_6h_burden"] = wo["burden"]
            rec["preoffset_6h_density"] = wo["density"]
            rec["preoffset_6h_status"] = wo["status"]
            rec["preoffset_6h_runs"] = wo["runs"]
            rec["preoffset_6h_longest_share"] = wo["longest_share"]
        else:
            rec["full_6h_preoffset"] = False
            rec["preoffset_6h_burden"] = np.nan
            rec["preoffset_6h_density"] = np.nan
            rec["preoffset_6h_status"] = "incomplete_lookback"
            rec["preoffset_6h_runs"] = np.nan
            rec["preoffset_6h_longest_share"] = np.nan

        ep_rows.append(rec)

    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_parquet(OUT_DIR / "density_af_episodes.parquet", index=False)

    # 3. Build Landmark Manifest (6, 30, 60, 120 minutes)
    lm_rows = []
    elig_rows = []
    for lm_sec in LANDMARKS_SEC:
        lm_min = lm_sec // 60
        sub = ep_df[ep_df["full_6h_preonset"] & (ep_df["dur_sec"] > lm_sec)].copy()
        sub["landmark_sec"] = lm_sec
        sub["landmark_min"] = lm_min
        sub["remaining_sec"] = sub["dur_sec"] - lm_sec
        sub["event_60m"] = sub["terminated"] & (sub["remaining_sec"] <= 3600.0)
        sub["time_60m_sec"] = np.minimum(sub["remaining_sec"], 3600.0)
        sub["censored_before_60m"] = (~sub["terminated"]) & (sub["remaining_sec"] < 3600.0)
        sub["event_sinus_60m"] = (
            sub["terminated"] & sub["terminates_to_confirmed_sinus"] & (sub["remaining_sec"] <= 3600.0)
        )
        lm_rows.append(sub)

        for coh in ["ALL", "IRIDIA", "SHDB", "LTAFDB"]:
            csub = sub if coh == "ALL" else sub[sub["cohort"] == coh]
            all_known = ep_df if coh == "ALL" else ep_df[ep_df["cohort"] == coh]
            full6 = all_known[all_known["full_6h_preonset"]]
            elig_rows.append(
                dict(
                    landmark_min=lm_min,
                    landmark_sec=lm_sec,
                    cohort=coh,
                    known_onset_episodes=len(all_known),
                    full_6h_preonset_episodes=len(full6),
                    landmark_eligible_episodes=len(csub),
                    landmark_patients=int(csub["patient"].nunique()),
                    landmark_recordings=int(csub.groupby(["cohort", "record"]).ngroups) if len(csub) else 0,
                    status_defined=int((csub["status"] == "defined").sum()),
                    status_zero_af=int((csub["status"] == "zero_af_burden").sum()),
                    status_continuous_af=int((csub["status"] == "continuous_af").sum()),
                    terminated_overall=int(csub["terminated"].sum()),
                    right_censored_overall=int((~csub["terminated"]).sum()),
                    terminated_within_60m=int(csub["event_60m"].sum()),
                    censored_within_60m=int(csub["censored_before_60m"].sum()),
                    af_to_sinus_within_60m=int(csub["event_sinus_60m"].sum()),
                    af_to_other_within_60m=int((csub["event_60m"] & (~csub["event_sinus_60m"])).sum()),
                )
            )

    lm_df = pd.concat(lm_rows, ignore_index=True)
    lm_df.to_csv(OUT_DIR / "density_af_landmark_manifest.csv", index=False)
    elig_df = pd.DataFrame(elig_rows)
    elig_df.to_csv(OUT_DIR / "density_af_eligibility.csv", index=False)

    print("=== Experiment 0: Canonical Reconciliation & Eligibility ===")
    print("Recordings & Patients by cohort:\n", rec_counts.to_string())
    print("\nRaw AF intervals by cohort:", raw_af_counts)
    print(f"Total harmonized g=0 runs: {len(episodes)}, Known-onset runs: {len(ep_df)}, Full-6h pre-onset: {ep_df['full_6h_preonset'].sum()}")
    print("\nLandmark Eligibility (ALL cohorts):")
    print(elig_df[elig_df["cohort"] == "ALL"].to_string(index=False))
    print("\nCohort breakdown at 6-min landmark:")
    print(elig_df[(elig_df["landmark_min"] == 6) & (elig_df["cohort"] != "ALL")].to_string(index=False))


if __name__ == "__main__":
    main()
