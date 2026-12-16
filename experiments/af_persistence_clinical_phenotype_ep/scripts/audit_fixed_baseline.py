"""Fixed-baseline eligibility and cutoff-available AF history."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from replay_predictive_uncertainty import parent

baseline = importlib.import_module("02_matched_window_associations_and_baseline")
WINDOWS = (6, 12, 18, 24, 36, 48, 72, 96, 120, 144, 168)
KEY = ["cohort", "patient", "record"]


def history_at_cutoff(runs, cutoff):
    stats = dict(confirmed_completed=0, ended_at_unknown_or_boundary=0, ongoing=0,
                 resolved_termination=0, resolved_nontermination=0, unresolved=0,
                 historical_resolved=0)
    exact, lower = [], []
    for run in runs:
        onset, offset = run["onset_sec"], run["offset_sec"]
        observed = min(offset, cutoff) - onset
        if run["pre_rhythm"] != "nonAF" or observed <= 360:
            continue
        completed = offset <= cutoff
        terminated = completed and run["post_rhythm"] == "nonAF"
        if terminated:
            stats["confirmed_completed"] += 1
            exact.append(observed)
        else:
            stats["ongoing" if not completed else "ended_at_unknown_or_boundary"] += 1
            lower.append(observed)
        if terminated and observed <= 3960:
            stats["resolved_termination"] += 1
        elif observed >= 3960:
            stats["resolved_nontermination"] += 1
        else:
            stats["unresolved"] += 1
        stats["historical_resolved"] += int(completed and (terminated or observed >= 3960))
    stats["mean_exact_duration_sec"] = float(np.mean(exact)) if exact else np.nan
    stats["mean_duration_lower_bound_sec"] = float(np.mean(lower)) if lower else np.nan
    return stats


def future_counts(runs, cutoff):
    known = [run for run in runs if run["pre_rhythm"] == "nonAF" and run["onset_sec"] > cutoff + 1e-6]
    landmarks = [run for run in known if run["dur_sec"] > 360]
    resolved = [run for run in landmarks if run["post_rhythm"] == "nonAF" or run["dur_sec"] >= 3960]
    return dict(known_onsets=len(known), landmarks=len(landmarks), resolved=len(resolved),
                terminations_all_followup=sum(run["post_rhythm"] == "nonAF" for run in landmarks))


def build_record_windows(intervals):
    rows = []
    for key, raw in intervals.groupby(KEY, sort=True):
        record = baseline.collapse_adjacent_intervals(raw)
        start, end = record.start_sec.min(), record.end_sec.max()
        runs = baseline.extract_full_af_runs(record)
        for hours in WINDOWS:
            cutoff = start + hours * 3600
            row = dict(zip(KEY, key), baseline_hours=hours, elapsed=end >= cutoff)
            if row["elapsed"]:
                af, nonaf, unknown, spans, _ = baseline.clip_window_intervals(record, start, cutoff)
                duration = hours * 3600
                density = baseline.exact_density(baseline.merge_intervals(spans), duration) if 0 < af < duration else np.nan
                row.update(unknown_fraction=unknown / duration, baseline_af=af > 0,
                           density_available=np.isfinite(density), followup=end > cutoff,
                           followup_600=end > cutoff + 600, **future_counts(runs, cutoff),
                           **history_at_cutoff(runs, cutoff))
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate(windows):
    rows = []
    for hours, all_records in windows.groupby("baseline_hours"):
        # Include the whole pooled recording universe and the four cohort-specific flows.
        groups = [("ALL", all_records), *all_records.groupby("cohort")]
        for cohort, frame in groups:
            elapsed = frame[frame.elapsed]
            for label, limit in [("strict", 0.0), ("95pct", 0.05), ("97.22pct", 40 / 1440)]:
                coverage = elapsed[elapsed.unknown_fraction <= limit + 1e-9]
                finite_density = coverage[coverage.density_available.astype(bool)]
                for followup in ("followup_600", "followup"):
                    post = finite_density[finite_density[followup].astype(bool)]
                    landmarks = post[post.landmarks > 0]
                    history_delta = landmarks.resolved_nontermination + landmarks.resolved_termination - landmarks.historical_resolved
                    rows.append(dict(
                        cohort=cohort, baseline_hours=hours, coverage=label, post_baseline_rule=followup,
                        all_recordings=len(frame), elapsed_recordings=len(elapsed),
                        coverage_recordings=len(coverage), af_positive_recordings=int(coverage.baseline_af.sum()),
                        density_available_recordings=len(finite_density), post_baseline_recordings=len(post),
                        known_onset_recordings=int((post.known_onsets > 0).sum()),
                        landmark_recordings=len(landmarks),
                        landmark_patients=len(landmarks[["cohort", "patient"]].drop_duplicates()),
                        resolved_outcome_recordings=int((post.resolved > 0).sum()),
                        repeated_landmark_recordings=int((post.landmarks > 1).sum()),
                        repeated_landmark_patients=int(
                            (landmarks.groupby(["cohort", "patient"]).landmarks.sum() > 1).sum()),
                        landmark_episodes=int(post.landmarks.sum()), resolved_outcomes=int(post.resolved.sum()),
                        terminations_all_followup=int(post.terminations_all_followup.sum()),
                        recordings_with_added_resolved_history=int((history_delta > 0).sum()),
                        added_resolved_history=int(history_delta.sum()),
                    ))
    return pd.DataFrame(rows)


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    output = aggregate(build_record_windows(pd.concat([holter, zenodo], ignore_index=True)))
    path = Path(__file__).resolve().parents[1] / "results/fixed_baseline_eligibility.csv"
    output.to_csv(path, index=False)


if __name__ == "__main__":
    main()
