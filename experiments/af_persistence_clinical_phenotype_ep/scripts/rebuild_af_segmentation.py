"""Preserve rhythm occupancy while applying prospective interruption rules."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from audit_fixed_baseline import baseline, parent

THRESHOLDS = (0, 5, 10, 15, 30, 60, 120)
LANDMARK = 360
HORIZON = 3600
EPS = 1e-6


@dataclass(frozen=True)
class Period:
    runs: tuple
    onset_known: bool
    confirmation: float | None
    observed_end: float

    @property
    def onset(self):
        return self.runs[0][0]

    @property
    def candidate(self):
        return self.runs[-1][1]

    @property
    def calendar_duration(self):
        return self.candidate - self.onset

    @property
    def af_duration(self):
        return sum(end - start for start, end in self.runs)

    @property
    def interruptions(self):
        return tuple(right[0] - left[1] for left, right in zip(self.runs, self.runs[1:]))


def segment(record, threshold):
    """Merge only consecutive AF/nonAF/AF intervals with a confirmed short interruption."""
    rows = list(record[["start_sec", "end_sec", "rhythm"]].itertuples(index=False, name=None))
    periods = []
    i = 0
    while i < len(rows):
        start, end, rhythm = rows[i]
        if rhythm != "AF":
            i += 1
            continue
        onset_known = i > 0 and rows[i - 1][2] == "nonAF" and abs(rows[i - 1][1] - start) <= EPS
        runs = [(start, end)]
        while i + 2 < len(rows):
            gap, after = rows[i + 1], rows[i + 2]
            if (gap[2] != "nonAF" or after[2] != "AF" or abs(gap[0] - end) > EPS
                    or abs(after[0] - gap[1]) > EPS or gap[1] - gap[0] > threshold + EPS):
                break
            runs.append((after[0], after[1]))
            end = after[1]
            i += 2
        confirmation = None
        observed_end = end
        if i + 1 < len(rows):
            gap = rows[i + 1]
            if gap[2] == "nonAF" and abs(gap[0] - end) <= EPS:
                observed_end = gap[1]
                # A recurrence exactly at g would merge. If observation stops
                # exactly there, it cannot exclude such a recurrence.
                if gap[1] > end + threshold + EPS:
                    confirmation = end + threshold
        periods.append(Period(tuple(runs), onset_known, confirmation, observed_end))
        i += 1
    return periods


def history_resolution(period, cutoff):
    if not period.onset_known:
        return None
    horizon = period.onset + LANDMARK + HORIZON
    if period.confirmation is not None and period.confirmation <= cutoff and period.candidate <= horizon:
        return 1 if period.candidate > period.onset + LANDMARK else None
    if any(end > horizon and max(start, horizon) <= cutoff for start, end in period.runs):
        return 0
    return None


def history_metrics(record, periods, onset, window):
    start = onset - window
    af, _, unknown, original, _ = baseline.clip_window_intervals(record, start, onset)
    bridged = []
    for period in periods:
        # A bridge is available only once its following AF run has begun.
        observed_runs = [run for run in period.runs if run[0] < onset]
        if observed_runs:
            left, right = max(start, observed_runs[0][0]), min(onset, observed_runs[-1][1])
            if left < right:
                bridged.append((left - start, right - start))
    out = {}
    for representation, intervals in [("occupancy", original), ("bridged", bridged)]:
        intervals = baseline.merge_intervals(intervals)
        duration = sum(end - begin for begin, end in intervals)
        out[representation] = (duration / window,
                               baseline.exact_density(intervals, window) if 0 < duration < window else np.nan)
    np.testing.assert_allclose(out["occupancy"][0], af / window, rtol=0, atol=1e-9)
    return unknown / window, out


def analyze_records(intervals):
    episodes, counts = [], []
    for (cohort, patient, recording), frame in intervals.groupby(["cohort", "patient", "record"], sort=True):
        record = baseline.collapse_adjacent_intervals(frame)
        patient_id = f"{cohort}:{patient}"
        start = record.start_sec.min()
        for gap in THRESHOLDS:
            periods = segment(record, gap)
            counts.append(dict(cohort=cohort, threshold_sec=gap, periods=len(periods),
                               known_onset=sum(period.onset_known for period in periods),
                               confirmed_termination=sum(period.confirmation is not None for period in periods),
                               censored_before_confirmation=sum(period.confirmation is None for period in periods),
                               constituent_runs=sum(len(period.runs) for period in periods),
                               measured_af_sec=sum(period.af_duration for period in periods),
                               merged_calendar_sec=sum(period.calendar_duration for period in periods),
                               interruption_sec=sum(sum(period.interruptions) for period in periods),
                               longest_interruption_sec=max((max(p.interruptions, default=0) for p in periods), default=0)))
            for index, period in enumerate(periods):
                onset = period.onset
                landmark = onset + LANDMARK
                if not period.onset_known or not any(lo <= landmark < hi for lo, hi in period.runs):
                    continue
                if onset - start < 21600:
                    continue
                prior = periods[:index]
                resolved = [history_resolution(old, onset) for old in prior]
                prev = prior[-1] if prior else None
                previous_confirmed = prev is not None and prev.confirmation is not None and prev.confirmation <= onset
                previous_exact = previous_confirmed and prev.onset_known
                recovery = onset - prev.candidate if previous_confirmed else np.nan
                if previous_confirmed:
                    _, known_nonaf, _, _, _ = baseline.clip_window_intervals(record, prev.candidate, onset)
                    if not np.isclose(known_nonaf, recovery, rtol=0, atol=EPS):
                        recovery = np.nan
                common = dict(cohort=cohort, patient_id=patient_id, record=recording, onset=onset,
                              threshold_sec=gap, known_terminations=sum(value == 1 for value in resolved),
                              known_prior_outcomes=sum(value is not None for value in resolved),
                              previous_exact_min=prev.calendar_duration / 60 if previous_exact else np.nan,
                              previous_lower_bound_min=(prev.af_duration / 60
                                                        if prev and not previous_exact else np.nan),
                              recovery_min=recovery / 60, E=int(period.confirmation is not None),
                              T=(period.candidate if period.confirmation is not None else period.observed_end) - landmark)
                for hours, limit in [(6, 0), (48, 0.05)]:
                    if onset - start < hours * 3600:
                        continue
                    unknown, metrics = history_metrics(record, prior, onset, hours * 3600)
                    if unknown <= limit + 1e-9:
                        for representation, (burden, density) in metrics.items():
                            episodes.append(dict(**common, window_hours=hours, representation=representation,
                                                 burden_10=burden / 0.1, density_10=density / 0.1))
    return pd.DataFrame(episodes), pd.DataFrame(counts)


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    zenodo = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    episodes, counts = analyze_records(pd.concat([holter, zenodo], ignore_index=True))
    keys = ["cohort", "threshold_sec"]
    aggregations = {column: "sum" for column in counts if column not in keys}
    aggregations["longest_interruption_sec"] = "max"
    summary = counts.groupby(keys, as_index=False).agg(aggregations)
    for _, group in summary.groupby("cohort"):
        np.testing.assert_allclose(group.measured_af_sec, group.measured_af_sec.iloc[0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(summary.measured_af_sec + summary.interruption_sec,
                               summary.merged_calendar_sec, rtol=0, atol=1e-5)

    rows = []
    for (gap, hours, representation), data in episodes.groupby(["threshold_sec", "window_hours", "representation"]):
        for restriction, use in [("all", data), ("pure_recovery_ge_30s", data[data.recovery_min >= 0.5])]:
            use = use.assign(log_duration=np.log1p(use.previous_exact_min),
                             log_recovery=np.log1p(use.recovery_min))
            use["duration_recovery"] = use.log_duration * use.log_recovery
            for name, columns in [
                ("density_burden", ["density_10", "burden_10"]),
                ("previous_duration", ["log_duration"]),
                ("recovery", ["log_recovery"]),
                ("duration_and_recovery", ["log_duration", "log_recovery"]),
                ("duration_recovery_interaction", ["log_duration", "log_recovery", "duration_recovery"]),
                ("duration_recovery_adjusted", ["log_duration", "log_recovery", "burden_10", "density_10"]),
            ]:
                matched = use.dropna(subset=columns)
                result = parent.fit_cox(matched, columns, strata_col="cohort", pen=0.01)
                for term in columns:
                    hr, lo, hi, _, _ = parent.ext_term(result[0], term) if result else (np.nan,) * 5
                    rows.append(dict(threshold_sec=gap, window_hours=hours, representation=representation,
                                     recovery_restriction=restriction, model=name, term=term,
                                     episodes=len(matched), patients=matched.patient_id.nunique(),
                                     terminations=int(matched["E"].sum()), hr=hr, lower=lo, upper=hi))
    out = Path(__file__).resolve().parents[1] / "results"
    summary.to_csv(out / "af_segmentation_periods.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "af_segmentation_cox.csv", index=False)


if __name__ == "__main__":
    main()
