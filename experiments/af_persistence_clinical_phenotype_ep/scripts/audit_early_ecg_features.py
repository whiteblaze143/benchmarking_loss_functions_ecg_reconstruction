"""Bounded real-waveform QRS concordance and exploratory atrial features."""
from functools import lru_cache
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np
import pandas as pd
from scipy.signal import welch
import wfdb
from wfdb.processing import xqrs_detect

from atrial_frequency import measure
from audit_waveform_eligibility import build_inventory, quality_status, read_window
from replay_predictive_uncertainty import parent

WINDOWS = [(0, 30), *[(start, start + 60) for start in range(0, 360, 60)]]
LTAFDB_BEATS = set("N L R B A a J S V r F e j n E / f Q ?".split())


@lru_cache(maxsize=16)
def source_beats(cohort, path):
    if cohort == "ZENODO":
        with h5py.File(path) as file:
            # The MAT coordinates are retained separately from detector outputs.
            return np.asarray(file["QRSindex"], dtype=np.int64).ravel() - 1
    extension = "qrs" if cohort == "SHDB" else "atr"
    annotation = wfdb.rdann(str(path), extension)
    if cohort == "LTAFDB":
        return annotation.sample[np.isin(annotation.symbol, list(LTAFDB_BEATS))]
    return annotation.sample


def concordance(reference, candidate, fs):
    """Match distinct QRS samples once, within 60 ms."""
    tolerance = round(0.06 * fs)
    i = j = 0
    errors = []
    while i < len(reference) and j < len(candidate):
        difference = int(candidate[j]) - int(reference[i])
        if abs(difference) <= tolerance:
            errors.append(abs(difference) / fs)
            i, j = i + 1, j + 1
        elif difference > 0:
            i += 1
        else:
            j += 1
    denominator = len(reference) + len(candidate)
    return ((2 * len(errors) / denominator) if denominator else np.nan,
            float(np.median(errors)) if errors else np.nan)


def detect(signal, fs):
    return np.asarray(xqrs_detect(signal, fs=fs, verbose=False), dtype=int)


def quality_descriptors(signal, fs):
    f, power = welch(signal, fs=fs, nperseg=round(4 * fs))
    pos = f > 0
    total = power[pos].sum()
    baseline = power[pos & (f < 0.7)].sum()
    line = power[(abs(f - 50) <= 1) | (abs(f - 60) <= 1)].sum()
    return dict(baseline_power_fraction=baseline / total if total else np.nan,
                line_power_fraction=line / total if total else np.nan,
                flat_difference_fraction=np.mean(np.diff(signal) == 0))


def analyze_window(item, start, signal, reference):
    fs = item.fs
    origin = int(np.ceil(start * fs - 1e-7))
    end = origin + len(signal)
    if reference is None:
        if signal.shape[1] != 2:
            raise ValueError("IRIDIA concordance requires both waveform channels")
        peaks = [detect(signal[:, channel], fs) for channel in range(2)]
        qrs_kind = "cross_lead_detectors"
    else:
        left, right = np.searchsorted(reference, [origin, end])
        primary = reference[left:right] - origin
        detector_signal = signal[:, 0] / 1000 if item.units == "uV" else signal[:, 0]
        peaks = [primary, detect(detector_signal, fs)]
        qrs_kind = "released_qrs_vs_window_detector"
    f1, timing = concordance(*peaks, fs)
    if len(peaks[0]) >= 2:
        rr = np.diff(peaks[0]) / fs
        rate = 60 / np.median(rr)
        rr_cv = np.std(rr) / np.mean(rr)
    else:
        rate = rr_cv = np.nan
    common = dict(qrs_agreement=f1, qrs_timing_median_sec=timing, qrs_kind=qrs_kind,
                  primary_beats=len(peaks[0]), comparison_beats=len(peaks[1]),
                  ventricular_rate_bpm=rate, rr_cv=rr_cv, **quality_descriptors(signal[:, 0], fs))
    if len(peaks[0]) < 10 or not np.isfinite(f1) or f1 < 0.90 or timing > 0.025:
        return dict(**common, status="qrs_disagreement")
    channel_results = []
    for channel in range(signal.shape[1]):
        qrs = peaks[channel] if reference is None else peaks[0]
        try:
            median = measure(signal[:, channel], fs, qrs, "median_template")
            adaptive = measure(signal[:, channel], fs, qrs, "adaptive_template")
        except ValueError:
            continue
        delta = abs(median["dominant_hz"] - adaptive["dominant_hz"])
        channel_results.append((channel, median, adaptive, delta))
    if not channel_results:
        return dict(**common, status="candidate_measurement_failed")
    channel, median, adaptive, difference = channel_results[0]
    cross_difference = (abs(channel_results[0][1]["dominant_hz"] - channel_results[1][1]["dominant_hz"])
                        if len(channel_results) == 2 else np.nan)
    accepted = (channel == 0 and median["passes_provisional_checks"] and adaptive["passes_provisional_checks"]
                and difference <= 0.25)
    if signal.shape[1] == 2:
        accepted = (accepted and len(channel_results) == 2 and cross_difference <= 0.5
                    and all(r[1]["passes_provisional_checks"] and r[2]["passes_provisional_checks"]
                            and r[3] <= 0.25 for r in channel_results))
    return dict(**common, status="automatic_candidate" if accepted else "spectral_disagreement_or_quality",
                median_candidate_hz=median["dominant_hz"], adaptive_candidate_hz=adaptive["dominant_hz"],
                template_difference_hz=difference, cross_channel_difference_hz=cross_difference,
                peak_to_background=median["peak_to_background"], spectral_entropy=median["spectral_entropy"],
                concentration=median["concentration"], half_power_width_hz=median["half_power_width_hz"],
                harmonic_ratio=median["harmonic_ratio"],
                ventricular_harmonic_distance_hz=median["ventricular_harmonic_distance_hz"],
                clipping_fraction=median["clipping_fraction"], qrs_residual_ratio=median["qrs_residual_ratio"])


def summarize(rows):
    keys = ["cohort", "start_sec", "end_sec", "status"]
    summary = rows.groupby(keys, as_index=False).agg(
        episodes=("patient_id", "size"), patients=("patient_id", "nunique"),
        terminations_60min=("termination_60min", "sum"),
        median_qrs_agreement=("qrs_agreement", "median"),
        median_qrs_timing_sec=("qrs_timing_median_sec", "median"),
        median_ventricular_rate_bpm=("ventricular_rate_bpm", "median"),
        median_template_difference_hz=("template_difference_hz", "median"),
        median_cross_channel_difference_hz=("cross_channel_difference_hz", "median"),
    )
    metrics = {"median_qrs_agreement": "qrs_agreement", "median_qrs_timing_sec": "qrs_timing_median_sec",
               "median_ventricular_rate_bpm": "ventricular_rate_bpm",
               "median_template_difference_hz": "template_difference_hz",
               "median_cross_channel_difference_hz": "cross_channel_difference_hz"}
    for output, source in metrics.items():
        count = (rows.dropna(subset=[source]).groupby(keys).patient_id.nunique()
                 .rename(output + "_patients").reset_index())
        summary = summary.merge(count, on=keys, how="left", validate="one_to_one")
        summary[output + "_patients"] = summary[output + "_patients"].fillna(0).astype(int)
        summary.loc[summary[output + "_patients"] < 5, output] = np.nan
    return summary


def main():
    inventory = build_inventory()
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = manifest[manifest.is_strict_6h_manifest].sort_values(["cohort", "record", "onset_sec"])
    rows = []
    for cohort, cohort_data in data.groupby("cohort"):
        for row in cohort_data.itertuples():
            width = 2 if cohort == "LTAFDB" else 3
            record = str(row.record) if cohort == "IRIDIA" else str(row.record).zfill(width)
            item = inventory[cohort, record]
            reference = None if cohort == "IRIDIA" else source_beats(cohort, item.parts[0])
            status, prefix = read_window(item, row.onset_sec, row.onset_sec + 360)
            origin = int(np.ceil(row.onset_sec * item.fs - 1e-7))
            for a, b in WINDOWS:
                start, end = row.onset_sec + a, row.onset_sec + b
                if prefix is None:
                    status, signal = read_window(item, start, end)
                else:
                    left, right = (int(np.ceil(t * item.fs - 1e-7)) - origin for t in (start, end))
                    status, signal = "loaded", prefix[left:right]
                if signal is not None and quality_status(signal) == "finite_nonflat":
                    measurement = analyze_window(item, start, signal, reference)
                else:
                    measurement = dict(status=status if signal is None else quality_status(signal))
                rows.append(dict(cohort=cohort, patient_id=row.patient_id, record=record, onset_sec=row.onset_sec,
                                 start_sec=a, end_sec=b,
                                 termination_60min=bool(row.terminated and row.remaining_sec <= 3600),
                                 **measurement))
        print(f"Verified bounded QRS and ECG features for {cohort}", flush=True)
    features = pd.DataFrame(rows)
    output = Path(__file__).resolve().parents[1] / "results"
    summarize(features).to_csv(output / "early_ecg_candidate_support.csv", index=False)
    destination = parent.MULTI_LOCAL / "early_ecg_candidates_private.csv"
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as handle:
        features.to_csv(handle, index=False)
    os.replace(handle.name, destination)


if __name__ == "__main__":
    main()
