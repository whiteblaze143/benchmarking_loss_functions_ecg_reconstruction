"""Known-truth measurement study with fixed scenarios and negative controls."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from atrial_frequency import measure

NATIVE = 500
RATES = (500, 250, 200, 128, 125)
METHODS = ("median_template", "adaptive_template", "tq_lomb")
SCENARIOS = ("clean", "low_atrial_amplitude", "frequency_modulation", "variable_ventricular",
             "ectopy_and_alignment_error", "wander_motion_noise", "clipped",
             "absent_regular_slow", "absent_regular_fast", "absent_irregular")


def mixture(seed, scenario):
    rng = np.random.default_rng(seed)
    time = np.arange(30 * NATIVE) / NATIVE
    truth = rng.uniform(4.25, 8.75)
    absent = scenario.startswith("absent")
    amplitude = 0.0 if absent else (0.015 if scenario == "low_atrial_amplitude" else 0.06)
    modulation = 0.35 * np.sin(2 * np.pi * time / 15) if scenario == "frequency_modulation" else 0
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(truth + modulation, time.shape)) / NATIVE
    ecg = amplitude * (np.sin(phase) + 0.15 * np.sin(2 * phase + 0.2))
    ecg += rng.normal(0, 0.01, len(time))
    rr_mean = 0.58 if scenario == "absent_regular_fast" else 0.82
    rr_sd = 0.003 if "regular_" in scenario else (0.18 if scenario == "variable_ventricular" else 0.09)
    beats = np.cumsum(np.clip(rng.normal(rr_mean, rr_sd, 100), 0.40, 1.50))
    beats = beats[beats < time[-1] - 0.1]
    for index, beat in enumerate(beats):
        distance = time - beat
        ectopic = scenario == "ectopy_and_alignment_error" and index % 8 == 2
        qrs_scale = rng.uniform(0.7, 1.25) if scenario == "variable_ventricular" else 1.0
        width = 0.03 if ectopic else 0.013
        t_delay = 0.22 + (0.07 * np.sin(index) if scenario == "variable_ventricular" else 0)
        ecg += qrs_scale * ((-0.7 if ectopic else 1.0) * np.exp(-(distance / width)**2 / 2)
                            - 0.2 * np.exp(-((distance + 0.025) / 0.010)**2 / 2))
        ecg += (0.16 if ectopic else 0.26) * np.exp(-((distance - t_delay) / 0.058)**2 / 2)
    if scenario == "wander_motion_noise":
        ecg += 0.20 * np.sin(time * 2 * np.pi * 0.35)
        ecg += 0.18 * rng.normal(size=len(time)) * np.exp(-((time - 13) / 4)**2)
        ecg += 0.025 * np.sin(time * 2 * np.pi * 50)
    if scenario == "clipped":
        ecg = np.clip(ecg, -0.20, 0.35)
    if scenario == "ectopy_and_alignment_error":
        beats += rng.normal(0, 0.012, len(beats))
    return ecg, beats, None if absent else truth


def evaluate():
    rows = []
    for scenario in SCENARIOS:
        for seed in range(120, 144):
            ecg, beats, truth = mixture(seed, scenario)
            for fs in RATES:
                resampled = ecg if fs == NATIVE else resample_poly(ecg, fs, NATIVE)
                peaks = np.rint(beats * fs).astype(int)
                for method in METHODS:
                    try:
                        result = measure(resampled, fs, peaks, method)
                    except ValueError:
                        result = dict(dominant_hz=np.nan, passes_provisional_checks=False)
                    candidate = result["dominant_hz"]
                    rows.append(dict(scenario=scenario, seed=seed, fs=fs, method=method, truth=truth,
                                     signed_error=candidate - truth if truth is not None else np.nan,
                                     **result))
    return pd.DataFrame(rows)


def main():
    trials = evaluate()
    native = trials[trials.fs == NATIVE].set_index(["scenario", "seed", "method"]).dominant_hz
    trials = trials.join(native.rename("native_hz"), on=["scenario", "seed", "method"])
    trials["abs_error"] = trials.signed_error.abs()
    trials["abs_shift_vs_500hz"] = (trials.dominant_hz - trials.native_hz).abs()
    trials["accepted_abs_error"] = trials.abs_error.where(trials.passes_provisional_checks)
    trials["harmonic_selected"] = ((trials.dominant_hz - 2 * trials.truth).abs() <= 0.25)
    trials["accepted_bad"] = trials.passes_provisional_checks & (trials.abs_error > 0.5)
    trials["failed"] = trials.dominant_hz.isna()
    summary = trials.groupby(["scenario", "fs", "method"], as_index=False).agg(
        trials=("seed", "size"), failed=("failed", "sum"), accepted=("passes_provisional_checks", "sum"),
        accepted_bad=("accepted_bad", "sum"), harmonic_selected=("harmonic_selected", "sum"),
        frequency_bias_hz=("signed_error", "mean"), mean_abs_error_hz=("abs_error", "mean"),
        median_abs_error_hz=("abs_error", "median"), accepted_mean_abs_error_hz=("accepted_abs_error", "mean"),
        median_abs_shift_vs_500hz=("abs_shift_vs_500hz", "median"),
        median_qrs_residual_ratio=("qrs_residual_ratio", "median"),
    )
    output = Path(__file__).resolve().parents[1] / "results"
    summary.to_csv(output / "atrial_frequency_simulation.csv", index=False)
    agreement = trials.pivot(index=["scenario", "seed", "fs"], columns="method", values="dominant_hz")
    pairs = []
    for reference, comparison in [("median_template", "adaptive_template"), ("median_template", "tq_lomb"),
                                  ("adaptive_template", "tq_lomb")]:
        difference = (agreement[reference] - agreement[comparison]).abs()
        aggregate = difference.groupby(["scenario", "fs"]).agg(["count", "median", "max"]).reset_index()
        pairs.append(aggregate.assign(reference=reference, comparison=comparison))
    pd.concat(pairs, ignore_index=True).to_csv(output / "atrial_frequency_method_agreement.csv", index=False)


if __name__ == "__main__":
    main()
