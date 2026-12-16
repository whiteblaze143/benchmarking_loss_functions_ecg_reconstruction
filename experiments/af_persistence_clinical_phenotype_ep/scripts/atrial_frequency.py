"""Window-local QRST cancellation and candidate atrial frequency diagnostics."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, lombscargle, sosfiltfilt, welch


@dataclass(frozen=True)
class Residual:
    signal: np.ndarray
    qrs_residual_ratio: float
    usable_beats: int


def filter_window(signal, fs):
    """Filter the explicitly supplied window with no access to later samples."""
    return sosfiltfilt(butter(3, [0.7, 25], fs=fs, btype="bandpass", output="sos"), signal)


def subtract_qrst(signal, peaks, fs, adaptive=False):
    """Subtract scaled median beats. Adaptive templates condition on local RR and morphology."""
    before, after = round(0.10 * fs), round(0.42 * fs)
    peaks = np.asarray(peaks, dtype=int)
    positions = np.flatnonzero((peaks >= before) & (peaks + after < len(signal)))
    positions = positions[(positions > 0) & (positions < len(peaks) - 1)]
    if len(positions) < 8:
        raise ValueError("Too few complete QRS complexes for template subtraction")
    offsets = np.arange(-before, after + 1)
    beats = signal[peaks[positions, None] + offsets]
    center = np.abs(offsets) <= round(0.065 * fs)
    # Scale using only the QRS neighborhood, then estimate QRST morphology.
    rms = np.sqrt(np.mean(beats[:, center] ** 2, axis=1))
    if np.any(rms <= np.finfo(float).eps):
        raise ValueError("Flat QRS complex")
    normalized = beats / rms[:, None]
    median = np.median(normalized, axis=0)
    morphology_distance = np.mean((normalized[:, center] - median[center]) ** 2, axis=1)
    clean = morphology_distance <= max(np.median(morphology_distance) * 4, 0.10)
    if clean.sum() < 6:
        raise ValueError("Too few morphology-consistent beats")
    rr = np.diff(peaks) / fs
    reconstruction = np.zeros_like(signal)
    weights = np.zeros_like(signal)
    for j, pos in enumerate(positions):
        if adaptive:
            distance = (np.abs(rr[positions - 1] - rr[pos - 1])
                        + np.abs(rr[positions] - rr[pos])
                        + 0.25 * np.mean((normalized[:, center] - normalized[j, center]) ** 2, axis=1))
            choice = np.flatnonzero(clean & (np.arange(len(positions)) != j))
            nearest = choice[np.argsort(distance[choice], kind="stable")[:10]]
            template = np.median(normalized[nearest], axis=0)
        else:
            template = np.median(normalized[clean], axis=0)
        # Keep subtraction confined to this beat, avoiding template overlap.
        previous, following = peaks[pos - 1], peaks[pos + 1]
        indices = peaks[pos] + offsets
        valid = (indices >= (previous + peaks[pos]) / 2) & (indices < (following + peaks[pos]) / 2)
        taper = np.minimum(1, np.minimum((offsets + before) / max(1, round(0.04 * fs)),
                                        (after - offsets) / max(1, round(0.06 * fs))))
        indices = indices[valid]
        reconstruction[indices] += rms[j] * template[valid] * taper[valid]
        weights[indices] += taper[valid]
    residual = signal - reconstruction / np.maximum(weights, 1)
    core_samples = peaks[positions, None] + offsets[center]
    locked = np.median(residual[core_samples], axis=0)
    original_locked = np.median(signal[core_samples], axis=0)
    ratio = np.sqrt(np.mean(locked**2) / max(np.mean(original_locked**2), np.finfo(float).eps))
    return Residual(residual, float(ratio), len(positions))


def tq_mask(length, peaks, fs):
    mask = np.ones(length, dtype=bool)
    for peak in peaks:
        mask[max(0, peak - round(0.1 * fs)):min(length, peak + round(0.38 * fs))] = False
    return mask


def peak_diagnostics(frequency, power, ventricular_hz, candidate_band=(3.5, 10.0)):
    band = (frequency >= candidate_band[0]) & (frequency <= candidate_band[1])
    f, p = frequency[band], np.maximum(power[band], 0)
    if not len(p) or p.sum() <= np.finfo(float).tiny:
        raise ValueError("No atrial-band power")
    peak = int(np.argmax(p))
    dominant = float(f[peak])
    probabilities = p / p.sum()
    positive = probabilities > 0
    near = np.abs(f - dominant) <= 0.25
    floor = max(float(np.median(p)), np.finfo(float).tiny)
    above = p >= p[peak] / 2
    left, right = peak, peak
    while left > 0 and above[left - 1]:
        left -= 1
    while right + 1 < len(p) and above[right + 1]:
        right += 1
    harmonic = np.abs(frequency - 2 * dominant) <= 0.25
    fundamental = np.abs(frequency - dominant) <= 0.25
    ventricular_multiple = round(dominant / ventricular_hz)
    return dict(
        dominant_hz=dominant, afr_fpm=dominant * 60, afcl_ms=1000 / dominant,
        peak_to_background=float(p[peak] / floor),
        concentration=float(probabilities[near].sum()),
        spectral_entropy=float(-np.sum(probabilities[positive] * np.log(probabilities[positive])) / np.log(len(p))),
        half_power_width_hz=float(f[right] - f[left] + f[1] - f[0]),
        harmonic_ratio=float(power[harmonic].sum() / power[fundamental].sum()),
        ventricular_harmonic_distance_hz=float(abs(dominant - ventricular_multiple * ventricular_hz)),
        peak_at_band_edge=bool(peak in (0, len(p) - 1)),
    )


def measure(signal, fs, peaks, method):
    signal = np.asarray(signal, dtype=float)
    peaks = np.asarray(peaks, dtype=int)
    if (signal.ndim != 1 or len(signal) < 16 * fs or not np.isfinite(signal).all()
            or len(peaks) < 10 or np.any(np.diff(peaks) <= 0)
            or peaks[0] < 0 or peaks[-1] >= len(signal) or np.ptp(signal) == 0):
        raise ValueError("Inadequate ECG samples or QRS positions")
    if method not in {"median_template", "adaptive_template", "tq_lomb"}:
        raise ValueError(f"Unknown estimation method: {method}")
    rr = np.diff(peaks) / fs
    ventricular = 1 / np.median(rr)
    clipping = max(np.mean(signal == np.max(signal)), np.mean(signal == np.min(signal)))
    filtered = filter_window(signal, fs)
    if method == "tq_lomb":
        keep = tq_mask(len(filtered), peaks, fs)
        # Regular decimation before applying the mask retains the original timestamps.
        clock = np.arange(len(filtered))[::max(1, round(fs / 100))]
        indices = clock[keep[clock]]
        if len(indices) < 6 * fs / max(1, round(fs / 100)):
            raise ValueError("Insufficient ventricular-reduced ECG")
        f = np.arange(2.5, 21.01, 0.0625)
        duration = 0.0
        p = lombscargle(indices / fs, filtered[indices], 2 * np.pi * f, floating_mean=True, normalize=True)
        ratio = np.nan
        available = len(indices) / len(clock)
    else:
        result = subtract_qrst(filtered, peaks, fs, adaptive=method == "adaptive_template")
        duration = 8.0
        f, p = welch(result.signal, fs=fs, window="hann", nperseg=round(duration * fs),
                     noverlap=round(duration * fs / 2))
        ratio = result.qrs_residual_ratio
        available = 1.0
    result = peak_diagnostics(f, p, ventricular)
    scale = np.sqrt(np.mean(filtered**2))
    result.update(qrs_residual_ratio=ratio, ventricular_rate_bpm=ventricular * 60,
                  rr_cv=float(np.std(rr) / np.mean(rr)), clipping_fraction=float(clipping),
                  support_fraction=available, detrended_rms=float(scale),
                  frequency_grid_hz=float(f[1] - f[0]), welch_segment_seconds=duration)
    result["passes_provisional_checks"] = bool(
        result["concentration"] >= 0.15 and result["peak_to_background"] >= 6
        and result["ventricular_harmonic_distance_hz"] >= 0.12
        and not result["peak_at_band_edge"] and clipping < 0.01
        and (np.isnan(ratio) or ratio <= 0.35)
    )
    return result
