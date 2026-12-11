"""Synthetic interval operations. Source annotation mapping is not yet verified."""
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "af_density_termination"))
from density_fast import exact_density


def partition_from_beats(times, labels, end, max_gap):
    times = np.asarray(times, dtype=float)
    if len(times) != len(labels) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Beat times must be strictly increasing and align with labels")
    if len(times) < 2 or times[0] < 0 or times[-1] > end:
        raise ValueError("Invalid observation bounds")
    intervals = [(0.0, times[0], "unknown")]
    for left, right, label in zip(times[:-1], times[1:], labels[:-1]):
        state = label if label in ("af", "nonaf") and right - left <= max_gap else "unknown"
        intervals.append((left, right, state))
    intervals.append((times[-1], end, "unknown"))
    return [(a, b, s) for a, b, s in intervals if b > a]


def history_features(intervals, landmark):
    spans = [(max(0., a), min(landmark, b), s) for a, b, s in intervals if a < landmark and b > 0]
    if not spans or spans[0][0] != 0 or spans[-1][1] != landmark:
        raise ValueError("History is not fully represented")
    for left, right in zip(spans, spans[1:]):
        if left[1] != right[0]:
            raise ValueError("History intervals must partition time")
    if any(s == "unknown" for _, _, s in spans):
        return None
    af = []
    for a, b, state in spans:
        if state == "af":
            if af and af[-1][1] == a:
                af[-1] = (af[-1][0], b)
            else:
                af.append((a, b))
        elif state != "nonaf":
            raise ValueError("Unknown state")
    occupied = sum(b-a for a, b in af)
    if occupied == 0 or occupied == landmark:
        return None
    state = spans[-1][2]
    state_start = spans[-1][0]
    for left, right, previous_state in reversed(spans[:-1]):
        if previous_state != state:
            break
        state_start = left
    density = exact_density(af, landmark)
    if not np.isfinite(density) or density < -1e-8 or density > 1 + 1e-8:
        raise ValueError("Density outside its numerical range")
    return {"burden": occupied / landmark, "density": np.clip(density, 0, 1),
            "landmark_af": int(state == "af"), "runs": len(af),
            "longest_af_seconds": max(b-a for a, b in af),
            "state_age_seconds": landmark - state_start}


def landmark_partition(times, labels, landmark, max_gap):
    """Reconstruct history using only beats strictly before the landmark."""
    times = np.asarray(times, dtype=float)
    labels = np.asarray(labels, dtype=object)
    if len(times) != len(labels) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Beat times must be finite, ordered and aligned")
    before = times < landmark
    past_times, past_labels = times[before], labels[before]
    if len(past_times) < 2:
        raise ValueError("Insufficient historical beats")
    result = partition_from_beats(past_times, past_labels, landmark, max_gap)
    age = landmark - past_times[-1]
    if age <= max_gap and past_labels[-1] in ("af", "nonaf"):
        result[-1] = (past_times[-1], landmark, past_labels[-1])
    return result


def fill_outer_edges(intervals, max_edge, edge_supported):
    """Impute only supported outer unknown gaps, returning separate sensitivity data."""
    result = list(intervals)
    if len(edge_supported) != 2:
        raise ValueError("Expected leading and trailing support flags")
    imputed = []
    for index, neighbor, supported in ((0, 1, edge_supported[0]), (-1, -2, edge_supported[1])):
        if len(result) < 2:
            break
        left, right, state = result[index]
        adjacent_state = result[neighbor][2]
        if state == "unknown" and right - left <= max_edge and supported and adjacent_state in ("af", "nonaf"):
            result[index] = (left, right, adjacent_state)
            imputed.append(index)
    return result, imputed


def apply_unknown_intervals(intervals, exclusions):
    """Overlay missing waveform or rejected quality intervals as unknown."""
    previous_end = None
    for left, right, state in intervals:
        if right <= left or (previous_end is not None and left != previous_end):
            raise ValueError("Rhythm intervals must be ordered and contiguous")
        if state not in ("af", "nonaf", "unknown"):
            raise ValueError("Invalid rhythm state")
        previous_end = right
    for left, right in exclusions:
        if not np.isfinite([left, right]).all() or right <= left:
            raise ValueError("Invalid exclusion interval")
    result = []
    for left, right, state in intervals:
        boundaries = {left, right}
        for start, end in exclusions:
            if start < right and end > left:
                boundaries.update((max(left, start), min(right, end)))
        cuts = sorted(boundaries)
        for start, end in zip(cuts, cuts[1:]):
            unknown = any(a < end and b > start for a, b in exclusions)
            result.append((start, end, "unknown" if unknown else state))
    return result


def sample_indices_to_seconds(indices, sample_rate, index_origin):
    """Convert a verified sample index convention without guessing its origin."""
    indices = np.asarray(indices)
    if index_origin not in (0, 1) or sample_rate <= 0 or not np.isfinite(sample_rate):
        raise ValueError("Explicit index origin and positive sample rate required")
    if np.any(indices != np.floor(indices)) or np.any(indices < index_origin):
        raise ValueError("Invalid sample index")
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Sample indices must be strictly increasing")
    return (indices - index_origin) / sample_rate


def window_coverage(intervals, start, stop):
    """Count each known state independently on a fixed calendar window."""
    if stop <= start:
        raise ValueError("Window end must follow start")
    totals = {"af": 0., "nonaf": 0., "unknown": 0.}
    cursor = start
    for left, right, state in intervals:
        if state not in totals or right <= left:
            raise ValueError("Invalid interval")
        a, b = max(start, left), min(stop, right)
        if b <= a:
            continue
        if a != cursor:
            raise ValueError("Intervals do not partition the requested window")
        totals[state] += b-a
        cursor = b
    if cursor != stop:
        raise ValueError("Window extends outside the interval partition")
    if not np.isclose(sum(totals.values()), stop-start, atol=1e-6, rtol=0):
        raise ValueError("Partition duration is not conserved")
    return totals


def outcome_bounds(coverage):
    """Return future burden bounds without assigning a rhythm to unknown time."""
    total = sum(coverage[key] for key in ("af", "nonaf", "unknown"))
    if total <= 0 or any(coverage[key] < 0 for key in ("af", "nonaf", "unknown")):
        raise ValueError("Invalid future coverage")
    return 100 * coverage["af"] / total, 100 * (coverage["af"] + coverage["unknown"]) / total
