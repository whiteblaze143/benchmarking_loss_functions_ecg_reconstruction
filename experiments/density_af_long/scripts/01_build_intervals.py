"""Synthetic interval operations. Confirmed AF_annotation polarity: 0=non-AF, 1=AF."""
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
    for left, right, label, next_label in zip(times[:-1], times[1:], labels[:-1], labels[1:]):
        state = label if label in ("af", "nonaf") and next_label in ("af", "nonaf") and right - left <= max_gap else "unknown"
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
    merged = []
    for left, right in sorted(exclusions):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    result = []
    j = 0
    for left, right, state in intervals:
        while j < len(merged) and merged[j][1] <= left:
            j += 1
        cursor, k = left, j
        while k < len(merged) and merged[k][0] < right:
            start, end = merged[k]
            if cursor < start:
                result.append((cursor, min(start, right), state))
            a, b = max(cursor, start), min(right, end)
            if a < b:
                result.append((a, b, "unknown"))
            cursor = max(cursor, b)
            if end >= right:
                break
            k += 1
        if cursor < right:
            result.append((cursor, right, state))
    return result


def sample_indices_to_seconds(indices, sample_rate, index_origin):
    """Convert a verified sample index convention without guessing its origin."""
    indices = np.asarray(indices)
    if index_origin not in (0, 1) or sample_rate <= 0 or not np.isfinite(sample_rate):
        raise ValueError("Explicit index origin and positive sample rate required")
    if np.any(indices != np.floor(indices)) or np.any(indices < index_origin):
        raise ValueError("Invalid sample index")
    if not strictly_increasing_signed(indices):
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


# ---------------------------------------------------------------------------
# Stage A corrections (Amendment 1). Intervals carry an explicit unknown reason:
# (start, end, state, reason) with reason None for known states.
# ---------------------------------------------------------------------------
UNKNOWN_REASONS = ("recording_edge", "missing_waveform", "quality_rejection",
                   "invalid_annotation", "unverified_interbeat_gap", "out_of_record")


def strictly_increasing_signed(indices):
    """Monotonicity on a signed representation (unsigned diffs would wrap around)."""
    arr = np.asarray(indices)
    if arr.dtype.kind == "u" and np.any(arr > np.iinfo(np.int64).max):
        raise ValueError("Unsigned index exceeds signed range")
    if arr.dtype.kind in "ui":
        arr = arr.astype(np.int64)
    elif arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            return False
    else:
        raise TypeError("Indices must be numeric")
    return bool(np.all(np.diff(arr) > 0))


def check_record_integrity(times, labels, record_end):
    """Whole-record integrity. Separate from historical predictor construction on purpose."""
    times = np.asarray(times)
    if len(times) != len(labels):
        raise ValueError("Beat/label count mismatch")
    if not strictly_increasing_signed(times):
        raise ValueError("Beat times must be finite and strictly increasing")
    if len(times) and (times[0] < 0 or times[-1] > record_end):
        raise ValueError("Beats outside recording extent")
    return True


def partition_with_reasons(times, labels, window_end, max_gap, record_end, valid_labels=("af", "nonaf")):
    """Reconstruct an interval partition on [0, window_end) from beats; no whole-record validation.

    A beat interval [q_j, q_{j+1}) takes the label attached to q_j (provisional convention, to be
    set by the source-verified adapter) only if q_j's label is valid and the gap <= max_gap.
    Time before the first beat is 'recording_edge' unknown only when it touches the true recording
    start (t=0); time after the last beat up to window_end is unknown with reason 'recording_edge'
    only if window_end == record_end, otherwise 'out_of_record' when beyond record_end.
    """
    times = np.asarray(times, dtype=float)
    out = []
    if len(times) == 0:
        if record_end < window_end:
            return [(0.0, record_end, "unknown", "recording_edge"),
                    (record_end, window_end, "unknown", "out_of_record")]
        return [(0.0, window_end, "unknown", "recording_edge")]
    if times[0] > 0:
        out.append((0.0, min(times[0], window_end, record_end), "unknown", "recording_edge"))
    if times[0] >= min(window_end, record_end):
        if record_end < window_end:
            out.append((record_end, window_end, "unknown", "out_of_record"))
        return [seg for seg in out if seg[1] > seg[0]]
    for left, right, label, next_label in zip(times[:-1], times[1:], labels[:-1], labels[1:]):
        if left >= min(window_end, record_end):
            break
        right = min(right, window_end, record_end)
        if label not in valid_labels or next_label not in valid_labels:
            out.append((left, right, "unknown", "invalid_annotation"))
        elif right - left > max_gap:
            out.append((left, right, "unknown", "unverified_interbeat_gap"))
        else:
            out.append((left, right, label, None))
    last = min(times[-1], window_end, record_end)
    observed_end = min(window_end, record_end)
    if last < observed_end:
        reason = "recording_edge" if observed_end == record_end else "unverified_interbeat_gap"
        out.append((last, observed_end, "unknown", reason))
    if record_end < window_end:
        out.append((record_end, window_end, "unknown", "out_of_record"))
    return [seg for seg in out if seg[1] > seg[0]]


def history_partition_from_beats(times, labels, landmark, max_gap, record_end, *, history_count):
    """Use a previously fixed historical prefix; never inspect or validate its future suffix.

    The caller must establish history_count from a validated, timestamped source before mutation
    testing and must not infer it by searching an altered future suffix.
    """
    if history_count < 0 or history_count > min(len(times), len(labels)):
        raise ValueError("Invalid historical prefix length")
    past_t = np.asarray(times[:history_count])
    past_l = np.asarray(labels[:history_count], dtype=object)
    if np.any(past_t >= landmark):
        raise ValueError("Historical prefix includes a landmark or future beat")
    check_record_integrity(past_t, past_l, landmark)
    return partition_with_reasons(past_t.astype(float), past_l, landmark, max_gap, record_end)


def fill_outer_edges_strict(intervals, max_edge, recording_start, recording_end, window_start, window_end, edge_supported):
    """Boundary-tolerant sensitivity: fill only 'recording_edge' unknowns that touch the ACTUAL
    recording boundary (not a window/landmark boundary), are <= max_edge, and have a known neighbour.
    Returns (filled_intervals, imputed_indices). Internal gaps, quality and annotation failures are never filled."""
    result = list(intervals)
    imputed = []
    if len(result) < 2:
        return result, imputed
    a, b, s, r = result[0]
    if edge_supported[0] and s == "unknown" and r == "recording_edge" and a == recording_start == window_start \
            and b - a <= max_edge and result[1][2] in ("af", "nonaf"):
        result[0] = (a, b, result[1][2], "imputed_edge")
        imputed.append(0)
    a, b, s, r = result[-1]
    if edge_supported[1] and s == "unknown" and r == "recording_edge" and b == recording_end == window_end \
            and b - a <= max_edge and result[-2][2] in ("af", "nonaf"):
        result[-1] = (a, b, result[-2][2], "imputed_edge")
        imputed.append(len(result) - 1)
    return result, imputed


def history_exclusion_reason(intervals4, landmark):
    """Distinct exclusion reasons for the history window; None means eligible/defined density."""
    spans = [(max(0., a), min(landmark, b), s, r) for a, b, s, r in intervals4 if a < landmark and b > 0]
    if not spans or spans[0][0] != 0 or spans[-1][1] != landmark or any(
        right[0] != left[1] for left, right in zip(spans, spans[1:])
    ):
        return "unknown_history"
    if any(s == "unknown" for _, _, s, _ in spans):
        return "unknown_history"
    af = sum(b - a for a, b, s, _ in spans if s == "af")
    if af == 0:
        return "zero_af"
    if af == landmark:
        return "continuous_af"
    return None
