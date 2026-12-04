"""Build uninterrupted, single-lead runs on the master sample clock."""

import numpy as np


def continuous_ecg(segments, fs):
    """Yield (start seconds, lead, signal) from ordered segment tuples."""
    chunks = []
    start = end = None
    lead = None
    for start_sec, end_sec, channel, signal, segment_fs in segments:
        first = round(start_sec * fs)
        stop = round(end_sec * fs)
        if segment_fs != fs or len(signal) != stop - first:
            raise ValueError(f"ECG sample count or rate disagrees with master at {start_sec}s")
        finite = np.isfinite(signal)
        edges = np.flatnonzero(np.diff(np.r_[False, finite, False]))
        for lo, hi in edges.reshape(-1, 2):
            if first + lo != end or channel != lead:
                if chunks:
                    yield start / fs, lead, np.concatenate(chunks)
                chunks = []
                start, lead = first + lo, channel
            chunks.append(signal[lo:hi])
            end = first + hi
    if chunks:
        yield start / fs, lead, np.concatenate(chunks)


def verify_signal_lengths(header, directory):
    """Check exact byte length for the formats used by the pilot archive."""
    from pathlib import Path

    bytes_per_sample = {"16": 2, "80": 1}
    for filename in set(header.file_name):
        indices = [i for i, name in enumerate(header.file_name) if name == filename]
        widths = {bytes_per_sample[header.fmt[i]] for i in indices}
        offsets = {header.byte_offset[i] or 0 for i in indices}
        if len(widths) != 1 or len(offsets) != 1:
            raise ValueError(f"Inconsistent format or byte offset for {filename}")
        frame_bytes = widths.pop() * sum(header.samps_per_frame[i] or 1 for i in indices)
        expected = offsets.pop() + header.sig_len * frame_bytes
        path = Path(directory) / filename
        if path.stat().st_size != expected:
            raise ValueError(f"{path} does not contain the expected {expected} bytes")
