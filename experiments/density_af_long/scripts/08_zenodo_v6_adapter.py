"""Zenodo v6 adapter qualification. Real-record conversion is intentionally locked.

The AF-label polarity is confirmed as 0=non-AF and 1=AF. This adapter's real-record path
remains locked pending implementation review of interval timing and waveform/quality handling.
The synthetic fixture path tests HDF5 shapes and interval accounting only; its mapping is an
artificial test convention, not a claim about the source.
"""
import importlib.util
from pathlib import Path

import h5py
import numpy as np

_spec = importlib.util.spec_from_file_location('intervals', Path(__file__).with_name('01_build_intervals.py'))
_iv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_iv)


def adapt_real_record(path):
    raise RuntimeError('Real-record conversion is not qualified pending interval-timing and waveform/quality review')


def adapt_synthetic_fixture(path, *, sample_rate, index_origin, code_map, max_gap,
                            history_samples=None, history_qrs_count=None):
    """Convert a source-shaped artificial HDF5 fixture; never call on a real record.

    Fixture labels refer to intervals between consecutive indices. The caller must supply the
    artificial mapping and index origin. ECG and quality arrays are read in chunks; an optional
    synthetic quality mask is only a test fixture, not a claimed field in the real release.
    """
    with h5py.File(path, 'r') as f:
        if f.attrs.get('synthetic_fixture') != 1:
            raise ValueError('Only explicitly marked synthetic fixtures are accepted')
        ecg = f['ECG']
        if ecg.ndim != 2 or ecg.shape[1] != 1:
            raise ValueError('Expected HDF5 column ECG')
        if (history_samples is None) != (history_qrs_count is None):
            raise ValueError('History requires both sample and QRS prefix lengths')
        if history_qrs_count is not None and not 2 <= history_qrs_count <= f['QRSindex'].shape[0]:
            raise ValueError('Invalid historical QRS prefix length')
        n = ecg.shape[0] if history_samples is None else history_samples
        if not 0 < n <= ecg.shape[0]:
            raise ValueError('Invalid historical sample count')
        q = np.asarray(f['QRSindex'][:history_qrs_count, 0])
        codes = np.asarray(f['AF_annotation'][:None if history_qrs_count is None else history_qrs_count - 1, 0])
        if len(codes) != len(q) - 1:
            raise ValueError('Expected one synthetic label per QRS interval')
        times = _iv.sample_indices_to_seconds(q, sample_rate, index_origin)
        end = n / sample_rate
        if len(times) < 2 or times[-1] >= end:
            raise ValueError('QRS indices outside fixture')
        labels = [code_map.get(float(x), 'unknown') for x in codes]
        parts = []
        if times[0] > 0:
            parts.append((0., times[0], 'unknown', 'recording_edge'))
        for left, right, label in zip(times[:-1], times[1:], labels):
            reason = 'invalid_annotation' if label not in ('af', 'nonaf') else None
            if reason is None and right - left > max_gap:
                reason = 'unverified_interbeat_gap'
            parts.append((left, right, label if reason is None else 'unknown', reason))
        parts.append((times[-1], end, 'unknown', 'recording_edge'))

        quality = f.get('synthetic_quality_valid')
        if quality is not None and quality.shape != ecg.shape:
            raise ValueError('Synthetic quality mask must match ECG shape')
        # Chunk scans preserve absolute sample coordinates; do not compress missing time.
        masks = []
        chunk = max(1, int(sample_rate * 60))
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            x = ecg[start:stop, 0]
            bad_wave = ~np.isfinite(x)
            bad_quality = np.zeros(len(x), dtype=bool) if quality is None else ~np.asarray(quality[start:stop, 0], dtype=bool)
            for mask, reason in ((bad_wave, 'missing_waveform'), (bad_quality & ~bad_wave, 'quality_rejection')):
                edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
                masks.extend(((start + a) / sample_rate, (start + b) / sample_rate, reason)
                             for a, b in zip(edges[::2], edges[1::2]))
    # This qualification path is for small fixtures. Production overlay must be benchmarked.
    for left, right, reason in sorted(masks):
        result = []
        for a, b, state, why in parts:
            if b <= left or a >= right:
                result.append((a, b, state, why))
                continue
            if a < left:
                result.append((a, left, state, why))
            result.append((max(a, left), min(b, right), 'unknown', reason))
            if b > right:
                result.append((right, b, state, why))
        parts = result
    return parts
