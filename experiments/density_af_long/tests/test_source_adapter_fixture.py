import importlib.util
from pathlib import Path
import tempfile

import h5py
import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/08_zenodo_v6_adapter.py'
spec = importlib.util.spec_from_file_location('source_adapter', path)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def fixture(path, q=(1, 11, 21, 31), codes=(0, 1, 0)):
    with h5py.File(path, 'w') as f:
        f.attrs['synthetic_fixture'] = 1
        ecg = np.ones((40, 1))
        ecg[15:17] = np.nan
        quality = np.ones((40, 1), dtype=np.uint8)
        quality[25:27] = 0
        f['ECG'] = ecg
        f['QRSindex'] = np.array(q, dtype=float).reshape(-1, 1)
        f['AF_annotation'] = np.array(codes, dtype=float).reshape(-1, 1)
        f['synthetic_quality_valid'] = quality


def test_source_shaped_fixture_conserves_time_and_unknown_reasons(tmp_path):
    p = tmp_path / 'fixture.mat'
    fixture(p)
    spans = adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1,
                                            code_map={0: 'nonaf', 1: 'af'}, max_gap=3)
    assert spans[0][0] == 0 and spans[-1][1] == 4
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert sum(b-a for a, b, _, _ in spans) == pytest.approx(4)
    totals = {r: sum(b-a for a, b, _, why in spans if why == r)
              for r in ('missing_waveform', 'quality_rejection')}
    assert totals == pytest.approx({'missing_waveform': .2, 'quality_rejection': .2})


def test_adapter_locks_real_conversion_and_rejects_unmarked_file(tmp_path):
    with pytest.raises(RuntimeError, match='not qualified'):
        adapter.adapt_real_record('unused')
    p = tmp_path / 'unmarked.mat'
    with h5py.File(p, 'w'):
        pass
    with pytest.raises(ValueError, match='synthetic'):
        adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1, code_map={}, max_gap=3)


def test_duplicate_indices_and_invalid_annotations(tmp_path):
    p = tmp_path / 'fixture.mat'
    fixture(p, q=(1, 11, 11, 31))
    with pytest.raises(ValueError):
        adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1, code_map={0: 'nonaf'}, max_gap=3)
    fixture(p, codes=(0, 7, 0))
    spans = adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1,
                                            code_map={0: 'nonaf'}, max_gap=3)
    assert any(reason == 'invalid_annotation' for _, _, _, reason in spans)


def test_fixture_af_crosses_and_ends_at_landmark(tmp_path):
    p = tmp_path / 'fixture.mat'
    fixture(p, codes=(0, 1, 0))
    spans = adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1,
                                            code_map={0: 'nonaf', 1: 'af'}, max_gap=3)
    # AF covers [1, 2), with a waveform gap at 1.5--1.7 seconds.
    assert any(a <= 1.4 < b and state == 'af' for a, b, state, _ in spans)
    assert any(a <= 2.0 < b and state == 'nonaf' for a, b, state, _ in spans)


def test_unverified_long_gap_remains_unknown(tmp_path):
    p = tmp_path / 'fixture.mat'
    fixture(p, q=(1, 11, 31, 36), codes=(0, 1, 0))
    spans = adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1,
                                            code_map={0: 'nonaf', 1: 'af'}, max_gap=1.5)
    assert any(reason == 'unverified_interbeat_gap' for _, _, _, reason in spans)


def test_nan_gap_across_chunk_boundary_keeps_sample_coordinates(tmp_path):
    p = tmp_path / 'fixture.mat'
    with h5py.File(p, 'w') as f:
        f.attrs['synthetic_fixture'] = 1
        ecg = np.ones((1500, 1))
        ecg[599:602] = np.nan
        f['ECG'] = ecg
        f['QRSindex'] = np.array([1, 501, 1001, 1491]).reshape(-1, 1)
        f['AF_annotation'] = np.zeros((3, 1))
    spans = adapter.adapt_synthetic_fixture(p, sample_rate=10, index_origin=1,
                                            code_map={0: 'nonaf'}, max_gap=100)
    gaps = [(a, b) for a, b, _, why in spans if why == 'missing_waveform']
    assert gaps == [(59.9, 60.0), (60.0, 60.2)]
    assert sum(b-a for a, b, _, _ in spans) == pytest.approx(150.)


def test_historical_fixture_ignores_mutated_future_waveform_flags_and_annotations(tmp_path):
    p = tmp_path / 'fixture.mat'
    fixture(p, q=(1, 11, 21, 31), codes=(0, 1, 0))
    kwargs = dict(sample_rate=10, index_origin=1, code_map={0: 'nonaf', 1: 'af'},
                  max_gap=3, history_samples=25, history_qrs_count=3)
    original = adapter.adapt_synthetic_fixture(p, **kwargs)
    with h5py.File(p, 'r+') as f:
        f['ECG'][25:, 0] = np.nan
        f['synthetic_quality_valid'][25:, 0] = 0
        f['QRSindex'][3:, 0] = 1
        f['AF_annotation'][2:, 0] = np.nan
    assert adapter.adapt_synthetic_fixture(p, **kwargs) == original


@pytest.mark.parametrize('gap_samples,imputed', [(2000, True), (2001, False)])
def test_sample_exact_outer_gap_with_waveform_support(tmp_path, gap_samples, imputed):
    p = tmp_path / 'fixture.mat'
    with h5py.File(p, 'w') as f:
        f.attrs['synthetic_fixture'] = 1
        f['ECG'] = np.ones((5000, 1))
        f['QRSindex'] = np.array([gap_samples + 1, gap_samples + 501, 4001.]).reshape(-1, 1)
        f['AF_annotation'] = np.array([0., 0.]).reshape(-1, 1)
    parts = adapter.adapt_synthetic_fixture(p, sample_rate=1000, index_origin=1,
                                            code_map={0: 'nonaf'}, max_gap=3.)
    with h5py.File(p) as f:
        supported = bool(np.isfinite(f['ECG'][:gap_samples, 0]).all())
    _, filled = adapter._iv.fill_outer_edges_strict(parts, 2., 0., 5., 0., 5., (supported, False))
    assert bool(filled) is imputed
