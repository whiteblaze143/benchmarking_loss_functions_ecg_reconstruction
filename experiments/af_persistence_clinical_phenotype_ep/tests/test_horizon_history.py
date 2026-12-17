import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_horizon_history import prior_outcomes


def test_horizon_specific_resolution_and_future_truncation():
    runs = [dict(onset_sec=0, offset_sec=900, pre_rhythm='nonAF', post_rhythm='nonAF'),
            dict(onset_sec=1000, offset_sec=2500, pre_rhythm='nonAF', post_rhythm='unknown'),
            dict(onset_sec=3000, offset_sec=10000, pre_rhythm='nonAF', post_rhythm='nonAF')]
    # At the current landmark (3360), the first terminated within 15 min;
    # the second is known to have persisted beyond 15 min before censoring.
    assert prior_outcomes(runs, 3000, 900) == (1, 1)
    assert prior_outcomes(runs, 3000, 3600) == (1, 0)
    later = [dict(r) for r in runs]
    later[-1]['offset_sec'] = 1_000_000
    assert prior_outcomes(later, 3000, 900) == (1, 1)
