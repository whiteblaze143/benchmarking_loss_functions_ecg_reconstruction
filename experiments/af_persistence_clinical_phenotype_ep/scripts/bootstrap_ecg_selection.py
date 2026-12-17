"""Patient-cluster uncertainty for selection-related outcome composition."""
from pathlib import Path
import numpy as np
import pandas as pd
from replay_predictive_uncertainty import parent

ROOT = Path(__file__).resolve().parents[1]
KEY = ['cohort', 'patient_id', 'record', 'onset_sec']


def main():
    features = pd.read_csv(parent.MULTI_LOCAL/'early_ecg_candidates_private.csv')
    features = features[(features.start_sec == 0) & (features.end_sec == 60)].copy()
    manifest = pd.read_parquet(parent.MULTI_LOCAL/'multiday_multiscale_manifest.parquet')
    manifest = manifest[manifest.is_strict_6h_manifest].copy()
    for frame in (features, manifest):
        frame['record'] = frame.record.astype(str)
    d = features.merge(manifest[KEY + ['terminated', 'remaining_sec']], on=KEY, validate='one_to_one',
                       how='outer', indicator=True)
    assert d['_merge'].eq('both').all()
    d['known'] = ((d.terminated.eq(1) & d.remaining_sec.le(3600)) | d.remaining_sec.ge(3600))
    d['event'] = d.terminated.eq(1) & d.remaining_sec.le(3600)
    d['passes'] = d.status.eq('automatic_candidate')
    rng = np.random.default_rng(2026)
    rows = []
    for cohort, sample in d.groupby('cohort'):
        groups = [g for _, g in sample.groupby('patient_id')]
        def difference(frame):
            known = frame[frame.known]
            means = known.groupby('passes').event.mean()
            return means.get(True, np.nan) - means.get(False, np.nan)
        point = difference(sample)
        draws = []
        for _ in range(2200):
            draw = pd.concat([groups[j] for j in rng.integers(len(groups), size=len(groups))])
            value = difference(draw)
            if np.isfinite(value):
                draws.append(value)
        lo, hi = np.quantile(draws, [.025, .975]) if len(draws) >= 1980 else (np.nan, np.nan)
        rows.append(dict(cohort=cohort, episodes=len(sample), patients=len(groups),
                         known_episodes=int(sample.known.sum()), difference=point,
                         lower=lo, upper=hi, valid=len(draws), invalid=2200-len(draws)))
    pd.DataFrame(rows).to_csv(ROOT/'results/ecg_selection_outcome_contrast.csv', index=False)


if __name__ == '__main__':
    main()
