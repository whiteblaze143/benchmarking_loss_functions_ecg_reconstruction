"""Reconstruct prior resolved episode outcomes for each requested horizon."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit_fixed_baseline import baseline
from replay_predictive_uncertainty import parent

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (300, 900, 1800, 3600, 7200, 14400, 21600, 43200, 86400)


def prior_outcomes(runs, current_onset, horizon):
    cutoff = current_onset + 360
    positive = negative = 0
    for run in runs:
        if run['onset_sec'] >= current_onset or run['pre_rhythm'] != 'nonAF':
            continue
        observed = min(run['offset_sec'], cutoff) - run['onset_sec']
        if observed <= 360:
            continue
        terminated = run['offset_sec'] <= cutoff and run['post_rhythm'] == 'nonAF'
        if terminated and observed <= 360 + horizon:
            positive += 1
        elif observed >= 360 + horizon:
            negative += 1
    return positive, negative


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN/'stage1/rhythm_intervals.parquet'),
        pd.read_parquet(baseline.FROZEN/'stage2/runs_g0.parquet'))
    zenodo = pd.read_parquet(baseline.ZLOCAL/'rhythm_intervals_gap10s.parquet').assign(cohort='ZENODO')
    source = pd.concat([holter, zenodo], ignore_index=True)
    groups = {key: baseline.extract_full_af_runs(baseline.collapse_adjacent_intervals(group))
              for key, group in source.groupby(['cohort', 'patient', 'record'], sort=True)}
    data = pd.read_parquet(parent.MULTI_LOCAL/'multiday_multiscale_manifest.parquet')
    data = data[data.is_strict_6h_manifest].copy()
    rows, parity = [], []
    for horizon in HORIZONS:
        counts = np.array([prior_outcomes(groups[(r.cohort, r.raw_patient, r.record)], r.onset_sec, horizon)
                           for r in data.itertuples()])
        data['prior_term'], data['prior_persist'] = counts[:, 0], counts[:, 1]
        if horizon == 3600:
            for cohort, sample in [('ALL', data), *data.groupby('cohort')]:
                for reconstructed, frozen in [('prior_term', 'f4_n_prior_term_60m'),
                                               ('prior_persist', 'f4_n_prior_nonterm_60m')]:
                    difference = sample[reconstructed] - sample[frozen]
                    parity.append(dict(cohort=cohort, field=reconstructed, episodes=len(sample),
                                       equal=int(difference.eq(0).sum()), increased=int(difference.gt(0).sum()),
                                       decreased=int(difference.lt(0).sum()), total_difference=int(difference.sum())))
        for cohort, sample in [('ALL', data), *data.groupby('cohort')]:
            resolved = sample.prior_term + sample.prior_persist
            rows.append(dict(cohort=cohort, horizon_sec=horizon, episodes=len(sample),
                             patients=sample.patient_id.nunique(), episodes_with_resolved=int((resolved > 0).sum()),
                             patients_with_resolved=sample.loc[resolved > 0, 'patient_id'].nunique(),
                             resolved_termination_total=int(sample.prior_term.sum()),
                             resolved_persistence_total=int(sample.prior_persist.sum())))
    pd.DataFrame(rows).to_csv(ROOT/'results/prior_outcome_horizon_support.csv', index=False)
    pd.DataFrame(parity).to_csv(ROOT/'results/prior_horizon_60m_manifest_parity.csv', index=False)


if __name__ == '__main__':
    main()
