"""Collect aggregate matched comparisons from the separate M7 audit runs."""
import argparse
from pathlib import Path

import pandas as pd

TAG = 'ALL_EPISODES_clockB_1h'
PAIRS = {
    ('M0_burden_only', 'M1_burden_plus_density'),
    ('M3_conventional_history', 'M7_conventional_history_plus_density'),
    ('M3_conventional_history', 'M4_history_plus_causal_counts'),
    ('M4_history_plus_causal_counts', 'M5_M4_plus_density'),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audit', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    validation_path = args.output / 'PREDICTION_VALIDATION.csv'
    validation = pd.read_csv(validation_path)
    validation = validation[~((validation.model == 'M7_conventional_history_plus_density') & (validation.prediction_hours == 1))]
    comparisons, additions = [], []
    for directory, endpoint, expected in [('immediate', 'immediate', (670, 206)), ('sustained30', 'sustained30_whole_trajectory', (389, 187))]:
        root = args.audit / 'm7_comparisons' / directory
        metrics = pd.read_csv(root / f'exp4_loco_metrics_{TAG}.csv')
        delta = pd.read_csv(root / f'exp4_loco_bootstrap_deltas_{TAG}.csv')
        pred = pd.read_parquet(root / f'exp4_loco_predictions_{TAG}.parquet')
        assert (len(pred), pred.patient_id.nunique()) == expected
        counts = pred.groupby('cohort').agg(episodes=('patient_id', 'size'), patients=('patient_id', 'nunique'))
        def denominators(scope):
            if scope in ('MACRO', 'POOLED'):
                return expected
            return int(counts.loc[scope, 'episodes']), int(counts.loc[scope, 'patients'])
        for row in metrics[metrics.model == 'M7_conventional_history_plus_density'].to_dict('records'):
            row.update(endpoint_definition=endpoint, prediction_hours=1.0,
                       n_episodes_total=denominators(row['scope'])[0], n_patients_total=denominators(row['scope'])[1],
                       clock_definition='hours after six-minute landmark', source_file=f'audit_v2/m7_comparisons/{directory}/exp4_loco_metrics_{TAG}.csv')
            additions.append(row)
        for row in delta.to_dict('records'):
            if (row['base_model'], row['new_model']) not in PAIRS:
                continue
            episodes, patients = denominators(row['scope'])
            row.update(endpoint_definition=endpoint, n_episodes_total=episodes, n_patients_total=patients)
            comparisons.append(row)
    assert len(additions) == 20 and len(comparisons) == 80
    assert all(row['bootstrap_valid'] == 1000 for row in comparisons)
    pd.concat([validation, pd.DataFrame(additions)], ignore_index=True).to_csv(validation_path, index=False)
    pd.DataFrame(comparisons).to_csv(args.output / 'M7_MATCHED_COMPARISONS.csv', index=False)


if __name__ == '__main__':
    main()
