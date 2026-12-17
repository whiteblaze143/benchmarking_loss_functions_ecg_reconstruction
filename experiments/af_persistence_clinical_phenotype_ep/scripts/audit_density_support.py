"""Summarize strict-coverage density saturation and patient concentration."""
from pathlib import Path
import numpy as np
import pandas as pd
from replay_predictive_uncertainty import parent

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / 'multiday_multiscale_manifest.parquet')
    data = data[data.is_strict_6h_manifest]
    rows = []
    for hours in (6, 12, 24, 36, 48, 72, 96, 120, 144, 168):
        column = f'density_strict100_{hours}h'
        sample = data.dropna(subset=[column])
        values = sample[column].to_numpy()
        assert np.all((values >= 0) & (values <= 1 + 1e-9))
        counts = sample.groupby('patient_id').size().sort_values(ascending=False)
        if len(sample):
            if len(counts) < 5:
                rows.append(dict(window_hours=hours, episodes=len(sample), patients=len(counts)))
                continue
            rows.append(dict(window_hours=hours, episodes=len(sample), patients=len(counts),
                             density_median=np.median(values), density_at_least_095=np.mean(values >= .95),
                             density_equal_1=np.mean(np.isclose(values, 1, atol=1e-10, rtol=0)),
                             top_one_episode_share=counts.iloc[:1].sum()/len(sample),
                             top_three_episode_share=counts.iloc[:3].sum()/len(sample)))
    pd.DataFrame(rows).to_csv(ROOT/'results/density_saturation_support.csv', index=False)


if __name__ == '__main__':
    main()
