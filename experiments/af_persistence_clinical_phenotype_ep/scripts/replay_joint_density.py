"""Replay joint short and long density coefficients and cluster covariance."""
from pathlib import Path
import numpy as np
import pandas as pd
from clustered_cox import cluster_covariance
from replay_predictive_uncertainty import parent

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_parquet(parent.MULTI_LOCAL / 'multiday_multiscale_manifest.parquet')
    data['T'] = data.remaining_sec.clip(lower=1e-3)
    data['E'] = data.terminated.astype(int)
    frozen = pd.read_csv(Path(parent.RES) / 'matched_window_cox_associations.csv')
    rows, contrasts = [], []
    for hours in (12, 24, 48, 72):
        mask = (data.has_len_6h & data[f'has_len_{hours}h'] &
                (data.unk_frac_6h <= .05 + 1e-9) & (data[f'unk_frac_{hours}h'] <= .05 + 1e-9))
        d = data.loc[mask].dropna(subset=['density_unk_as_nonaf_6h', f'density_unk_as_nonaf_{hours}h']).copy()
        for name, col in [('short_density', 'density_unk_as_nonaf_6h'), ('short_burden', 'burden_full_6h'),
                          ('long_density', f'density_unk_as_nonaf_{hours}h'), ('long_burden', f'burden_full_{hours}h')]:
            d[name] = d[col] / .1
        cols = ['short_density', 'short_burden', 'long_density', 'long_burden']
        model, sample, names = parent.fit_cox(d, cols, strata_col='cohort', pen=.0001)
        beta = model.params_.loc[names].to_numpy()
        bread = model.variance_matrix_.loc[names, names].to_numpy()
        covariance = cluster_covariance(sample[names].to_numpy(), sample['T'].to_numpy(),
                                        sample.E.to_numpy(bool), sample.cohort.to_numpy(),
                                        (sample.cohort + ':' + sample.patient_id.astype(str)).to_numpy(), beta, bread)
        if hours == 48:
            contrast = np.zeros(len(names))
            contrast[names.index('long_density')] = 1
            contrast[names.index('short_density')] = -1
            point = float(contrast @ beta)
            se = float(np.sqrt(contrast @ covariance @ contrast))
            groups = [[group for _, group in cohort.groupby('patient_id')]
                      for _, cohort in sample.groupby('cohort')]
            rng = np.random.default_rng(2026)
            draws = []
            for _ in range(399):
                chosen = [group[j] for group in groups for j in rng.integers(len(group), size=len(group))]
                resample = pd.concat([g.assign(patient_id=f'draw_{i}') for i, g in enumerate(chosen)], ignore_index=True)
                fit = parent.fit_cox(resample, cols, strata_col='cohort', pen=.0001)
                if fit is not None and {'short_density', 'long_density'} <= set(fit[2]):
                    params = fit[0].params_
                    value = params['long_density'] - params['short_density']
                    if np.isfinite(value):
                        draws.append(float(value))
            lo, hi = np.quantile(draws, [.025, .975]) if len(draws) >= 360 else (np.nan, np.nan)
            contrasts.append(dict(long_window_hours=hours, episodes=len(sample), patients=sample.patient_id.nunique(),
                                  difference=point, clustered_se=se, bootstrap_lower=lo, bootstrap_upper=hi,
                                  bootstrap_valid=len(draws), bootstrap_invalid=399-len(draws)))
        for term, window in [('short_density', 6), ('long_density', hours)]:
            index = names.index(term)
            old = frozen[(frozen.coverage_regime == '95pct_ChronoNonAF') &
                         (frozen.comparison == f'Matched_6h_vs_{hours}h') &
                         (frozen.window_evaluated == f'{window}h') &
                         (frozen.model == '6_Joint_Short_and_Long')].iloc[0]
            np.testing.assert_allclose(np.exp(beta[index]), old.hr, atol=1e-10, rtol=0)
            se = np.sqrt(covariance[index, index])
            rows.append(dict(long_window_hours=hours, density_window_hours=window, episodes=len(sample),
                             patients=sample.patient_id.nunique(), events=int(sample.E.sum()), coefficient=beta[index],
                             clustered_se=se, hazard_ratio=np.exp(beta[index]),
                             lower=np.exp(beta[index]-1.96*se), upper=np.exp(beta[index]+1.96*se)))
    pd.DataFrame(rows).to_csv(ROOT/'results/joint_density_clustered.csv', index=False)
    pd.DataFrame(contrasts).to_csv(ROOT/'results/joint_density_difference.csv', index=False)


if __name__ == '__main__':
    main()
