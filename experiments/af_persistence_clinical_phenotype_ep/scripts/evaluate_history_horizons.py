"""Evaluate horizon-specific prior-outcome histories using held-out cohorts."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit_horizon_history import HORIZONS, prior_outcomes
from history_depth_comparison import ARMS, baseline, enrich, parent

ROOT = Path(__file__).resolve().parents[1]


def main():
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN/'stage1/rhythm_intervals.parquet'),
        pd.read_parquet(baseline.FROZEN/'stage2/runs_g0.parquet'))
    zenodo = pd.read_parquet(baseline.ZLOCAL/'rhythm_intervals_gap10s.parquet').assign(cohort='ZENODO')
    source = pd.concat([holter, zenodo], ignore_index=True)
    groups = {key: baseline.extract_full_af_runs(baseline.collapse_adjacent_intervals(group))
              for key, group in source.groupby(['cohort', 'patient', 'record'], sort=True)}
    raw = pd.read_parquet(parent.MULTI_LOCAL/'multiday_multiscale_manifest.parquet')
    data = enrich(raw[raw.is_strict_6h_manifest].reset_index(drop=True), source)
    rows = []
    for horizon in HORIZONS:
        counts = np.array([prior_outcomes(groups[(r.cohort, r.raw_patient, r.record)], r.onset_sec, horizon)
                           for r in data.itertuples()])
        work = data.copy()
        work['f4_n_prior_term_60m'] = counts[:, 0]
        work['f4_n_prior_resolved_60m'] = counts.sum(axis=1)
        work['f4_n_prior_nonterm_60m'] = counts[:, 1]
        fold_results = []
        for cohort in sorted(work.cohort.unique()):
            train = work[work.cohort != cohort].reset_index(drop=True)
            test = work[work.cohort == cohort].reset_index(drop=True)
            _, y, w = parent.corrected_ipcw_B_numpy(test.remaining_sec.clip(lower=1e-3).to_numpy(),
                                                     test.terminated.to_numpy(int), horizon)
            cases = int(((y == 1) & (w > 0)).sum())
            controls = int(((y == 0) & (w > 0)).sum())
            if not cases or not controls:
                rows.append(dict(horizon_sec=horizon, cohort=cohort, episodes=len(test), patients=test.patient_id.nunique(),
                                 cases=cases, controls=controls, status='undefined_auc'))
                continue
            metrics = {}
            for arm in ('T3_resolved_count', 'T4_prior_outcomes'):
                state = parent.fit_model_state('M03_RegDiscreteLogit', train, ARMS[arm], seed=2026,
                                               device='cpu', horizon=horizon)
                predicted, _ = parent.predict_model_state(state, test)
                metrics[arm] = parent.fast_weighted_auroc_and_briers(y, w, predicted)[:2]
            delta = metrics['T4_prior_outcomes'][0]-metrics['T3_resolved_count'][0]
            rows.append(dict(horizon_sec=horizon, cohort=cohort, episodes=len(test), patients=test.patient_id.nunique(),
                             cases=cases, controls=controls, status='exploratory',
                             auroc_t3=metrics['T3_resolved_count'][0], auroc_t4=metrics['T4_prior_outcomes'][0],
                             brier_t3=metrics['T3_resolved_count'][1], brier_t4=metrics['T4_prior_outcomes'][1],
                             delta_auroc=delta))
            fold_results.append(delta)
        rows.append(dict(horizon_sec=horizon, cohort='ALL_MACRO', episodes=len(work),
                         patients=work.patient_id.nunique(), status='exploratory' if len(fold_results)==4 else 'undefined_auc',
                         delta_auroc=np.mean(fold_results) if len(fold_results)==4 else np.nan))
        print(f'Completed horizon {horizon}s', flush=True)
    result = pd.DataFrame(rows)
    expected = pd.read_csv(ROOT/'results/history_depth_contrasts.csv')
    expected = expected[(expected.model == 'M03_RegDiscreteLogit') & (expected.validation == 'LOCO') &
                        (expected.metric == 'auroc')].delta.iloc[0]
    np.testing.assert_allclose(result[(result.horizon_sec == 3600) & (result.cohort == 'ALL_MACRO')].delta_auroc.iloc[0],
                               expected, atol=1e-10)
    result.to_csv(ROOT/'results/history_horizon_loco.csv', index=False)


if __name__ == '__main__':
    main()
