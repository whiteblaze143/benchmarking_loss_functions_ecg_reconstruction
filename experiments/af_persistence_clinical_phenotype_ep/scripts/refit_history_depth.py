"""Patient-cluster refit bootstrap for the held-out-cohort history contrast."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from history_depth_comparison import ARMS, baseline, enrich, parent, score
from refit_loco_bootstrap import sample_patients

ROOT = Path(__file__).resolve().parents[1]


def paired(data, model):
    predictions = [parent.eval_cv_predictions(data, model, ARMS[arm], 'LOCO')
                   for arm in ('T3_resolved_count', 'T4_prior_outcomes')]
    return score(data, predictions[1], 'LOCO') - score(data, predictions[0], 'LOCO')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['M03_RegDiscreteLogit', 'M17_LogisticHazard'], default='M03_RegDiscreteLogit')
    args = parser.parse_args()
    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN/'stage1/rhythm_intervals.parquet'),
        pd.read_parquet(baseline.FROZEN/'stage2/runs_g0.parquet'))
    zenodo = pd.read_parquet(baseline.ZLOCAL/'rhythm_intervals_gap10s.parquet').assign(cohort='ZENODO')
    raw = pd.read_parquet(parent.MULTI_LOCAL/'multiday_multiscale_manifest.parquet')
    data = enrich(raw[raw.is_strict_6h_manifest].reset_index(drop=True), pd.concat([holter, zenodo], ignore_index=True))
    point = paired(data, args.model)
    previous = pd.read_csv(ROOT/'results/history_depth_contrasts.csv')
    previous = previous[(previous.model == args.model) & (previous.validation == 'LOCO') &
                        (previous.metric == 'auroc')].delta.iloc[0]
    np.testing.assert_allclose(point, previous, atol=1e-12)
    rng = np.random.default_rng(2026)
    values, failures = [], 0
    for i in range(399):
        try:
            value = paired(sample_patients(data, rng).reset_index(drop=True), args.model)
            if np.isfinite(value): values.append(value)
            else: failures += 1
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            failures += 1
        if (i+1) % 25 == 0: print(f'Completed {i+1}/399 draws', flush=True)
    lo, hi = np.quantile(values, [.025, .975]) if len(values) >= 360 else (np.nan, np.nan)
    pd.DataFrame([dict(model=args.model, episodes=len(data), patients=data.patient_id.nunique(),
                       difference=point, lower=lo, upper=hi, valid=len(values), invalid=failures)]).to_csv(
                           ROOT / ('results/history_depth_refit_bootstrap.csv' if args.model.startswith('M03') else 'results/history_depth_refit_bootstrap_m17.csv'), index=False)


if __name__ == '__main__':
    main()
