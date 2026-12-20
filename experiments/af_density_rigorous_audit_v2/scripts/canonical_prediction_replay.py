"""Reevaluate frozen M17 held-out predictions using the original and corrected weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from af_audit.metrics import compute_ipcw_binary, weighted_auroc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_parquet(args.benchmark / 'canonical_episode_manifest.parquet').reset_index(drop=True)
    predictions = pd.read_parquet(args.benchmark / 'oof_predictions_core.parquet')
    assert len(manifest) == 618 and manifest.patient.nunique() == 201
    models = predictions[(predictions.validation == 'LOCO') & (predictions.model == 'M17_LogisticHazard')]
    rows = []
    for arm in ['A3_ConvHistory', 'A4_ConvHistory_Density', 'A5_ConvHistory_Pers', 'A6_Pers_Density']:
        pred = models[models.arm == arm].sort_values('row_idx')
        assert np.array_equal(pred.row_idx.to_numpy(), np.arange(len(manifest)))
        frame = manifest.assign(prob=np.clip(pred.p_pred.to_numpy(), 1e-4, 1-1e-4))
        for cohort, group in frame.groupby('cohort'):
            t = group.remaining_sec.to_numpy(float)
            e = group.terminated.to_numpy(int)
            p = group.prob.to_numpy(float)
            y, w = compute_ipcw_binary(t, e, 3600.)
            known = w > 0
            legacy_km = KaplanMeierFitter().fit(np.minimum(t, 3600.), event_observed=1-e)
            legacy_w = 1 / np.maximum(.05, legacy_km.predict(np.minimum(t[known], 3600.)).to_numpy())
            rows.append({'arm': arm, 'cohort': cohort, 'episodes': len(group), 'patients': group.patient.nunique(),
                         'legacy_auroc': weighted_auroc(y[known], p[known], legacy_w),
                         'legacy_brier': np.average((y[known]-p[known])**2, weights=legacy_w),
                         'corrected_auroc': weighted_auroc(y, p, w),
                         'corrected_brier': np.sum(w[known]*(y[known]-p[known])**2)/len(group)})
    result = pd.DataFrame(rows)
    macro = result.groupby('arm')[['legacy_auroc','legacy_brier','corrected_auroc','corrected_brier']].mean().reset_index()
    macro['cohort'] = 'MACRO'
    macro['episodes'] = len(manifest)
    macro['patients'] = manifest.patient.nunique()
    pd.concat([result, macro], ignore_index=True).to_csv(args.out, index=False)
    print(macro.to_string(index=False))


if __name__ == '__main__':
    main()
