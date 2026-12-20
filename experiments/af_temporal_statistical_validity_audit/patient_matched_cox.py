"""Compare cohort and patient stratification on the same repeated-episode subset."""
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

manifest = Path('/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_termination_survival_benchmark/results/canonical_episode_manifest.parquet')
out = Path('experiments/af_temporal_statistical_validity_audit/PATIENT_MATCHED_COX.csv')
d = pd.read_parquet(manifest)
d = d[d.w6h_density.notna()].copy()
d = d.groupby('patient').filter(lambda group: len(group) >= 2 and group.terminated.sum() >= 1).copy()
assert len(d) == 405 and d.patient.nunique() == 59
d['density10'] = d.w6h_density * 10
d['burden10'] = d.w6h_burden * 10
d['patient_stratum'] = d.patient
rows = []
for stratification in ('cohort', 'patient_stratum'):
    columns = ['remaining_sec', 'terminated', 'patient', stratification, 'density10', 'burden10']
    model = CoxPHFitter(penalizer=1e-6).fit(d[columns], duration_col='remaining_sec', event_col='terminated', strata=stratification, cluster_col='patient', robust=True)
    result = model.summary.loc['density10']
    rows.append({'stratification': stratification, 'episodes': len(d), 'patients': d.patient.nunique(), 'events': int(d.terminated.sum()), 'hazard_ratio': result['exp(coef)'], 'ci_low': result['exp(coef) lower 95%'], 'ci_high': result['exp(coef) upper 95%']})
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).to_string(index=False))
