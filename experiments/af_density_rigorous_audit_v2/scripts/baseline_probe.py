"""Run the supplied raw-data loader and baseline episode extraction before modification."""
from collections import Counter
from pathlib import Path
import pandas as pd
from af_audit.loaders import load_all_three_cohorts
from run_real_data_audit import build_episode_table


def main():
    out=Path('outputs/audit_v2');iridia=out/'iridia_real_bundle';shdb=Path('/data/mithunmanivannan/datasets/shdb_af');ltaf=Path('/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference')
    records=load_all_three_cohorts(iridia,shdb,ltaf);print('records by cohort',dict(Counter(r.cohort for r in records)),flush=True)
    rows=[]
    for c in sorted({r.cohort for r in records}):
        group=[r for r in records if r.cohort==c];table=build_episode_table(group,tau_s=0,d_min_s=0,seg_mode='whole_trajectory');table.to_parquet(out/f'baseline_probe_{c}.parquet',index=False)
        print(c,'eligible',len(table),'patients',table.patient_id.nunique(),'defined',int(table.density_defined.sum()),flush=True)
        rows.append(dict(cohort=c,recordings=len(group),patients=len({r.patient_id for r in group}),eligible=len(table),eligible_patients=table.patient_id.nunique(),defined=int(table.density_defined.sum()),defined_patients=table.loc[table.density_defined==1,'patient_id'].nunique(),episodes_with_unknown_history=int((table.unknown_frac_lookback>1e-9).sum())))
    pd.DataFrame(rows).to_csv(out/'baseline_probe_counts.csv',index=False)
if __name__=='__main__':main()
