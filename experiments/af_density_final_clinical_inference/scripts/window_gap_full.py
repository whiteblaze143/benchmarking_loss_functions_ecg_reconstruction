"""Complete association sensitivity across all specified coverage/gap/assignment cells."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from common import OUT,counts
from window_audit import COVERAGE, WINDOWS, GAPS, REGIMES, PRIVATE, prepare, cohort_parts, fit_density
import pandas as pd
import numpy as np


def job(task):
    coverage,window=task;raw=source[(source.window_hours==window)&(source.coverage>=coverage-1e-9)];rows=[]
    for gap in GAPS:
        restricted=raw[raw.max_unknown_gap<=gap+1e-9]
        for regime in REGIMES:
            d=prepare(restricted,regime)
            for cohort,z in cohort_parts(d):
                x=z[z.d10.notna()];rows.append(dict(coverage=coverage,gap_cap_sec=gap if np.isfinite(gap) else 'unrestricted',regime=regime,window_hours=window,cohort=cohort,**counts(x),**fit_density(x,['b10','d10'])))
    return rows


if __name__=='__main__':
    source=pd.read_parquet(PRIVATE/'final_window_features.parquet');rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,part in enumerate(pool.map(job,list(product(COVERAGE,WINDOWS)))):
            rows.extend(part)
            if (i+1)%15==0:print('Coverage/gap cells',i+1,'of 75',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'window_missingness_sensitivity.csv',index=False)
