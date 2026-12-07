"""Compare exact interval density with the discretized author algorithm on atlas windows."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_all import FROZEN

root=Path(__file__).resolve().parent
atlas=pd.read_csv(root/"tables/atlas_sources.csv")
runs=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet")
targets=np.arange(1,1000)/1000
rows=[]
for x in atlas.itertuples():
    subset=runs[(runs.cohort==x.cohort)&(runs.record==x.record)]
    for seconds in (60,10,1):
        edges=np.arange(x.start,x.end+seconds,seconds)
        occupancy=np.zeros(len(edges)-1)
        for a,b in subset[["onset_sec","offset_sec"]].itertuples(index=False,name=None):
            occupancy+=np.maximum(0,np.minimum(edges[1:],b)-np.maximum(edges[:-1],a))
        af=occupancy.sum()
        assert np.isclose(af,x.af_sec)
        # Faithful whole-bin shortest interval on exact fractional occupancy.
        prefix=np.r_[0,np.cumsum(occupancy)/af]
        starts=np.arange(len(occupancy))
        best=[]
        for target in targets:
            ends=np.searchsorted(prefix,prefix[:-1]+target,side="left")
            valid=ends<len(prefix)
            best.append(np.min((ends-starts)[valid])/len(occupancy))
        raw=2*np.sum(abs(np.asarray(best)-targets))*.001/(1-x.burden)
        rows.append(dict(cohort=x.cohort,record=x.record,start=x.start,bin_seconds=seconds,
                         exact=x.density,author_grid_unclipped=raw,
                         author_grid_clipped=min(1,raw),delta_unclipped=raw-x.density))
pd.DataFrame(rows).to_csv(root/"quality_control/author_reference_comparison.csv",index=False)
