"""Show the AF density construction for a matched-burden example pair."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

from run_all import FROZEN, HOUR

root = Path(__file__).resolve().parent
tables = root / "tables"
atlas = pd.read_csv(tables / "atlas_sources.csv", dtype={"record": str})
pair = atlas.query("cohort == 'IRIDIA'").iloc[:2]
assert len(pair) == 2 and np.ptp(pair.burden) < .003 and np.ptp(pair.density) > .25
runs = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
fig, (timeline, cumulative, envelope) = plt.subplots(3, 1, figsize=(7, 7))
span_rows, envelope_rows = [], []
for i, (row, color) in enumerate(zip(pair.itertuples(), ["#9e452a", "#154766"]), 1):
    selected = runs[(runs.cohort == row.cohort) & (runs.record == row.record)]
    clips = sorted((max(a,row.start)-row.start,min(b,row.end)-row.start)
                   for a,b in selected[["onset_sec","offset_sec"]].itertuples(index=False,name=None)
                   if a < row.end and b > row.start)
    spans=np.array(clips)
    a,b=spans.T
    total=sum(b-a)
    duration=row.end-row.start
    assert np.isclose(total,row.af_sec)
    timeline.broken_barh(list(zip(a/HOUR,(b-a)/HOUR)),(i-.25,.5),color=color)
    x=np.r_[0,spans.ravel(),duration]
    y=np.r_[0,np.cumsum(np.ravel(np.c_[np.zeros(len(a)),b-a])),total]
    label=f"{i} · {len(a)} runs · burden {row.burden:.1%} · density {row.density:.3f}"
    cumulative.plot(x/HOUR,y/60,color=color,label=label)
    for start,end in clips:
        span_rows.append(dict(example=i,cohort=row.cohort,record=row.record,
                              window_start_sec=row.start,start_sec=start,end_sec=end))
    # Use exact amount breakpoints and retain both sides of each discontinuity.
    prefix=np.r_[0,np.cumsum(b-a)]
    first,last=np.triu_indices(len(a))
    amounts=prefix[last+1]-prefix[first]
    gaps=b[last]-a[first]-amounts
    grid=np.unique(np.r_[0,amounts,total])
    for lo,hi in zip(grid[:-1],grid[1:]):
        gap=gaps[amounts>lo].min()
        p=np.array([lo,hi])/total
        f=(np.array([lo,hi])+gap)/duration
        envelope.plot(p,f,color=color,lw=1.5)
        envelope_rows.append(dict(example=i,p_lower=p[0],p_upper=p[1],f_lower=f[0],f_upper=f[1]))
timeline.set(xlim=(0,6),yticks=[1,2],yticklabels=["Example 1","Example 2"],xlabel="Hours into window")
cumulative.set(xlim=(0,6),xlabel="Hours into window",ylabel="Cumulative AF (min)")
cumulative.legend(frameon=False,fontsize=8)
envelope.plot([0,1],[0,1],color=".55",ls="--",label="Uniform-distribution reference")
envelope.set(xlim=(0,1),ylim=(0,1),xlabel="Fraction of observed AF time, p",
             ylabel="Shortest span / window length")
envelope.legend(frameon=False,fontsize=8)
for ax, label in zip((timeline,cumulative,envelope), "ABC"):
    ax.set_title(label,loc="left",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf","svg","png"):
    fig.savefig(root/"figures"/f"understanding_af_density.{ext}",dpi=450)
pd.DataFrame(span_rows).to_csv(tables/"density_definition_example_runs.csv",index=False)
pd.DataFrame(envelope_rows).to_csv(tables/"density_definition_envelopes.csv",index=False)
