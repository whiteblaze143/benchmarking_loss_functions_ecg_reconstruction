"""Create within-burden rate summaries and a real-recording rhythm atlas."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

from run_all import FROZEN

root = Path(__file__).resolve().parent
windows = pd.read_parquet(root/"tables/window.parquet")
runs = pd.read_parquet(FROZEN/"stage2/runs_g0.parquet")
d = windows[(windows.hours==6) & (windows.status=="defined")].copy()
d["burden_band"] = pd.cut(d.burden,[0,.05,.2,.5,.8,.95,1])
d["density_band"] = np.where(d.density>=.99,"At least 0.99","Below 0.99")
rng = np.random.default_rng(271)
rates=[]
for key, g in d.groupby(["cohort","burden_band","density_band"],observed=True):
    pt=g.groupby("patient")[["af_sec","offsets","sinus_offsets"]].sum().to_numpy()
    for j,label in [(1,"annotation_offset"),(2,"documented_sinus")]:
        if label=="documented_sinus" and key[0]=="IRIDIA":
            continue
        af, count = pt.sum(axis=0)[[0,j]]
        lo=hi=np.nan
        if len(pt)>=5:
            draw=pt[rng.integers(len(pt), size=(1000,len(pt)))].sum(axis=1)
            lo,hi=np.quantile(3600*draw[:,j]/draw[:,0],[.025,.975])
        rates.append((*key,label,len(pt),len(g),af/3600,int(count),count*3600/af,lo,hi))
pd.DataFrame(rates, columns=["cohort","burden_band","density_band","endpoint","patients",
  "windows","af_hours","events","per_af_hour","bootstrap_lo","bootstrap_hi"]).to_csv(
  root/"tables/density_rates_by_burden.csv",index=False)

# Choose unique patients at each density extreme within prespecified burden bands.
atlas=[]
used=set()
cohort_counts = {}
for (cohort,band), g in d.groupby(["cohort","burden_band"],observed=True):
    if cohort_counts.get(cohort, 0) >= 4 or len(g)<4 or g.density.max()-g.density.min()<.05:
        continue
    for ascending in (True,False):
        for _, row in g.sort_values(["density","record","start"], ascending=[ascending,True,True]).iterrows():
            if row.patient not in used:
                atlas.append(row)
                used.add(row.patient)
                cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1
                break
    if len(atlas)>=12:
        break
atlas=pd.DataFrame(atlas)
atlas.to_csv(root/"tables/atlas_sources.csv",index=False)
fig,axes=plt.subplots(len(atlas),1,figsize=(8, .55*len(atlas)+.75),sharex=True)

for i,(ax,row) in enumerate(zip(np.atleast_1d(axes),atlas.itertuples()),1):
    rr=runs[(runs.cohort==row.cohort)&(runs.record==row.record)]
    ax.broken_barh([(0,6)],(0,.6),color="#e6e9ed",linewidth=0)
    for x in rr.itertuples():
        a,b=max(x.onset_sec,row.start),min(x.offset_sec,row.end)
        if b>a:
            ax.broken_barh([((a-row.start)/3600,(b-a)/3600)],(0,.6),
                         color="#163d60",linewidth=0)
    ax.set_title(f"{i}. {row.cohort}   Burden {row.burden:.2%}   Density {row.density:.3f}   "
                 f"{row.runs} runs   Longest {row.longest_sec/60:.1f} min",loc="left",fontsize=9)
    ax.set(yticks=[],ylim=(0,.7),xlim=(0,6))
    ax.spines[:].set_visible(False)
axes[-1].set_xlabel("Hours in window (navy = harmonized AF)")
fig.tight_layout()
for ext in ("pdf","svg","png"):
    fig.savefig(root/"figures"/f"six_hour_rhythm_atlas.{ext}",dpi=600)
