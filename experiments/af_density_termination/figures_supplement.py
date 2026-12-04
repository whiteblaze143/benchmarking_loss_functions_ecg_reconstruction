"""Render descriptive, eligibility, survival, and model sensitivity figures."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.duration.survfunc import SurvfuncRight
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

root=Path(__file__).resolve().parent
tables=root/"tables"
w=pd.read_parquet(tables/"window.parquet").query("hours==6 and status=='defined'")
cohorts=["IRIDIA","SHDB","LTAFDB"]
colors=dict(zip(cohorts,["#164767","#9e452a","#4a6654"]))
markers=dict(zip(cohorts,["o","s","^"]))
lines=dict(zip(cohorts,["-","--",":"]))


def save(fig,name):
    fig.tight_layout()
    for ext in ("pdf","svg","png"):
        fig.savefig(root/"figures"/f"{name}.{ext}",dpi=450)
    plt.close(fig)


fig,ax=plt.subplots(figsize=(5.6,3.3))
for c,g in w.groupby("cohort"):
    x=np.sort(np.r_[0,g.density.clip(0,1)])
    ax.step(x,np.arange(len(x))/len(g),where="post",label=f"{c} ({len(g)} windows)",color=colors[c],ls=lines[c])
ax.set(xlabel="AF density",ylabel="Cumulative fraction of windows",xlim=(0,1.005),ylim=(0,1.03))
ax.legend(frameon=False)
save(fig,"density_distributions")

fig,axes=plt.subplots(2,2,figsize=(8,5.4),sharex=True)
for ax,(col,label) in zip(axes.ravel(),[("longest_share","Longest run / total AF"),
                           ("runs","AF runs intersecting window"),("median_sec","Median run (s)"),
                           ("gap_median_sec","Median gap, multirun only (s)")]):
    for c,g in w.groupby("cohort"):
        ax.scatter(g.density,g[col],s=15,alpha=.45,color=colors[c],marker=markers[c],label=c)
    ax.set(ylabel=label)
    if col!="longest_share":
        ax.set_yscale("log")
axes[0,0].legend(frameon=False,fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("AF density")
save(fig,"density_episode_architecture")

fig,ax=plt.subplots(figsize=(5.6,3.3))
for c,g in w.groupby("cohort"):
    ax.scatter(g.density,3600*g.offsets/g.af_sec,s=15,alpha=.45,color=colors[c],marker=markers[c],label=c)
ax.set(xlabel="AF density",ylabel="Within-window offsets per AF hour",yscale="symlog",ylim=(0,None))
ax.legend(frameon=False)
save(fig,"density_offset_rates")

elig=pd.read_csv(tables/"onset_aligned_eligibility_full.csv").query("cohort=='Pooled' and hours==6").iloc[0]
fields=["known_onset","sufficient_record_length","known_rhythm","defined"]
labels=["Known onset","Six prior hours in record","Known rhythm throughout","Defined prior density"]
fig,ax=plt.subplots(figsize=(6,3.2))
ax.barh(labels,elig[fields].astype(int),color="#164767")
for i,k in enumerate(fields):
    excluded = f"  (−{elig[fields[i-1]]-elig[k]:,})" if i else ""
    ax.text(elig[k]+35,i,f"{elig[k]:,}{excluded}",va="center")
ax.set(xlabel="Index episodes",xlim=(0,4900))
ax.invert_yaxis()
save(fig,"onset_density_eligibility")

onset=pd.read_parquet(tables/"onset.parquet").query("hours==6 and status=='defined'")
fig,axes=plt.subplots(1,3,figsize=(9,3.2),sharex=True,sharey=True)
for c,ax in zip(cohorts,axes):
    g=onset[onset.cohort==c]
    for near,frame in g.groupby(g.density>=.99):
        km=SurvfuncRight(frame.duration/60,frame.terminated.astype(int))
        ax.step(np.r_[0,km.surv_times,frame.duration.max()/60],
                np.r_[1,km.surv_prob,km.surv_prob[-1] if len(km.surv_prob) else 1],
                where="post",ls="--" if near else "-",
                label=f"{'≥0.99' if near else '<0.99'} ({frame.patient.nunique()} patients)")
    ax.set(title=c,xlabel="Minutes since AF onset",xlim=(0,120),ylim=(0,1.02))
    ax.legend(frameon=False,fontsize=7)
axes[0].set_ylabel("Probability AF continues")
save(fig,"onset_density_survival")

land=pd.read_parquet(tables/"landmark.parquet").query("minutes==30 and status=='defined'")
fig,axes=plt.subplots(1,2,figsize=(7,3.3),sharex=True)
for ax,(exposure,g) in zip(axes,land.groupby("exposure")):
    for label,subset,color in [("Terminators",g[g.terminated & (g.remaining<=3600)],"#9e452a"),
                              ("Persisters",g[g.remaining>3600],"#164767")]:
        x=np.sort(np.r_[0,subset.density.clip(0,1)])
        ax.step(x,np.arange(len(x))/len(subset),where="post",label=f"{label} ({len(subset)} episodes)",color=color,ls="--" if label=="Persisters" else "-")
    ax.set(title=exposure.replace("_"," ").capitalize(),xlabel="AF density",xlim=(0,1.005))
    ax.legend(frameon=False,fontsize=8)
axes[0].set_ylabel("Cumulative fraction")
save(fig,"landmark_terminators_and_persisters")

models=pd.read_csv(tables/"onset_rhythm_sensitivity.csv").query("status == 'fit'")
fig,ax=plt.subplots(figsize=(7,3.6))
ax.errorbar(models.hr,np.arange(len(models)),xerr=[models.hr-models.ci_lo,models.ci_hi-models.hr],
            fmt="o",color="#164767",capsize=3)
ax.axvline(1,color=".6",lw=1)
ax.set(yticks=range(len(models)),yticklabels=models.analysis.str.replace("_"," "),
       xlabel="Termination hazard ratio per 0.10 higher density")
ax.invert_yaxis()
save(fig,"onset_rhythm_sensitivity_forest")

paired=pd.read_csv(tables/"density_annotation_sensitivity.csv").dropna(subset=["primary_density","alternative_density"])
fig,ax=plt.subplots(figsize=(5.6,3.3))
for (tier,g),marker in zip(paired.groupby("tier"),["o","^"],strict=True):
    ax.scatter(g.primary_density,g.alternative_density-g.primary_density,s=13,alpha=.5,
               marker=marker,label=f"{tier.replace(chr(95), chr(32))} ({len(g)} pairs)")
ax.axhline(0,color=".6",lw=1)
ax.set(xlabel="Primary density",ylabel="Alternative minus primary density")
ax.legend(frameon=False,fontsize=8)
save(fig,"density_annotation_agreement")
