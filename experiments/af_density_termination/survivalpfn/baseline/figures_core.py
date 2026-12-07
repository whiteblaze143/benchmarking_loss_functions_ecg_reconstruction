"""Render principal descriptive findings and held-out model comparisons."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

root=Path(__file__).resolve().parent
tables=root/"tables"
w=pd.read_parquet(tables/"window.parquet").query("hours==6 and status=='defined'")
models=pd.read_csv(tables/"patient_grouped_validation.csv").query("cohort=='Pooled'")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
fig, axes=plt.subplots(1,3,figsize=(9,3.3),sharex=True,sharey=True)
for ax,(cohort,g) in zip(axes,w.groupby("cohort")):
    for tag,x,color,marker in [("Single run",g[g.runs==1],"#a94b2e","^"),
                        ("Multiple runs",g[g.runs>=2],"#183e5c","o")]:
        ax.scatter(x.burden*100,x.density,s=18,color=color,marker=marker,alpha=.65,label=tag)
    ax.set(title=f"{cohort}  ({len(g)} windows)",xlabel="AF burden (%)",ylim=(0,1.04))
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Charitos AF density")
axes[0].legend(loc="lower left",frameon=False)
fig.tight_layout()
for ext in ("pdf","svg","png"):
    fig.savefig(root/"figures"/f"burden_and_density.{ext}",dpi=600)
plt.close(fig)
x=models[models.delta_auc.notna()].copy()
fig,ax=plt.subplots(figsize=(5.6,2.5))
ax.errorbar(x.delta_auc,range(len(x)),xerr=[x.delta_auc-x.delta_auc_lo,
             x.delta_auc_hi-x.delta_auc],fmt="o",color="#183e5c",capsize=4)
ax.axvline(0,color="#8c8c8c",lw=1)
ax.set(yticks=range(len(x)),yticklabels=["Add density to burden","Add density to AF history"],
       xlabel="Change in one-hour AUC (patient-held-out)")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf","svg","png"):
    fig.savefig(root/"figures"/f"held_out_density_increment.{ext}",dpi=600)
plt.close(fig)

calibration=pd.read_csv(tables/"external_calibration_by_risk_group.csv")
horizons=[360,1800,3600,7200]
cohorts=["IRIDIA","SHDB","LTAFDB"]
fig,axes=plt.subplots(3,4,figsize=(10,7.4),sharex=True,sharey=True)
for i,cohort in enumerate(cohorts):
    for j,horizon in enumerate(horizons):
        ax=axes[i,j]
        ax.plot([0,1],[0,1],ls="--",lw=.8,color=".55")
        subset=calibration[(calibration.cohort==cohort)&(calibration.horizon_sec==horizon)]
        for model,style,color,line in [("history","o","#164767","-"),("history_density","s","#9e452a","--")]:
            g=subset[subset.model==model].sort_values("predicted")
            ax.plot(g.predicted,g.observed,marker=style,lw=1,color=color,ls=line,
                    label="History + density" if model=="history_density" else "History")
        if subset.empty:
            ax.text(.5,.35,"Insufficient support",ha="center",transform=ax.transAxes,fontsize=8)
        if i==0:
            ax.set_title(f"{horizon//60} min")
        if j==0:
            ax.set_ylabel(f"{cohort}\nObserved risk")
        ax.set(xlim=(0,1.02),ylim=(0,1.02),xticks=[0,.5,1],yticks=[0,.5,1])
        ax.spines[["top","right"]].set_visible(False)
fig.supxlabel("Predicted probability of AF offset")
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=(0,.03,1,.94))
for ext in ("pdf","svg","png"):
    fig.savefig(root/"figures"/f"external_calibration_by_horizon.{ext}",dpi=450)
plt.close(fig)
