"""Censoring-aware termination and recurrence curves with patient intervals."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

root = Path(__file__).resolve().parent
tables = root / "tables"
rng = np.random.default_rng(828)
landmark = pd.read_parquet(tables / "landmark.parquet")
recurrence = pd.read_parquet(tables / "recurrence.parquet")
rows = []
curves = []


def estimate(data, label, time_col, event_col, horizons):
    for (cohort, near_one), group in data.assign(near_one=data.density >= .99).groupby(["cohort", "near_one"]):
        ids, patient = np.unique(group.patient, return_inverse=True)
        times = group[time_col].to_numpy()
        event = group[event_col].to_numpy(bool)
        grid = np.unique(times[event & (times <= max(horizons))])
        # Patient-specific counts keep all events together under resampling.
        risk = np.zeros((len(ids), len(grid)), dtype=int)
        failures = risk.copy()
        for i in range(len(ids)):
            observed = times[patient == i]
            risk[i] = len(observed) - np.searchsorted(np.sort(observed), grid)
            vals = times[(patient == i) & event & (times <= max(horizons))]
            np.add.at(failures[i], np.searchsorted(grid, vals), 1)
        weights = np.vstack([np.ones(len(ids), dtype=int),
                             rng.multinomial(len(ids), np.ones(len(ids))/len(ids), size=1000)])
        denom, numer = weights @ risk, weights @ failures
        hazard = np.divide(numer, denom, where=denom>0, out=np.zeros_like(denom, dtype=float))
        survival = np.c_[np.ones(len(weights)), np.cumprod(1-hazard, axis=1)]
        end = min(max(horizons), max(times))
        curves.append((label, cohort, bool(near_one), np.r_[0,grid,end], np.r_[survival[0],survival[0,-1]]))
        for horizon in horizons:
            at_risk = (times >= horizon).sum()
            # Support includes observed events by the horizon and those observed to it.
            observed = (event & (times <= horizon)) | (times >= horizon)
            index = np.searchsorted(grid, horizon, side="right")
            uncertainty = np.quantile(1-survival[1:,index],[.025,.975])
            supported = len(ids)>=10 and (max(times)>=horizon or survival[0,index]==0)
            rows.append(dict(analysis=label, cohort=cohort, density_ge_099=near_one,
                horizon_sec=horizon, episodes=len(group), patients=len(ids),
                at_risk_before_horizon=at_risk, evaluable=int(observed.sum()),
                events_through_horizon=int((event & (times<=horizon)).sum()), supported=supported,
                probability=1-survival[0,index] if supported else np.nan,
                ci_lo=uncertainty[0] if supported else np.nan,
                ci_hi=uncertainty[1] if supported else np.nan))


known = landmark[landmark.status == "defined"]
for (minutes, exposure), group in known.groupby(["minutes","exposure"]):
    estimate(group, f"offset_{minutes}min_{exposure}", "remaining", "terminated", [1800,3600,21600])
known = recurrence[recurrence.status == "defined"]
estimate(known, "recurrence_any_offset", "followup", "recurred", [30,60,360,1800,3600])
estimate(known[known.sinus], "recurrence_documented_sinus", "followup", "recurred", [30,60,360,1800,3600])
out = pd.DataFrame(rows)
out.to_csv(tables/"conditional_termination_and_recurrence_km.csv", index=False)
for label, xlim, name in [
    ("offset_30min_recent", 120, "termination_after_30min"),
    ("recurrence_any_offset", 60, "recurrence_after_offset"),
]:
    fig, axes = plt.subplots(1,3,figsize=(9,3), sharex=True, sharey=True)
    for ax, cohort in zip(axes, ["IRIDIA","SHDB","LTAFDB"]):
        for key, c, high, x, y in curves:
            if key != label or c != cohort:
                continue
            n = out.query("analysis==@key and cohort==@c and density_ge_099==@high").patients.iloc[0]
            if n>=10:
                ax.step(x/60,1-y,where="post",ls="--" if high else "-",color="#9e452a" if high else "#154766",
                        label=f"{'≥0.99' if high else '<0.99'} ({n} patients)")
        ax.set(title=cohort,xlabel="Minutes since landmark" if label.startswith("offset") else "Minutes since offset",
               xlim=(0,xlim),ylim=(0,1))
        ax.legend(frameon=False,fontsize=7)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Probability of AF offset" if label.startswith("offset") else "Probability of AF recurrence")
    fig.tight_layout()
    for ext in ("pdf","svg","png"):
        fig.savefig(root/"figures"/f"{name}.{ext}",dpi=600)
    plt.close(fig)

# Require both density groups to support a comparison in the same cohort,
# burden band, and elapsed-duration risk set.
unstratified_count=len(rows)
landmark_known=landmark[landmark.status=="defined"].copy()
landmark_known["burden_band"]=pd.cut(landmark_known.burden,[0,.2,.5,.8,1],
                                     labels=["≤20%","20–50%","50–80%",">80%"])
keys={}
for (minutes,exposure,band),group in landmark_known.groupby(
        ["minutes","exposure","burden_band"],observed=True):
    key=f"{minutes}:{exposure}:{band}"
    keys[key]=(minutes,exposure,str(band))
    estimate(group,key,"remaining","terminated",[3600])
stratified=pd.DataFrame(rows[unstratified_count:])
stratified[["elapsed_minutes","exposure","burden_band"]]=pd.DataFrame(
    [keys[key] for key in stratified.analysis],index=stratified.index)
group_cols=["cohort","elapsed_minutes","exposure","burden_band"]
support=stratified.groupby(group_cols).supported.transform("sum")
stratified["paired_support"]=(support==2)
stratified.to_csv(tables/"landmark_burden_stratified.csv",index=False)

recent=stratified.query("exposure=='recent' and paired_support")
fig,axes=plt.subplots(1,3,figsize=(10,3.8),sharey=True)
for ax,cohort in zip(axes,["IRIDIA","SHDB","LTAFDB"]):
    sub=recent[recent.cohort==cohort]
    positions={}
    for i,((minute,band),frame) in enumerate(sub.groupby(["elapsed_minutes","burden_band"])):
        positions[i]=f"{minute} min\n{band}"
        for row in frame.itertuples():
            color="#9e452a" if row.density_ge_099 else "#154766"
            ax.errorbar(i+(.1 if row.density_ge_099 else -.1),row.probability,
                        yerr=[[max(0,row.probability-row.ci_lo)],[max(0,row.ci_hi-row.probability)]],
                        fmt="s" if row.density_ge_099 else "o",color=color,capsize=3)
    if not positions:
        ax.text(.5,.5,"No supported pairs",transform=ax.transAxes,ha="center")
    ax.set(title=cohort,xticks=list(positions),xticklabels=list(positions.values()),ylim=(0,1))
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Next-hour offset probability")
axes[0].plot([],[], "o",color="#154766",label="Recent density <0.99")
axes[0].plot([],[], "s",color="#9e452a",label="Recent density ≥0.99")
fig.legend(loc="upper center",ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,.90))
for ext in ("pdf","svg","png"):
    fig.savefig(root/"figures"/f"landmark_by_burden.{ext}",dpi=450)
plt.close(fig)
