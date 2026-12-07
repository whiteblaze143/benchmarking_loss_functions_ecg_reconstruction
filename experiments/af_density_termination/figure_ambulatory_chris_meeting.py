"""Build patient characteristics and two figures for the ambulatory discussion."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parent
tables, figures = root/"tables", root/"figures"
cohorts = {"IRIDIA":"IRIDIA-AF","LTAFDB":"LTAFDB","SHDB":"SHDB-AF"}
recordings = pd.read_csv(tables/"patient_recording_manifest.csv",dtype={"record":str})
onset = pd.read_parquet(tables/"onset.parquet").query("hours == 6 and status == 'defined'")
iridia = pd.read_csv("/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/iridia-af-metadata-v1.0.1.csv",
                     usecols=["patient_id","record_id","record_date","patient_age","patient_sex"]).rename(
    columns={"patient_id":"source_patient","record_id":"record","record_date":"date","patient_age":"age","patient_sex":"sex"})
shdb = pd.read_csv("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv",
                   dtype={"Data_ID":str,"Subject_ID":str},
                   usecols=["Data_ID","Subject_ID","Date_Holter","Age_at_Holter","Sex","AF_Type","Previous_AF_Ablation"]).rename(
    columns={"Data_ID":"record","Subject_ID":"source_patient","Date_Holter":"date","Age_at_Holter":"age","Sex":"sex",
             "AF_Type":"af_type","Previous_AF_Ablation":"prior_ablation"})
shdb["record"] = shdb.record.str.zfill(3)
iridia["cohort"], shdb["cohort"] = "IRIDIA", "SHDB"
iridia["source_patient"] = "IRIDIA:" + iridia.source_patient
shdb["source_patient"] = "SHDB:shdb_" + shdb.source_patient
metadata = pd.concat([iridia,shdb],ignore_index=True)
metadata["date"] = pd.to_datetime(metadata.date,errors="raise")
metadata["age"] = pd.to_numeric(metadata.age,errors="raise")
metadata["sex"] = metadata.sex.str.lower().replace({"f":"female","m":"male"})

def triplet(series):
    return dict(zip(("q25","median","q75"),series.quantile([.25,.5,.75])))

rows=[]
for key,label in cohorts.items():
    source=recordings[recordings.cohort.eq(key)]
    epi=onset[onset.cohort.eq(key)]
    subjects=epi[["cohort","record","patient"]].drop_duplicates()
    matched=subjects.merge(metadata,on=["cohort","record"],how="left",validate="one_to_one")
    if key in ("IRIDIA","SHDB"):
        assert matched.source_patient.eq(matched.patient).all()
    patient=matched.sort_values(["date","record"]).drop_duplicates("patient")
    assert len(patient)==epi.patient.nunique()
    info=dict(cohort=label,source_records=len(source),source_patients=source.patient.nunique(),
              eligible_records=len(subjects),eligible_patients=len(patient),episodes=len(epi),
              age_n=patient.age.notna().sum(),sex_n=patient.sex.notna().sum(),
              female=patient.sex.eq("female").sum() if patient.sex.notna().any() else None,
              af_type_n=patient.af_type.notna().sum(),
              paroxysmal=patient.af_type.eq("PAF").sum() if patient.af_type.notna().any() else None,
              persistent=patient.af_type.eq("PerAF").sum() if patient.af_type.notna().any() else None,
              baseline_nonaf=patient.af_type.eq("non-AF").sum() if patient.af_type.notna().any() else None,
              ablation_n=patient.prior_ablation.notna().sum(),
              prior_ablation=patient.prior_ablation.eq(True).sum() if patient.prior_ablation.notna().any() else None,
              ended_1h=(epi.terminated & epi.duration.le(3600)).sum(),
              ongoing_1h=epi.duration.gt(3600).sum())
    info["unknown_1h"]=len(epi)-info["ended_1h"]-info["ongoing_1h"]
    for name,series in [("age",patient.age),("record_hours",source.record_dur_sec/3600),
                        ("episodes_per_patient",epi.groupby("patient").size()),
                        ("burden_pct",100*epi.burden),("density",epi.density),("index_minutes",epi.duration/60)]:
        info.update({f"{name}_{k}":v for k,v in triplet(series).items()})
    rows.append(info)
pd.DataFrame(rows).to_csv(tables/"chris_meeting_cohort_characteristics.csv",index=False)

plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":10})
flow=pd.read_csv(tables/"onset_aligned_eligibility_full.csv").query("cohort=='Pooled' and hours==6").iloc[0]
stages=[("Annotated Holter source", "349 recordings · 329 patients"),
        ("AF episodes with an observed onset",f"{flow.known_onset:,} episodes"),
        ("At least six hours of recorded history",f"{flow.sufficient_record_length:,} episodes"),
        ("Rhythm known throughout that history",f"{flow.known_rhythm:,} episodes"),
        ("Six-hour pre-onset density calculable",f"{flow.defined:,} episodes · {flow.patients} patients")]
assert [flow.known_onset,flow.sufficient_record_length,flow.known_rhythm,flow.defined]==[4337,3308,3299,3055]
fig,ax=plt.subplots(figsize=(10,6.2))
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis("off")
ax.text(.05,.96,"Who entered the ambulatory analysis?",fontsize=19,weight="bold",va="top")
levels=[.81,.67,.53,.39,.25]
for i,((title,line),y) in enumerate(zip(stages,levels)):
    box=FancyBboxPatch((.055,y-.052),.51,.104,boxstyle="round,pad=0.009,rounding_size=.012",
                       facecolor="#e8f2f4" if i==4 else "#f1f5f9",edgecolor="#b0c1c8")
    ax.add_patch(box)
    ax.text(.075,y+.014,title,weight="bold",va="center")
    ax.text(.075,y-.022,line,va="center",color="#244753")
    if i<len(levels)-1:
        ax.annotate("",xy=(.31,levels[i+1]+.061),xytext=(.31,y-.06),
                    arrowprops={"arrowstyle":"->","color":"#516872"})
for y,n,text in [(.60,1029,"too little recorded history"),(.46,9,"unknown rhythm in history"),
                 (.32,244,"no AF in prior history")]:
    ax.text(.60,y,f"{n:,} episodes",weight="bold",va="center")
    ax.text(.60,y-.037,text,va="center",color="#465760")
ax.text(.055,.105,"One-hour outcome",weight="bold")
ax.text(.055,.064,"2,910 ended  ·  135 observed continuing  ·  10 indeterminate",color="#244753")
fig.savefig(figures/"chris_ambulatory_cohort_flow.pdf",bbox_inches="tight")
fig.savefig(figures/"chris_ambulatory_cohort_flow.png",dpi=220,bbox_inches="tight")

result=pd.read_csv(tables/"ambulatory_prior_episode_ablation.csv")
selectors=[("availability","last_duration","Add last episode duration","#17677a"),
           ("last_duration","last_duration_density","Then add AF density","#8c593c")]
fig,ax=plt.subplots(figsize=(8.7,4.6),layout="constrained")
ax.axvline(0,ls="--",lw=1,color="#718096")
for (base,model,label,color),shift in zip(selectors,(-.13,.13)):
    r=result[result.baseline.eq(base)&result.model.eq(model)].set_index("cohort").loc[list(cohorts)]
    ax.errorbar(r.delta_brier,[j+shift for j in range(3)],
                xerr=[r.delta_brier-r.brier_lo,r.brier_hi-r.delta_brier],fmt="o",color=color,
                capsize=3,label=label)
ax.set(yticks=range(3),yticklabels=list(cohorts.values()),xlabel="Change in Brier score  (left favors added feature)",
       title="One-hour forecast at AF onset")
ax.invert_yaxis()
ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(0,-.38),ncols=2)
ax.spines[["top","right"]].set_visible(False)
fig.savefig(figures/"chris_ambulatory_primary_prediction.pdf")
fig.savefig(figures/"chris_ambulatory_primary_prediction.png",dpi=220)
