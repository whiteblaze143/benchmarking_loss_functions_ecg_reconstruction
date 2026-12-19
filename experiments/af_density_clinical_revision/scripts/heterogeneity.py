"""Replay patient-level and cohort-level association checks on the locked reference cohort."""
from analyze import *
from itertools import combinations

def run(d,tag):
    d=d[d.d10.notna()].reset_index(drop=True)
    rows=[]; support=[]; influence=[]
    cohorts=sorted(d.cohort.unique())
    subsets=[cohorts]+([list(x) for x in combinations(cohorts,2)]+[[c] for c in cohorts] if len(cohorts)>1 else [])
    for subset in subsets:
        z=d[d.cohort.isin(subset)].copy()
        name="+".join(subset)
        for v in ["b10","d10"]:
            z[v+"_mean"]=z.groupby("patient_id")[v].transform("mean")
            z[v+"_within"]=z[v]-z[v+"_mean"]
        groups=z.groupby("patient_id")
        varying=groups.d10.agg(lambda x:x.max()-x.min()>1e-8)
        repeated=groups.size()
        support.append(dict(subset=name,**counts(z),patients_repeated=int((repeated>=2).sum()),patients_varying=int(varying.sum()),median_episodes=float(repeated.median()),max_episodes=int(repeated.max()),top3_share=float(repeated.nlargest(3).sum()/len(z)),median_recording_hours=float(((z.recording_end-z.recording_start)/3600).median()),ceiling_fraction=float((z.w6h_density>=1-1e-8).mean())))
        specs=[("overall",MODELS["M3"],z,"cohort"),("history_adjusted",MODELS["M5"],z,"cohort"),
               ("within_between",["b10","d10_mean","d10_within"],z,"cohort"),
               ("within_between_both",["b10_mean","b10_within","d10_mean","d10_within"],z,"cohort"),
               ("within_between_history",["b10","d10_mean","d10_within"]+HISTORY[1:],z,"cohort"),
               ("within_between_both_history",["b10_mean","b10_within","d10_mean","d10_within"]+HISTORY[1:],z,"cohort"),
               ("patient_stratified",MODELS["M3"],z[z.patient_id.isin(varying[varying].index)],"patient_id")]
        past=z[z.f5_running_mean_w6h_density.notna()].copy()
        past["d10_past"]=10*past.f5_running_mean_w6h_density
        past["d10_dev"]=past.d10-past.d10_past
        specs += [("past_reference",["b10","d10_past","d10_dev"],past,"cohort"),("past_reference_history",HISTORY+["d10_past","d10_dev"],past,"cohort")]
        for label,cols,x,strata in specs:
            if len(x)<15 or x.patient_id.nunique()<5:continue
            try:
                c,_,_=fitted(x,cols,strata=strata)
                rows.extend(dict(subset=name,**r) for r in estimates(c,label,x))
            except Exception as exc: rows.append(dict(subset=name,model=label,status=type(exc).__name__,**counts(x)))
        if subset==cohorts:
            order=z.patient_id.value_counts().index
            for k in [0,1,2,3]:
                x=z[~z.patient_id.isin(order[:k])]
                for model in ["M3","M5"]:
                    try:
                        c,_,_=fitted(x,MODELS[model])
                        influence.extend(dict(dropped_top=k,**r) for r in estimates(c,model,x) if r["feature"]=="d10")
                    except Exception:pass
    pd.DataFrame(rows).to_csv(OUT/f"{tag}_heterogeneity.csv",index=False)
    pd.DataFrame(support).to_csv(OUT/f"{tag}_heterogeneity_support.csv",index=False)
    pd.DataFrame(influence).to_csv(OUT/f"{tag}_influence.csv",index=False)

if __name__=="__main__":
    import sys
    tag=sys.argv[1]
    path=MAN/("manifest_holter_3cohort.parquet" if tag=="holter" else "manifest_zenodo_strict_gap10s.parquet")
    run(load(path),tag)
