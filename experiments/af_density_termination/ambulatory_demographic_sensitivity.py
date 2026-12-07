"""Age/sex adjustment and patient-clustered subgroup tests in IRIDIA-AF and SHDB-AF."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from ambulatory_history_ablation import KEY, tables, weight_outcomes
from ambulatory_prediction_metrics import METRICS, metric_rows, prediction_metrics
from ambulatory_prior_episode_ablation import BASE, CONTRASTS, SPECS, prepare

DRAWS=500
DEM=["age10","female"]


def metadata():
    ir=pd.read_csv("/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/iridia-af-metadata-v1.0.1.csv",
                   usecols=["record_id","patient_id","patient_age","patient_sex"]).rename(
        columns={"record_id":"record","patient_id":"ref_patient","patient_age":"age","patient_sex":"sex"})
    ir["cohort"]="IRIDIA"
    ir["ref_patient"]="IRIDIA:"+ir.ref_patient
    sh=pd.read_csv("/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv",
                   dtype={"Data_ID":str,"Subject_ID":str},
                   usecols=["Data_ID","Subject_ID","Age_at_Holter","Sex","AF_Type","Previous_AF_Ablation"]).rename(
        columns={"Data_ID":"record","Subject_ID":"ref_patient","Age_at_Holter":"age","Sex":"sex",
                 "AF_Type":"af_type","Previous_AF_Ablation":"ablation"})
    sh["record"]=sh.record.str.zfill(3)
    sh["cohort"]="SHDB"
    sh["ref_patient"]="SHDB:shdb_"+sh.ref_patient
    m=pd.concat([ir,sh],ignore_index=True)
    m["sex"]=m.sex.str.lower().replace({"f":"female","m":"male"})
    m["age"]=pd.to_numeric(m.age,errors="raise")
    m["age10"]=(m.age-70)/10
    m["female"]=m.sex.eq("female").astype(int)
    return m


def attach(frame):
    frame=frame[frame.cohort.isin(["IRIDIA","SHDB"])]
    merged=frame.merge(metadata(),on=["cohort","record"],validate="many_to_one")
    assert len(merged)==len(frame) and merged.ref_patient.eq(merged.patient).all()
    assert merged.age.notna().all() and merged.sex.isin(["female","male"]).all()
    return merged


def groups(frame):
    masks={"Overall":np.ones(len(frame),dtype=bool)}
    for col, labels in [
        ("sex",{"female":"Female","male":"Male"}),
        ("af_type",{"PAF":"Paroxysmal AF","PerAF":"Persistent AF"}),
    ]:
        masks.update({label:frame[col].eq(value).to_numpy() for value,label in labels.items()})
    masks.update({"Age <65":frame.age.lt(65).to_numpy(),"Age 65–74":frame.age.between(65,75,inclusive="left").to_numpy(),
                  "Age ≥75":frame.age.ge(75).to_numpy(),"Age <75":frame.age.lt(75).to_numpy(),
                  "Prior ablation":frame.ablation.eq(True).to_numpy(),
                  "No prior ablation":frame.ablation.eq(False).to_numpy()})
    return {k:v for k,v in masks.items() if v.any()}


def eligible(test, selected):
    a=test[selected]
    e=a.event.eq(1)
    c=a.event.eq(0)&a.weight.gt(0)
    return dict(episodes=len(a),patients=a.patient.nunique(),events=e.sum(),controls=c.sum(),
                event_patients=a.loc[e,"patient"].nunique(),control_patients=a.loc[c,"patient"].nunique())


def fit_predict(train, test, specs):
    out={}
    for name, cols in specs.items():
        x=sm.add_constant(train[cols].to_numpy(),has_constant="add")
        z=sm.add_constant(test[cols].to_numpy(),has_constant="add")
        if np.linalg.matrix_rank(x[train.weight.to_numpy()>0])<x.shape[1]:
            return None
        fit=sm.GLM(train.event.to_numpy(),x,family=sm.families.Binomial(),
                   freq_weights=train.weight.to_numpy()).fit(maxiter=50)
        if not fit.converged:
            return None
        out[name]=fit.predict(z)
    return out


def evaluate(job):
    name, frame, horizon, held, mode, subgroup = job
    lengths=BASE+["longest_share","log_median"]
    if mode=="full_prior":
        simple, pairs = SPECS, CONTRASTS
    elif mode=="last":
        frame=frame[frame.prior_available.eq(1)]
        simple={"history":BASE,"last":BASE+["log_last_duration"],"last_density":BASE+["log_last_duration","density"]}
        pairs=[("history","last"),("last","last_density")]
    else:
        simple={"history":BASE,"density":BASE+["density"]}
        pairs=[("history","density")]
        if mode=="dense":
            simple.update(lengths=lengths,lengths_density=lengths+["density"])
            pairs.extend([("history","lengths"),("lengths","lengths_density")])
    specs=dict(simple,**{f"{k}_adj":v+DEM for k,v in simple.items()})
    contrasts=pairs+[(f"{a}_adj",f"{b}_adj") for a,b in pairs]+[(base,f"{base}_adj") for base in simple]
    train=frame[frame.cohort.ne(held)].reset_index(drop=True)
    test=frame[frame.cohort.eq(held)].reset_index(drop=True)
    assert not set(train.patient)&set(test.patient)
    wtrain,wtest=weight_outcomes(train,horizon),weight_outcomes(test,horizon)
    masks=groups(test) if subgroup else {"Overall":np.ones(len(test),dtype=bool)}
    support=[]
    selected=[]
    for label, mask in masks.items():
        counts=eligible(wtest,mask)
        supported=min(counts["events"],counts["controls"])>=10 and min(counts["event_patients"],counts["control_patients"])>=5
        row=dict(study=name,horizon_sec=horizon,cohort=held,subgroup=label,supported=supported,**counts)
        support.append(row)
        if supported:
            selected.append((label,row))
    if not selected:
        return [],support
    point=fit_predict(wtrain,wtest,specs)
    if point is None:
        for row in support:
            row["supported"]=False
            row["fit_issue"]="Training model did not converge or was rank deficient"
        print(f"Unsupported training fit for {name} {held}",flush=True)
        return [],support
    rng=np.random.default_rng(491)
    blocks=[list(g.groupby("patient").indices.values()) for g in (train,test)]
    def sample(b):
        return np.concatenate([b[i] for i in rng.integers(len(b),size=len(b))])
    draw=np.full((DRAWS,len(selected),len(contrasts),len(METRICS)),np.nan)
    def score(data,pred,mask):
        y=data.event.to_numpy()[mask]; w=data.weight.to_numpy()[mask]
        return {k:prediction_metrics(y,v[mask],w) for k,v in pred.items()}
    for i in range(DRAWS):
        ti,ei=map(sample,blocks)
        t=weight_outcomes(train.iloc[ti].reset_index(drop=True),horizon)
        e=weight_outcomes(test.iloc[ei].reset_index(drop=True),horizon)
        forecast=fit_predict(t,e,specs)
        if forecast is None:
            continue
        for j,(label,_) in enumerate(selected):
            mask=masks[label][ei]
            if not mask.any() or np.unique(e.event.to_numpy()[mask & e.weight.gt(0).to_numpy()]).size<2:
                continue
            scores=score(e,forecast,mask)
            draw[i,j]=[scores[b]-scores[a] for a,b in contrasts]
    rows=[]
    for j,(label,info) in enumerate(selected):
        p=score(wtest,point,masks[label])
        for k,(a,b) in enumerate(contrasts):
            for row in metric_rows(p[a],p[b],draw[:,j,k,:]):
                rows.append(dict(info,baseline=a,model=b,**row))
    print(f"Completed {name} {held}; {len(selected)} supported outcome groups",flush=True)
    return rows,support


def association(frame,window,landmark=0,modifiers=("none","age10","female")):
    frame=frame[frame.duration.gt(landmark)].copy()
    frame["density10"]=frame.density*10
    rows=[]
    for modifier in modifiers:
        for adjusted in ((False,True) if modifier=="none" else (True,)):
            cols=BASE+["density10"]+(DEM if adjusted else [])
            terms=["density10"]
            if modifier!="none":
                frame["interaction"]=frame.density10*frame[modifier]
                cols+=["interaction"]
                terms+=["interaction"]
            fit=PHReg(frame.duration,frame[cols],status=frame.terminated,strata=frame.cohort,
                      entry=np.full(len(frame),landmark),ties="efron").fit(groups=frame.patient)
            for term in terms:
                i=cols.index(term)
                lo,hi=np.exp(fit.conf_int()[i])
                rows.append(dict(window=window,landmark_sec=landmark,adjusted=adjusted,modifier=modifier,
                                 term=term,episodes=len(frame),patients=frame.patient.nunique(),
                                 hr=np.exp(fit.params[i]),lo=lo,hi=hi))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["main","windows","other_horizons","full_prior"])
    stage=parser.parse_args().stage
    if stage in ("main","full_prior"):
        frame=attach(prepare())
        frame["log_median"]=np.log1p(frame.median_sec)
        late=frame[frame.duration.gt(1800)].assign(duration=lambda x:x.duration-1800)
        jobs=[(f"onset_{h}s",frame,h,c,"dense" if h==3600 else "standard",h==3600)
              for h in (360,1800,3600,7200,21600) for c in ("IRIDIA","SHDB")]
        jobs.extend((name,g,3600,c,mode,True) for name,g,mode in
                    [("onset_last_duration",frame,"last"),("minute30_density",late,"standard"),
                     ("minute30_last_duration",late,"last")] for c in ("IRIDIA","SHDB"))
        if stage=="full_prior":
            jobs=[(name,g,3600,c,"full_prior",True) for name,g in
                  [("onset_full_prior",frame),("minute30_full_prior",late)] for c in ("IRIDIA","SHDB")]
        else:
            pd.DataFrame(association(frame,6)+association(frame,6,1800)).to_csv(
                tables/"ambulatory_demographics_cox.csv",index=False)
    else:
        from ambulatory_long_lookback_ablation import features
        base=attach(pd.read_parquet(tables/"onset.parquet").query("hours in [1,3,6,12] and status=='defined'"))
        extended=attach(features().query("hours in [18,24] and status=='defined'"))
        full=pd.concat([base,extended],ignore_index=True)
        full["log_runs"]=np.log1p(full.runs)
        full["log_recency"]=np.log1p(full.recency_sec)
        short=full[full.hours.eq(6)].set_index(KEY)
        jobs=[]; cox=[]
        hours=(1,3,12,18,24) if stage=="windows" else (12,18,24)
        horizons=(3600,) if stage=="windows" else (360,1800,7200,21600)
        for hour in hours:
            long=full[full.hours.eq(hour)].set_index(KEY)
            shared=short.index.intersection(long.index)
            for label, g in [("6h",short.loc[shared]),(f"{hour}h",long.loc[shared])]:
                g=g.reset_index()
                if stage=="windows" and len(g)>70 and g.patient.nunique()>=30:
                    cox.extend(association(g,f"6_vs_{hour}_on_{label}"))
                jobs.extend((f"6_vs_{hour}_on_{label}",g,horizon,c,"standard",False)
                            for horizon in horizons for c in ("IRIDIA","SHDB") if c in set(g.cohort))
        if cox:
            pd.DataFrame(cox).to_csv(tables/"ambulatory_demographics_windows_cox.csv",index=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(evaluate,jobs))
    for tag,items in zip(("metrics","support"),zip(*results)):
        pd.DataFrame([row for group in items for row in group]).to_csv(
            tables/f"ambulatory_demographics_{stage}_{tag}.csv",index=False)
