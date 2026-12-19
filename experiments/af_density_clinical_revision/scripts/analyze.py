"""Clinical AF-density revision using the locked Holter and Zenodo manifests."""
from pathlib import Path
import importlib
import sys
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results"
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320")
MAN = PRIVATE / "four_cohort_extension_local"
RISK = PRIVATE / "temporal_scale_local/risksets"
sys.path.insert(0, str(ROOT / "experiments/af_termination_four_cohort_extension/scripts"))
from common_survival import LOCKED_ARMS, fit_model_state, predict_model_state
sys.path.insert(0, str(ROOT / "experiments/af_termination_four_cohort_audit_v2/scripts"))
metrics = importlib.import_module("01_ipcw_audit_and_reeval")
HISTORY = ["b10", "w6h_log_runs", "w6h_log_recency", "w6h_longest_share_fill", "log_exact_last_dur", "has_prior_af"]
MODELS = {"M1": ["b10"], "M2": ["d10"], "M3": ["b10", "d10"], "M4": HISTORY, "M5": HISTORY + ["d10"]}
COHORTS = ["IRIDIA", "LTAFDB", "SHDB"]
GRID = np.linspace(.2, 1, 9)
N_BOOT = 300


def load(path):
    d = pd.read_parquet(path).copy()
    d["b10"] = 10 * d.w6h_burden
    d["d10"] = 10 * d.w6h_density
    d["T"] = d.remaining_sec
    d["E"] = d.terminated.astype(int)
    return d.reset_index(drop=True)


def counts(d, h=3600):
    case = d.terminated & (d.remaining_sec <= h)
    censor = ~d.terminated & (d.remaining_sec < h)
    return dict(episodes=len(d), patients=d.patient_id.nunique(), events=int(case.sum()),
                controls=int((~(case | censor)).sum()), censored=int(censor.sum()), observed_terminations=int(d.terminated.sum()))


def fitted(d, cols, horizon=None, robust=True, strata="cohort"):
    x = d.copy()
    if horizon:
        x["E"] = (x.terminated & (x.remaining_sec <= horizon)).astype(int)
        x["T"] = x.remaining_sec.clip(upper=horizon)
    use = [c for c in cols if x[c].std() > 1e-9]
    fields = list(dict.fromkeys(["T", "E", strata, "patient_id"] + use))
    x = x[fields].copy()
    if strata == "patient_id":
        x["cluster"] = x.patient_id
        cluster = "cluster"
    else:
        cluster = "patient_id"
    if not robust:
        x = x.drop(columns=[cluster])
    c = CoxPHFitter(penalizer=1e-4)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        c.fit(x, "T", "E", strata=[strata], cluster_col=cluster if robust else None, robust=robust)
    c.clinical_convergence_warning=any(isinstance(w.message,ConvergenceWarning) for w in recorded)
    return c, x, use


def estimates(c, label, d, h=None):
    rows = []
    for feature in c.params_.index:
        s = c.summary.loc[feature]
        rows.append(dict(model=label, horizon_min=h/60 if h else "full", **counts(d, h or 3600),
                         feature=feature, hr=s["exp(coef)"], lo=s["exp(coef) lower 95%"], hi=s["exp(coef) upper 95%"],
                         p=s["p"], loglik=c.log_likelihood_, partial_AIC=c.AIC_partial_, convergence_warning=c.clinical_convergence_warning))
    return rows


def boot_indices(d, rng):
    indices = []
    for _, cohort in d.groupby("cohort"):
        groups = [g.index.to_numpy() for _, g in cohort.groupby("patient_id")]
        indices.extend(np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]))
    return indices


def standardize(c, d, values, name, horizon):
    baseline=c.baseline_cumulative_hazard_
    loc=baseline.index.searchsorted(horizon,side="right")-1
    h=np.zeros(len(d)) if loc<0 else np.array([baseline.iloc[loc][cohort] for cohort in d.cohort])
    other=d.copy()
    other[name]=0.
    partial=c.predict_partial_hazard(other).to_numpy()
    beta=c.params_[name]
    return np.mean(1-np.exp(-h[:,None]*partial[:,None]*np.exp(beta*np.asarray(values)[None,:])),axis=0)


def assoc(d, label):
    d = d[d.d10.notna()].reset_index(drop=True)
    rows, diag, probs = [], [], []
    for horizon in [None, 3240, 3600]:
        for model, cols in MODELS.items():
            c, x, use = fitted(d, cols, horizon)
            rows.extend(estimates(c, model, d, horizon))
            try:
                ph = proportional_hazard_test(c, x, time_transform="rank").summary
                for feature in ph.index:
                    diag.append(dict(model=model, horizon_min=horizon/60 if horizon else "full", feature=feature, ph_p=ph.loc[feature,"p"], status="fit"))
            except Exception as exc:
                diag.append(dict(model=model, horizon_min=horizon/60 if horizon else "full", status=type(exc).__name__))
            if model in ["M3", "M5"]:
                for h in ([3240,3600] if horizon is None else [horizon]):
                    arr = standardize(c,d,GRID*10,"d10",h)
                    for v,p in zip(GRID,arr): probs.append(dict(model=model, fit_horizon=horizon/60 if horizon else "full", endpoint_min=h/60,density=v,probability=p))
    # Nonlinearity evaluated with continuous squared density/burden terms, no binning.
    for v in ["b10","d10"]:
        d[v+"_sq"]=(d[v]-5)**2
        c,_,_=fitted(d,MODELS["M3"]+[v+"_sq"])
        rows.extend(estimates(c,"quadratic_"+v,d))
    pd.DataFrame(rows).to_csv(OUT/f"{label}_cox.csv",index=False)
    pd.DataFrame(diag).to_csv(OUT/f"{label}_diagnostics.csv",index=False)
    print(label,"Cox point estimates complete",flush=True)
    rng=np.random.default_rng(20261219)
    boot, curve = [], []
    for rep in range(N_BOOT):
        z=d.iloc[boot_indices(d,rng)].reset_index(drop=True)
        try:
            fits={m:fitted(z,MODELS[m],robust=False)[0] for m in ["M1","M3","M4","M5"]}
            for m,prev in [("M3","M1"),("M5","M4")]:
                c=fits[m];base=fits[prev]
                boot.append(dict(rep=rep,model=m,loglik_gain=c.log_likelihood_-base.log_likelihood_,hr=np.exp(c.params_.d10)))
                for h in [3240,3600]:
                    val=standardize(c,z,GRID*10,"d10",h)
                    curve.extend(dict(rep=rep,model=m,endpoint_min=h/60,density=v,prob=p) for v,p in zip(GRID,val))
        except Exception:
            continue
    pd.DataFrame(rows).to_csv(OUT/f"{label}_cox.csv",index=False)
    pd.DataFrame(diag).to_csv(OUT/f"{label}_diagnostics.csv",index=False)
    b=pd.DataFrame(boot)
    bs=b.groupby("model").agg(valid=("rep","nunique"),hr_lo=("hr",lambda x:x.quantile(.025)),hr_hi=("hr",lambda x:x.quantile(.975)),gain_lo=("loglik_gain",lambda x:x.quantile(.025)),gain_hi=("loglik_gain",lambda x:x.quantile(.975))).reset_index()
    bs.to_csv(OUT/f"{label}_nested_bootstrap.csv",index=False)
    cv=pd.DataFrame(curve).groupby(["model","endpoint_min","density"]).prob.agg(lo=lambda x:x.quantile(.025),hi=lambda x:x.quantile(.975),valid="size").reset_index()
    p=pd.DataFrame(probs)
    p=p.merge(cv,on=["model","endpoint_min","density"],how="left")
    p.loc[p.fit_horizon!="full",["lo","hi","valid"]]=np.nan
    p.to_csv(OUT/f"{label}_adjusted_probability.csv",index=False)


def km_curve(d,times):
    t=d.remaining_sec.to_numpy(float); e=d.terminated.to_numpy(int)
    unique,inv=np.unique(t,return_inverse=True)
    n=np.bincount(inv); events=np.bincount(inv,weights=e)
    risk=len(t)-np.r_[0,np.cumsum(n)[:-1]]
    surv=np.cumprod(1-events/risk)
    pos=np.searchsorted(unique,np.asarray(times),side="right")-1
    return 1-np.where(pos<0,1,surv[np.maximum(pos,0)])


def km_prob(d,h=3600):
    return float(km_curve(d,[h])[0]) if len(d) else np.nan


def grouped_descriptives(d):
    d=d.copy()
    d["burden_group"]=pd.cut(d.w6h_burden,[-1e-10,0,.25,.5,.75,1.000001],labels=["0","0–25","25–50","50–75","75–100"])
    d["density_group"]=pd.cut(d.w6h_density,[-1e-9,.25,.5,.75,1.000001],labels=["0–0.25","0.25–0.50","0.50–0.75","0.75–1"])
    d["density_high"]=np.where(d.w6h_density>=.75,"Higher (≥0.75)","Lower (<0.75)")
    rng=np.random.default_rng(20261219)
    rows=[]
    for cohort in ["all"]+COHORTS:
        sub=d if cohort=="all" else d[d.cohort==cohort]
        for feature in ["burden_group","density_group"]:
            for group,g in sub.groupby(feature,observed=True):
                g=g.reset_index(drop=True)
                est=km_prob(g); boot=[km_prob(g.iloc[boot_indices(g,rng)]) for _ in range(N_BOOT)]
                rows.append(dict(cohort=cohort,feature=feature,group=group,**counts(g),prob=est,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(rows).to_csv(OUT/"clinical_groups.csv",index=False)
    curves=[]
    for (b,high),g in d[d.d10.notna()].groupby(["burden_group","density_high"],observed=True):
        g=g.reset_index(drop=True);times=np.arange(0,3601,300)
        est=km_curve(g,times)
        draws=[]
        if g.patient_id.nunique()>=3:
            for _ in range(N_BOOT):
                z=g.iloc[boot_indices(g,rng)]
                draws.append(km_curve(z,times))
        for j,t in enumerate(times):
            curves.append(dict(burden_group=b,density_group=high,minute=t/60,**counts(g),prob=est[j],lo=np.quantile(np.array(draws)[:,j],.025) if draws else np.nan,hi=np.quantile(np.array(draws)[:,j],.975) if draws else np.nan))
    pd.DataFrame(curves).to_csv(OUT/"burden_stratified_curves.csv",index=False)


def score(d,p,h=3600):
    _,y,w=metrics.corrected_ipcw_B_numpy(d.remaining_sec.to_numpy(float),d.terminated.to_numpy(int),h)
    a,b,_=metrics.fast_weighted_auroc_and_briers(y,w,p)
    return np.array([a,b])


def prediction(d, zenodo=None):
    d=d[d.d10.notna()].reset_index(drop=True)
    arms=list(LOCKED_ARMS)
    rows=[]; contrasts=[]
    for model in ["M03_RegDiscreteLogit","M17_LogisticHazard"]:
        bootstrap_by_cohort={}
        tests=[("Holter_LOCO",c,d[d.cohort!=c],d[d.cohort==c]) for c in COHORTS]
        if zenodo is not None: tests=[("Zenodo_external","ZENODO",d,zenodo[zenodo.d10.notna()])]
        for pop,cohort,train,test in tests:
            train=train.reset_index(drop=True);test=test.reset_index(drop=True);pred={}
            assert set(train.patient_id).isdisjoint(test.patient_id)
            for arm in arms:
                s=fit_model_state(model,train,LOCKED_ARMS[arm],seed=2026,device="cpu",horizon=3600)
                p,_=predict_model_state(s,test);pred[arm]=p
                a,b=score(test,p);_,y,w=metrics.corrected_ipcw_B_numpy(test.remaining_sec.to_numpy(float),test.terminated.to_numpy(int),3600)
                cal=metrics.eval_cal(y,w,p)
                rows.append(dict(population=pop,cohort=cohort,model=model,arm=arm,**counts(test),auroc=a,brier=b,calibration_intercept=cal["cal_logit_int"],calibration_slope=cal["cal_slope"]))
            rng=np.random.default_rng(20261219+sum(map(ord,cohort)))
            for first,second in [(arms[0],arms[1]),(arms[2],arms[3]),(arms[4],arms[5])]:
                delta=score(test,pred[second])-score(test,pred[first]);draw=[]
                for _ in range(500):
                    idx=boot_indices(test,rng);z=test.iloc[idx]
                    draw.append(score(z,pred[second][idx])-score(z,pred[first][idx]))
                bootstrap_by_cohort.setdefault(second+" minus "+first,[]).append((delta,np.array(draw)))
                for k,name in enumerate(["AUROC","Brier"]):
                    v=np.array(draw)[:,k];v=v[np.isfinite(v)]
                    contrasts.append(dict(population=pop,cohort=cohort,model=model,contrast=second+" minus "+first,metric=name,delta=delta[k],lo=np.quantile(v,.025),hi=np.quantile(v,.975),valid=len(v),**counts(test)))
        if zenodo is None:
            for contrast,items in bootstrap_by_cohort.items():
                point=np.mean([x[0] for x in items],axis=0)
                draws=np.mean([x[1] for x in items],axis=0)
                for k,name in enumerate(["AUROC","Brier"]):
                    v=draws[:,k];v=v[np.isfinite(v)]
                    contrasts.append(dict(population="Holter_LOCO",cohort="macro",model=model,contrast=contrast,metric=name,delta=point[k],lo=np.quantile(v,.025),hi=np.quantile(v,.975),valid=len(v),**counts(d)))
    tag="zenodo" if zenodo is not None else "holter"
    pd.DataFrame(rows).to_csv(OUT/f"{tag}_prediction.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/f"{tag}_prediction_contrasts.csv",index=False)


def flow(d,tag):
    rows=[]
    for c in ["all"]+list(d.cohort.unique()):
        z=d if c=="all" else d[d.cohort==c]
        for status,s in [("all_eligible",z),("density_defined",z[z.d10.notna()])]:
            for h in [3240,3600]:
                rows.append(dict(cohort=c,population=status,horizon_min=h/60,**counts(s,h)))
    pd.DataFrame(rows).to_csv(OUT/f"{tag}_flow.csv",index=False)
    x=d.copy()
    for h in [3240,3600]:
        x[str(h)]=np.where(x.terminated&(x.remaining_sec<=h),"termination",np.where(~x.terminated&(x.remaining_sec<h),"censored","persistent"))
    x.groupby(["cohort","3240","3600"]).size().rename("episodes").reset_index().to_csv(OUT/f"{tag}_endpoint_transitions.csv",index=False)
    x[x.d10.notna()].groupby(["cohort","3240","3600"]).size().rename("episodes").reset_index().to_csv(OUT/f"{tag}_endpoint_transitions_defined.csv",index=False)


def primary():
    d=load(MAN/"manifest_holter_3cohort.parquet")
    assert len(d)==618 and d.patient_id.nunique()==201 and d.d10.notna().sum()==452
    flow(d,"holter")
    print("Holter population reconciled",flush=True)
    # Burden-only on all eligible episodes, with full follow-up.
    c,_,_=fitted(d,["b10"]);pd.DataFrame(estimates(c,"burden_all",d)).to_csv(OUT/"holter_burden_all_cox.csv",index=False)
    grouped_descriptives(d)
    print("Descriptive estimates completed",flush=True)
    assoc(d,"holter")
    print("Matched Cox completed",flush=True)
    prediction(d)
    print("Primary prediction completed",flush=True)


def external():
    d=load(MAN/"manifest_holter_3cohort.parquet")
    z=load(MAN/"manifest_zenodo_strict_gap10s.parquet")
    flow(z,"zenodo")
    assoc(z,"zenodo")
    prediction(d,z)
    print("Zenodo external completed",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="primary":primary()
    elif sys.argv[1]=="external":external()
