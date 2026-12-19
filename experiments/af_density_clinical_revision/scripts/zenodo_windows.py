"""Zenodo-only lookback sensitivity on natural and exact matched episode sets."""
from analyze import *


def summarize(d, coverage, w, population):
    defined=d[d.d10.notna()]
    return dict(coverage=coverage,W_hours=w/60,population=population,**counts(d),defined=len(defined),
                defined_patients=defined.patient_id.nunique(),undefined=len(d)-len(defined),coverage_median=d.historical_coverage.median(),
                coverage_min=d.historical_coverage.min(),density_median=defined.w6h_density.median(),ceiling=int((defined.w6h_density>=1-1e-8).sum()),
                burden_median=d.w6h_burden.median())


def grouped_predict(d, model):
    d=d.reset_index(drop=True)
    result={}
    if d.patient_id.nunique()<8 or len(d)<30 or counts(d)["events"]<5 or counts(d)["controls"]<5:return None
    for arm in ["A5_ConvHistory_Pers","A6_Pers_Density"]:
        p=np.full(len(d),np.nan)
        for tr,te in GroupKFold(5).split(d,groups=d.patient_id):
            try:
                state=fit_model_state(model,d.iloc[tr].reset_index(drop=True),LOCKED_ARMS[arm],seed=2026,device="cpu",horizon=3600)
                p[te],_=predict_model_state(state,d.iloc[te].reset_index(drop=True))
            except Exception:return None
        if not np.isfinite(p).all():return None
        result[arm]=p
    return result


def main():
    descriptors=[]; associations=[]; contrasts=[]; predictions=[]
    for cov in ["strict100","coverage95"]:
        reference=load(RISK/f"riskset_W360_L6_H60_{cov}.parquet").query("cohort=='ZENODO'").set_index("episode_id")
        for w in [60,180,360,720,1440,2880,4320]:
            natural=load(RISK/f"riskset_W{w}_L6_H60_{cov}.parquet").query("cohort=='ZENODO'").set_index("episode_id")
            descriptors.append(summarize(natural,cov,w,"natural"))
            ids=sorted(set(reference.index[reference.d10.notna()])&set(natural.index[natural.d10.notna()]))
            alt=natural.loc[ids].reset_index(drop=True);ref=reference.loc[ids].reset_index(drop=True)
            assert np.allclose(alt.remaining_sec,ref.remaining_sec)
            assert (alt.terminated.to_numpy()==ref.terminated.to_numpy()).all()
            descriptors.append(summarize(alt,cov,w,"matched_density_defined"))
            for pop,d in [("natural",natural[natural.d10.notna()].reset_index(drop=True)),("matched_alt",alt),("matched_6h",ref)]:
                for model in ["M3","M5"]:
                    base=dict(coverage=cov,W_hours=w/60,population=pop,model=model,**counts(d))
                    if len(d)<30 or d.patient_id.nunique()<8 or d.terminated.sum()<10:
                        associations.append(dict(**base,status="unsupported"));continue
                    try:
                        c,_,_=fitted(d,MODELS[model])
                        s=c.summary.loc["d10"];associations.append(dict(**base,status="fit",hr=s["exp(coef)"],lo=s["exp(coef) lower 95%"],hi=s["exp(coef) upper 95%"]))
                    except Exception as exc:associations.append(dict(**base,status=type(exc).__name__))
                for model in ["M03_RegDiscreteLogit","M17_LogisticHazard"]:
                    result=grouped_predict(d,model)
                    base=dict(coverage=cov,W_hours=w/60,population=pop,model=model,**counts(d))
                    if result is None:predictions.append(dict(**base,status="unsupported"));continue
                    p0,p1=result.values()
                    delta=score(d,p1)-score(d,p0);rng=np.random.default_rng(20261219);bs=[]
                    for _ in range(500):
                        idx=boot_indices(d,rng);bs.append(score(d.iloc[idx],p1[idx])-score(d.iloc[idx],p0[idx]))
                    bs=np.asarray(bs)
                    predictions.append(dict(**base,status="fit",auroc_base=score(d,p0)[0],auroc_density=score(d,p1)[0],delta_auc=delta[0],auc_lo=np.nanquantile(bs[:,0],.025),auc_hi=np.nanquantile(bs[:,0],.975),delta_brier=delta[1],brier_lo=np.nanquantile(bs[:,1],.025),brier_hi=np.nanquantile(bs[:,1],.975)))
            # Joint coefficient comparison: both burdens and both densities, exact same outcomes.
            base=dict(coverage=cov,W_hours=w/60,**counts(alt))
            if w==360 or len(alt)<30 or alt.patient_id.nunique()<8 or alt.terminated.sum()<10:
                contrasts.append(dict(**base,status="reference" if w==360 else "unsupported"));continue
            alt["b6"]=ref.b10;alt["d6"]=ref.d10
            cols=["b10","d10","b6","d6"]
            try:
                c,_,_=fitted(alt,cols);delta=c.params_.d10-c.params_.d6
                rng=np.random.default_rng(20261219);bs=[]
                for _ in range(300):
                    x=alt.iloc[boot_indices(alt,rng)].reset_index(drop=True)
                    try:
                        m,_,_=fitted(x,cols,robust=False);bs.append(m.params_.d10-m.params_.d6)
                    except Exception:pass
                contrasts.append(dict(**base,status="fit",hr_alt=np.exp(c.params_.d10),hr_6h=np.exp(c.params_.d6),coefficient_diff=delta,lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),valid=len(bs),density_correlation=alt.d10.corr(alt.d6)))
            except Exception as exc:contrasts.append(dict(**base,status=type(exc).__name__))
            print(cov,w,flush=True)
    for name,rows in [("window_eligibility",descriptors),("window_associations",associations),("window_direct_contrasts",contrasts),("window_prediction",predictions)]:
        pd.DataFrame(rows).to_csv(OUT/f"zenodo_{name}.csv",index=False)

if __name__=="__main__":main()
