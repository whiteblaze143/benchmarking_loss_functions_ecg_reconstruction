"""Report population summaries and historical-window support from existing rhythm intervals."""
from analyze import *

def run(d,tag):
    rows=[]
    for cohort,g in d.groupby("cohort"):
        for population,x in [("eligible",g),("density_defined",g[g.d10.notna()])]:
            row=dict(cohort=cohort,population=population,**counts(x),density_defined=int(x.d10.notna().sum()),zero_burden=int((x.b10==0).sum()),density_ceiling=int((x.w6h_density>=1-1e-8).sum()))
            for v in ["w6h_burden","w6h_density"]:
                for q,label in [(0.25,"q1"),(0.5,"median"),(0.75,"q3")]:
                    row[v+"_"+label]=x[v].quantile(q)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/f"{tag}_measurement.csv",index=False)

def endpoint_sensitivity(d):
    rng=np.random.default_rng(20261219);rows=[]
    for c in ["all"]+COHORTS:
        x=d if c=="all" else d[d.cohort==c]
        for name,z in [("all_eligible",x),("density_defined",x[x.d10.notna()])]:
            z=z.reset_index(drop=True)
            p=km_curve(z,[3240,3600])
            bs=np.array([km_curve(z.iloc[boot_indices(z,rng)],[3240,3600]) for _ in range(500)])
            for i,h in enumerate([3240,3600]):
                rows.append(dict(cohort=c,population=name,horizon_min=h/60,**counts(z,h),probability=p[i],lo=np.quantile(bs[:,i],.025),hi=np.quantile(bs[:,i],.975)))
            diff=bs[:,1]-bs[:,0]
            rows.append(dict(cohort=c,population=name,horizon_min="difference_60_minus_54",episodes=len(z),patients=z.patient_id.nunique(),probability=p[1]-p[0],lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    pd.DataFrame(rows).to_csv(OUT/"holter_endpoint_km.csv",index=False)
    d=d.copy();d["b10_sq"]=(d.b10-5)**2
    rows=[]
    for model,cols in [("B_only",["b10"]),("B_zero_indicator",["b10","w6h_zero"]),("B_quadratic",["b10","b10_sq"])]:
        for h in [None,3240,3600]:
            c,_,_=fitted(d,cols,h);rows.extend(estimates(c,model,d,h))
    pd.DataFrame(rows).to_csv(OUT/"holter_burden_all_sensitivity.csv",index=False)

if __name__=="__main__":
    d=load(MAN/"manifest_holter_3cohort.parquet")
    run(d,"holter")
    endpoint_sensitivity(d)
    run(load(MAN/"manifest_zenodo_strict_gap10s.parquet"),"zenodo")
