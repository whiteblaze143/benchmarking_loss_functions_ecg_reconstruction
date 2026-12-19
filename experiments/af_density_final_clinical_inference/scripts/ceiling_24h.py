"""Matched six-/24-hour saturation sensitivity in Vilnius."""
from common import *
from window_audit import prepare,match,PRIVATE,fit_density


def main():
    raw=pd.read_parquet(PRIVATE/'final_window_features.parquet');d=prepare(raw[(raw.cohort=='ZENODO')&(raw.coverage>=.95-1e-9)&raw.window_hours.isin([6,24])],'mixed');d=d[d.d10.notna()];a,b=match(d[d.window_hours==24],d[d.window_hours==6]);rows=[]
    for label,predicate in [('all',lambda z:z.d10.notna()),('at_least_two',lambda z:z.w6h_runs>=2),('at_least_three',lambda z:z.w6h_runs>=3),('at_least_five',lambda z:z.w6h_runs>=5),('below_one',lambda z:z.w6h_density<1-1e-8),('below_0.99',lambda z:z.w6h_density<=.99)]:
        keep=predicate(a)&predicate(b)
        for window,z in [(6,b[keep]),(24,a[keep])]:
            for model in ['M3','M5']:rows.append(dict(subset=label,window_hours=window,model=model,**counts(z),**fit_density(z,MODELS[model])))
    pd.DataFrame(rows).to_csv(OUT/'vilnius_matched_ceiling_sensitivity.csv',index=False)

if __name__=='__main__':main()
