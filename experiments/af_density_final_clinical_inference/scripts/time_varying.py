"""Predictable risk-set elapsed-duration interaction with clustered Cox inference."""
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from common import *


def main():
    rows=[];diagnostics=[];cuts=[0.,300.,600.,1200.,1800.,3600.,7200.,14400.,1e9]
    for population in ['holter','zenodo']:
        d=reference(population);c,x,cols=fitted(d,['d10','b10'])
        ph=proportional_hazard_test(c,x,time_transform='rank').summary
        for feature,r in ph.iterrows():diagnostics.append(dict(population=population,feature=feature,test_statistic=r.test_statistic,p=r.p))
        grid=[]
        for r in d.itertuples():
            for a,b in zip(cuts[:-1],cuts[1:]):
                if r.remaining_sec<=a:break
                grid.append(dict(cohort=r.cohort,patient_id=r.patient_id,start=a,stop=min(b,r.remaining_sec),E=int(r.terminated and r.remaining_sec<=b),d10=r.d10,b10=r.b10,density_elapsed=r.d10*np.log1p(a/3600)))
        risk=pd.DataFrame(grid);fit=CoxPHFitter(penalizer=.0001).fit(risk,'stop','E',entry_col='start',strata=['cohort'],cluster_col='patient_id',robust=True)
        for feature in ['d10','density_elapsed']:
            r=fit.summary.loc[feature];rows.append(dict(population=population,model='predictable_time_varying_cox',feature=feature,estimate=r['coef'],lo=r['coef lower 95%'],hi=r['coef upper 95%'],p=r.p,**counts(d)))
    p=OUT/'density_duration_interactions.csv';previous=pd.read_csv(p);previous=previous[previous.model!='predictable_time_varying_cox'];pd.concat([previous,pd.DataFrame(rows)],ignore_index=True).to_csv(p,index=False);pd.DataFrame(diagnostics).to_csv(OUT/'density_ph_diagnostics.csv',index=False)

if __name__=='__main__':main()
