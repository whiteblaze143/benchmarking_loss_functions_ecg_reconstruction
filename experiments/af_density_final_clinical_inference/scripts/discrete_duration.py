"""Fixed five-minute risk intervals and a predictable elapsed-density interaction."""
import statsmodels.api as sm
from common import *


def main():
    rows=[]
    for population in ['holter','zenodo']:
        d=reference(population);periods=[]
        for r in d.itertuples():
            for start in np.arange(0.,14400.,300.):
                if r.remaining_sec<=start:break
                end=start+300
                if not r.terminated and r.remaining_sec<end:break
                event=int(r.terminated and r.remaining_sec<=end)
                elapsed=np.log1p((start+360)/3600)
                periods.append(dict(patient=r.patient_id,cohort=r.cohort,event=event,d10=r.d10,b10=r.b10,elapsed=elapsed,elapsed_squared=elapsed**2,density_elapsed=r.d10*elapsed))
        z=pd.DataFrame(periods);x=pd.concat([z[['d10','b10','elapsed','elapsed_squared','density_elapsed']],pd.get_dummies(z.cohort,drop_first=True,dtype=float)],axis=1)
        fit=sm.GLM(z.event,sm.add_constant(x),family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':z.patient})
        for feature in ['d10','density_elapsed','elapsed','elapsed_squared']:
            rows.append(dict(population=population,model='discrete_logit_fixed_5min_through_240',feature=feature,estimate=fit.params[feature],lo=fit.conf_int().loc[feature,0],hi=fit.conf_int().loc[feature,1],p=fit.pvalues[feature],periods=len(z),**counts(d)))
    p=OUT/'density_duration_interactions.csv';prev=pd.read_csv(p);prev=prev[prev.model!='discrete_logit_fixed_5min_through_240'];pd.concat([prev,pd.DataFrame(rows)],ignore_index=True).to_csv(p,index=False)

if __name__=='__main__':main()
