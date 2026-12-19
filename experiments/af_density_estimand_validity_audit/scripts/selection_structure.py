"""Distinguish absent AF, single run and multiple prior runs in all eligible episodes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import reference,counts,fitted,km_prob


def main():
    rows=[];population=[]
    for name in ['holter','zenodo']:
        d=reference(name,False);d['has_af']=(d.w6h_runs>0).astype(float);d['multirun']=(d.w6h_runs>=2).astype(float);d['conditional_burden']=d.b10*d.has_af;d['conditional_density']=d.d10.fillna(0)*d.has_af;d['density_square']=(d.d10.fillna(0)-5)**2*d.multirun;d['conditional_density_multi']=(d.d10.fillna(0)-5)*d.multirun;d['conditional_burden_sq']=d.conditional_burden**2
        for label,z in [('all',d),('no_af',d[d.w6h_runs==0]),('single_run',d[d.w6h_runs==1]),('multiple_runs',d[d.w6h_runs>=2])]:population.append(dict(population=name,subset=label,**counts(z),km_60=km_prob(z),median_burden=z.w6h_burden.median(),median_density=z.w6h_density.median(),median_runs=z.w6h_runs.median()))
        specifications={'presence':['has_af'],'burden_presence':['has_af','conditional_burden'],'burden_quadratic':['has_af','conditional_burden','conditional_burden_sq'],'run_groups':['has_af','multirun','conditional_burden'],'multi_density':['has_af','multirun','conditional_burden','conditional_density_multi'],'multi_density_nonlinear':['has_af','multirun','conditional_burden','conditional_density_multi','density_square'],'duration_and_recency':['has_af','multirun','conditional_burden','conditional_density_multi','log_exact_last_dur','w6h_log_recency','w6h_log_runs','w6h_longest_share_fill']}
        for label,cols in specifications.items():
            try:
                c,_,_=fitted(d,cols)
                for v in cols:
                    if v not in c.params_:continue
                    s=c.summary.loc[v];rows.append(dict(population=name,model=label,feature=v,**counts(d),hr=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],p=s['p']))
            except Exception as exc:rows.append(dict(population=name,model=label,status=type(exc).__name__,**counts(d)))
    pd.DataFrame(rows).to_csv(BASE/'results/selection_structure_models.csv',index=False);pd.DataFrame(population).to_csv(BASE/'results/selection_structure_counts.csv',index=False)

if __name__=='__main__':main()
