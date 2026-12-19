"""Refit within the previously specified coarse empirical support population."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
BASE=Path(__file__).resolve().parents[1]; ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import reference,patient_groups,bootstrap_sample
from absolute_probabilities import prepare
from fast_cox import Cox


def main():
    rows=[]; observed=[]
    for population in ['holter','zenodo']:
        d=reference(population);matrices,codes,_,_,support,_=prepare(d);mask=support['0.50_to_0.90'];restricted=d.loc[mask].reset_index(drop=True);rechecked=prepare(restricted)[4]['0.50_to_0.90']; groups=patient_groups(d)
        for model,x in matrices.items():
            for mode in ['full','standardize_supported','refit_supported']:
                fitmask=mask if mode=='refit_supported' else np.ones(len(d),bool);target=mask if mode!='full' else np.ones(len(d),bool)
                try:
                    fit=Cox(x[fitmask],d.remaining_sec.to_numpy()[fitmask],d.terminated.to_numpy(bool)[fitmask],codes[fitmask]); p=fit.standardized(x[target],codes[target],[3600],[5.,9.])[0]; point=p[1]-p[0]; samples=[]
                    for rep in range(500):
                        ix,_=bootstrap_sample(groups,rep);train=ix[mask[ix]] if mode=='refit_supported' else ix
                        try:
                            f=Cox(x[train],d.remaining_sec.to_numpy()[train],d.terminated.to_numpy(bool)[train],codes[train]); pp=f.standardized(x[target],codes[target],[3600],[5.,9.])[0];samples.append(pp[1]-pp[0])
                        except (ValueError,np.linalg.LinAlgError):continue
                    rows.append(dict(population=population,model=model,mode=mode,fit_episodes=int(fitmask.sum()),fit_patients=d.loc[fitmask,'patient_id'].nunique(),target_episodes=int(target.sum()),target_patients=d.loc[target,'patient_id'].nunique(),rechecked_support_episodes=int(rechecked.sum()),rechecked_support_patients=restricted.loc[rechecked,'patient_id'].nunique(),p50=p[0],p90=p[1],difference=point,lo=np.quantile(samples,.025),hi=np.quantile(samples,.975),valid=len(samples)))
                except (ValueError,np.linalg.LinAlgError) as e:rows.append(dict(population=population,model=model,mode=mode,status=str(e)))
        d['burden_group']=pd.cut(d.w6h_burden,[0,.25,.5,.75,1.01],include_lowest=True);d['density_group']=pd.cut(d.w6h_density,[0,.4,.6,.8,.95,1.001],include_lowest=True)
        for (b,v),z in d.groupby(['burden_group','density_group'],observed=True):
            km=KaplanMeierFitter().fit(z.remaining_sec,event_observed=z.terminated);observed.append(dict(population=population,burden=str(b),density=str(v),episodes=len(z),patients=z.patient_id.nunique(),events_60=int(((z.remaining_sec<=3600)&z.terminated).sum()),censored_before_60=int(((z.remaining_sec<3600)&~z.terminated).sum()),termination_km_60=1-km.predict(3600)))
    pd.DataFrame(rows).to_csv(BASE/'results/probability_support_refits.csv',index=False);pd.DataFrame(observed).to_csv(BASE/'results/observed_probability_strata.csv',index=False)
if __name__=='__main__':main()
