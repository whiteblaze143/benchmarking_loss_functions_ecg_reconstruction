"""Independently check reference parity and accelerated vs lifelines estimates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local')
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from common import fitted,reference


def main():
    rows=[];results=pd.read_csv(BASE/'results/matched_associations.csv')
    ref=pd.concat([reference('holter',False),reference('zenodo',False)],ignore_index=True);q=pd.read_parquet(PRIVATE/'transition.parquet');assert len(ref)==len(q)
    assert (ref.episode_id==q.episode_id).all() and np.allclose(ref.remaining_sec,q.remaining_sec) and np.array_equal(ref.terminated,q.terminated)
    for population in ['Holter','Vilnius']:
        for definition in ['transition','sustained30','reconstructed30']:
            d=pd.read_parquet(PRIVATE/('matched_'+definition+'.parquet'));d=d[d.cohort.ne('ZENODO') if population=='Holter' else d.cohort.eq('ZENODO')].reset_index(drop=True)
            fit,_,_=fitted(d,['d10','b10']);hr=np.exp(fit.params_.d10);x=results.query('population==@population and definition==@definition and analysis=="density_burden"').hr.iloc[0];diff=abs(hr-x);assert diff<1e-5
            rows.append(dict(population=population,definition=definition,episodes=len(d),patients=d.patient_id.nunique(),lifelines_hr=hr,accelerated_hr=x,absolute_difference=diff))
    pd.DataFrame(rows).to_csv(BASE/'results/verification_lifelines.csv',index=False);print('original endpoint parity:',len(ref),'episodes; maximum independent HR difference',max(r['absolute_difference'] for r in rows))
if __name__=='__main__':main()
