"""Matched regularized multiscale prediction with burden and history controls."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
sys.path.insert(0,str(Path(__file__).parent))
pred=importlib.import_module('03_predict_timeframe_sweep')
OUT=ROOT/'experiments/af_density_temporal_scale/results/multiscale_prediction.csv'


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        windows=[60,180,360,720,1440,2880]
        cache={w:pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False) for w in windows}
        for name,scales in [('1h_6h',[60,360]),('3h_24h',[180,1440]),('6h_48h',[360,2880]),('all_five',[60,360,720,1440,2880])]:
            ids=set.intersection(*(set(cache[w].index[cache[w].w6h_density.notna()]) for w in scales))
            d=cache[360].loc[sorted(ids)].copy() if 360 in scales else cache[scales[0]].loc[sorted(ids)].copy()
            # Long-window comparisons are Zenodo-only internal validation; other cohorts have too few patients.
            mode='four_cohort_LOCO' if max(scales)<=360 else 'ZENODO_internal_patient_grouped'
            if mode!='four_cohort_LOCO':d=d[d.cohort=='ZENODO'].copy()
            for w in scales:
                d[f'burden_{w}']=cache[w].loc[d.index,'w6h_burden_full_window'].to_numpy(float)
                d[f'density_{w}']=cache[w].loc[d.index,'w6h_density'].to_numpy(float)
            d=d.reset_index(drop=True)
            t=np.maximum(d.remaining_sec.to_numpy(float),1e-3);e=d.terminated.to_numpy(int);patients=d.patient_id.to_numpy()
            cases=int(((e==1)&(t<=3600)).sum());controls=int(((t>3600)|((t==3600)&(e==0))).sum())
            info={'coverage':coverage,'scale_set':name,'validation':mode,'n_episodes':len(d),'n_patients':d.patient_id.nunique(),'cases':cases,'controls':controls}
            if len(d)<30 or d.patient_id.nunique()<8 or cases<5 or controls<5:
                rows.append({**info,'status':'unsupported'});continue
            burden=[f'burden_{w}' for w in scales];density=[f'density_{w}' for w in scales]
            d['density_delta']=d[density[0]]-d[density[-1]]
            groups=patients
            folds=[]
            if mode=='four_cohort_LOCO':
                for c in ['IRIDIA','LTAFDB','SHDB','ZENODO']:
                    test=np.flatnonzero(d.cohort.to_numpy()==c);train=np.flatnonzero(d.cohort.to_numpy()!=c)
                    if len(test)==0:folds=[];break
                    folds.append((train,test))
            else:folds=list(GroupKFold(n_splits=5).split(d,groups=groups))
            if not folds:rows.append({**info,'status':'unsupported'});continue
            _,y,weights=pred.compute_ipcw_weights(t,e,3600)
            for model in pred.MODELS:
                predictions={}
                specs=[('history_and_burdens',LOCKED_ARMS['A5_ConvHistory_Pers']+burden),
                       ('plus_all_densities',LOCKED_ARMS['A5_ConvHistory_Pers']+burden+density),
                       ('plus_density_difference',LOCKED_ARMS['A5_ConvHistory_Pers']+burden+['density_delta'])]
                for arm,cols in specs:
                    p=np.full(len(d),np.nan);error=''
                    for tr,te in folds:
                        try:
                            state=fit_model_state(model,d.iloc[tr].reset_index(drop=True),cols,seed=2026,device='cpu',horizon=3600)
                            p[te],_=predict_model_state(state,d.iloc[te].reset_index(drop=True))
                        except Exception as exc:error=type(exc).__name__;break
                    auc,brier=pred.score(y,weights,p);predictions[arm]=p
                    rows.append({**info,'model':model,'arm':arm,'status':'fit' if np.isfinite(auc) else 'failed','error':error,'pooled_auroc':auc,'ipcw_brier':brier})
                    if arm!='history_and_burdens' and np.isfinite(p).all() and np.isfinite(predictions['history_and_burdens']).all():
                        p0=predictions['history_and_burdens'];lo,hi,n=pred.patient_bootstrap_delta(t,e,3600,p0,p,patients)
                        rows[-1].update({'delta_auc':auc-pred.score(y,weights,p0)[0],'delta_ci_lo':lo,'delta_ci_hi':hi,'n_boot_valid':n})
            pd.DataFrame(rows).to_csv(OUT,index=False)
            print(coverage,name,'done',flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
