"""Matched W comparisons with three-Holter LOCO and held-out Zenodo validation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
from common_survival import LOCKED_ARMS,fit_model_state,predict_model_state
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_audit_v2/scripts'))
from importlib import import_module
metric=import_module('01_ipcw_audit_and_reeval')

OUT=ROOT/'experiments/af_density_temporal_scale/results/three_holter_window_validation.csv'
PRED_OUT=PRIVATE.parent/'three_holter_oof'
PRED_OUT.mkdir(parents=True,exist_ok=True)
HOLTER=['IRIDIA','LTAFDB','SHDB']
ARMS=['A1_Burden','A2_Burden_Density','A3_ConvHistory','A4_ConvHistory_Density','A5_ConvHistory_Pers','A6_Pers_Density']


def evaluate(d,p):
    if not np.isfinite(p).all():return np.nan,np.nan
    _,y,w=metric.corrected_ipcw_B_numpy(d.remaining_sec.to_numpy(float),d.terminated.to_numpy(int),3600)
    auc,brier,_=metric.fast_weighted_auroc_and_briers(y,w,p)
    return auc,brier


def main():
    rows=[]
    for coverage in ['strict100','coverage95']:
        ref=pd.read_parquet(PRIVATE/f'riskset_W360_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
        for w in [30,60,120,180,360,720,1440,2880,4320,5760,7200]:
            predictions=[]
            alt=pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{coverage}.parquet').set_index('episode_id',drop=False)
            ids=set(alt.index)&set(ref.index)
            ids=sorted(i for i in ids if pd.notna(alt.loc[i,'w6h_density']) and pd.notna(ref.loc[i,'w6h_density']))
            d=alt.loc[ids].reset_index(drop=True)
            fixed=ref.loc[ids].reset_index(drop=True).copy()
            fixed['alternative_burden']=d.w6h_burden_full_window.to_numpy(float)
            fixed['alternative_density']=d.w6h_density.to_numpy(float)
            base={'coverage':coverage,'W_min':w,'n_matched':len(d),'n_patients':d.patient_id.nunique()}
            for heldout in HOLTER+['ZENODO']:
                train_mask=d.cohort.isin([c for c in HOLTER if c!=heldout]);test_mask=d.cohort==heldout
                train=d[train_mask].reset_index(drop=True);test=d[test_mask].reset_index(drop=True)
                event=lambda x:int(((x.terminated==1)&(x.remaining_sec<=3600)).sum())
                ctrl=lambda x:int(((x.remaining_sec>3600)|((x.remaining_sec==3600)&(x.terminated==0))).sum())
                info={**base,'heldout_cohort':heldout,'n_train':len(train),'n_test':len(test),'n_test_patients':test.patient_id.nunique(),'n_test_cases':event(test),'n_test_controls':ctrl(test)}
                if len(train)<30 or train.patient_id.nunique()<8 or event(train)<5 or len(test)<10 or event(test)<2 or ctrl(test)<2:
                    rows.append({**info,'status':'unsupported'});continue
                for model in ['M03_RegDiscreteLogit','M17_LogisticHazard']:
                    specs=[(arm,d,LOCKED_ARMS[arm]) for arm in ARMS]+[
                        ('fixed6h_A5_plus_W_burden',fixed,LOCKED_ARMS['A5_ConvHistory_Pers']+['alternative_burden']),
                        ('fixed6h_A5_plus_W_burden_density',fixed,LOCKED_ARMS['A5_ConvHistory_Pers']+['alternative_burden','alternative_density'])]
                    for arm,features,cols in specs:
                        try:
                            tr=features[train_mask].reset_index(drop=True);te=features[test_mask].reset_index(drop=True)
                            state=fit_model_state(model,tr,cols,seed=2026,device='cpu',horizon=3600)
                            p,_=predict_model_state(state,te);auc,brier=evaluate(te,p)
                            rows.append({**info,'model':model,'arm':arm,'status':'fit' if np.isfinite(auc) else 'unsupported','auroc_ipcw':auc,'brier_ipcw':brier})
                            predictions.append(te[['episode_id','cohort','patient_id','remaining_sec','terminated']].assign(model=model,arm=arm,prediction=p))
                        except Exception as exc:rows.append({**info,'model':model,'arm':arm,'status':'failed','error':type(exc).__name__})
            pd.DataFrame(rows).to_csv(OUT,index=False)
            if predictions:pd.concat(predictions,ignore_index=True).to_parquet(PRED_OUT/f'W{w}_{coverage}.parquet',index=False)
            print(coverage,w,flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False)


if __name__=='__main__':main()
