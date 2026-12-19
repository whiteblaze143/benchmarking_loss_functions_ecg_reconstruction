"""Discrimination orientation, pooled versus macro and equal-patient weighting."""
from common import *
from prediction_final import prep,predict,MODELS_P,ARMS,summarize,metrics,torch
from sklearn.metrics import roc_auc_score


def main():
    torch.set_num_threads(1);rows=[]
    for population,defined in [('eligible',False),('defined',True)]:
        h=prep(reference('holter',defined));z=prep(reference('zenodo',defined))
        for model in MODELS_P:
            arm_predictions={a:np.full(len(h),np.nan) for a in ARMS}
            for cohort in COHORTS:
                mask=h.cohort==cohort;te=h[mask];tr=h[~mask];p=predict(model,tr,te,ARMS)
                for arm,val in p.items():arm_predictions[arm][mask]=val
            for label,d,p in [('Holter_pooled',h,arm_predictions),('Vilnius_external',z,predict(model,h,z,ARMS))]:
                _,y,w=metrics.corrected_ipcw_B_numpy(d.remaining_sec.to_numpy(float),d.terminated.to_numpy(int),3600)
                weights=w/d.groupby('patient_id').patient_id.transform('size').to_numpy();weights=np.asarray(weights)
                for arm,values in p.items():
                    assert np.isfinite(values).all() and np.all((values>=0)&(values<=1));s=summarize(d,values);a=roc_auc_score(y,values,sample_weight=weights) if len(np.unique(y[weights>0]))>1 else np.nan
                    rows.append(dict(population=population,validation=label,model=model,arm=arm,**counts(d),**s,equal_patient_auc=a))
    pd.DataFrame(rows).to_csv(OUT/'prediction_pooled_and_patient_weighted.csv',index=False)
    print('diagnostic prediction metrics complete',flush=True)

if __name__=='__main__':main()
