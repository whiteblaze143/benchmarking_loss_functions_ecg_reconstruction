"""Fit cohort-stratified termination associations for rebuilt W/L/H risk sets."""
from pathlib import Path
import io
from contextlib import redirect_stdout, redirect_stderr
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

ROOT=Path(__file__).resolve().parents[3]
RES=ROOT/'experiments/af_density_temporal_scale/results'


def fit(df, covars):
    cols=covars+['T','E','patient_id','cohort']
    x=df[cols].replace([np.inf,-np.inf],np.nan).dropna().copy()
    if len(x)<15 or x.patient_id.nunique()<4 or x.E.sum()<5:
        return {'status':'unsupported','n_fit':len(x),'n_patients_fit':x.patient_id.nunique(),'n_events_fit':int(x.E.sum())}
    if any(x[c].std()<1e-9 for c in covars):
        return {'status':'no_variation','n_fit':len(x),'n_patients_fit':x.patient_id.nunique(),'n_events_fit':int(x.E.sum())}
    try:
        cph=CoxPHFitter(penalizer=1e-4)
        cph.fit(x,duration_col='T',event_col='E',strata=['cohort'],cluster_col='patient_id',robust=True)
        out={'status':'fit','n_fit':len(x),'n_patients_fit':x.patient_id.nunique(),'n_events_fit':int(x.E.sum()),
             'concordance':float(cph.concordance_index_)}
        for name in covars:
            if name in cph.params_.index:
                b=float(cph.params_[name]);se=float(cph.summary.loc[name,'se(coef)'])
                out.update({f'hr_{name}':float(np.exp(b)),f'lo_{name}':float(np.exp(b-1.96*se)),f'hi_{name}':float(np.exp(b+1.96*se)),f'p_{name}':float(cph.summary.loc[name,'p'])})
        try:
            buf=io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                cph.check_assumptions(x,p_value_threshold=0.01,show_plots=False)
            diag=buf.getvalue()
            out['ph_check']='flagged' if 'failed the non-proportional test' in diag else 'no_flag'
            out['ph_flagged_terms']='|'.join(sorted(set(__import__('re').findall(r"Variable '([^']+)' failed the non-proportional test",diag))))
        except Exception as e: out['ph_check']='diagnostic_failed_'+type(e).__name__
        return out
    except Exception as e:
        return {'status':'failed','n_fit':len(x),'n_patients_fit':x.patient_id.nunique(),'n_events_fit':int(x.E.sum()),'error':type(e).__name__}


def main():
    files=list(Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets').glob('riskset_W*_strict100.parquet'))+list(Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets').glob('riskset_W*_coverage95.parquet'))
    rows=[]
    for f in sorted(files):
        d=pd.read_parquet(f)
        parts=f.stem.replace('riskset_W','').split('_')
        w,l,h=map(int,[parts[0],parts[1][1:],parts[2][1:]])
        cov=f.stem.split('_')[-1]
        # event status was rebuilt for every horizon; derive at the prediction horizon here.
        d=d.copy(); d['T']=np.minimum(np.maximum(d.remaining_sec.astype(float),1e-3),h*60.0)
        d['E']=((d.terminated.astype(bool))&(d.remaining_sec<=h*60)).astype(int)
        d['censored']=((~d.terminated.astype(bool))&(d.remaining_sec<h*60)).astype(int)
        d['burden10']=pd.to_numeric(d.w6h_burden_full_window,errors='coerce')/0.10
        d['density10']=pd.to_numeric(d.w6h_density,errors='coerce')/0.10
        d['prevdur']=np.log1p(pd.to_numeric(d.exact_last_af_dur_sec,errors='coerce').fillna(0)/60)
        d['recovery']=np.log1p(pd.to_numeric(d.w6h_recency_sec,errors='coerce').fillna(0)/60)
        d['log_runs']=pd.to_numeric(d.w6h_log_runs,errors='coerce')
        d['longest_share']=pd.to_numeric(d.w6h_longest_share,errors='coerce')
        # density-defined models only; burden-only includes all eligible episodes.
        for cohort,g0 in d.groupby('cohort'):
            for model,covars in [('burden',['burden10']),('density',['density10']),('burden_density',['burden10','density10']),('history_adjusted',['burden10','density10','prevdur','recovery']),('conventional_history_adjusted',['burden10','density10','prevdur','recovery','log_runs','longest_share'])]:
                g=g0 if model=='burden' else g0[g0.density10.notna()]
                fitres=({'status':'measurement_only','n_fit':0,'n_patients_fit':0,'n_events_fit':0} if w==15 else fit(g,covars))
                rows.append({'W_min':w,'L_min':l,'H_min':h,'coverage':cov,'cohort':cohort,'model':model,
                    'n_eligible':len(g0),'n_patients_eligible':g0.patient_id.nunique(),'n_events_H':int(g0.E.sum()),
                    'n_controls_resolved':int(((g0.E==0)&(g0.censored==0)).sum()),'n_censored':int(g0.censored.sum()),
                    'n_density_defined':int(g0.density10.notna().sum()),**fitres})
    out=pd.DataFrame(rows)
    out.to_csv(RES/'timeframe_associations_cox.csv',index=False)
    print(out.groupby(['W_min','L_min','H_min','coverage','model','status']).size().to_string())

if __name__=='__main__':main()
