"""Detailed exact matched 6h vs 24h Vilnius analysis, independently reconstructed."""
from common import *
from window_audit import prepare, match, PRIVATE, paired
from fast_cox import Cox


def run():
    raw=pd.read_parquet(PRIVATE/'final_window_features.parquet');d=prepare(raw[(raw.cohort=='ZENODO')&(raw.coverage>=.95-1e-9)],'mixed');d=d[d.d10.notna()];a,b=match(d[d.window_hours==24],d[d.window_hours==6]);assert len(a)==138 and a.patient_id.nunique()==13
    z=a.copy();z['d24']=a.d10;z['d6']=b.d10;z['b24']=a.b10;z['b6']=b.b10
    history=[v for v in HISTORY if v not in ['b10','has_prior_af']]
    for v in history:z[v+'_6']=b[v];z[v+'_24']=a[v]
    models={'6h_burden':['d6','b6'],'24h_burden':['d24','b24'],'joint':['d24','d6','b24','b6'],'24h_add_to_6h':['d24','d6','b6'],'6h_add_to_24h':['d6','d24','b24']}
    for window in [6,24]:
        for history_window in [6,24]:models[f'{window}h_density_history_{history_window}h']=[f'd{window}',f'b{window}']+[v+f'_{history_window}' for v in history]
    rows=[];influence=[]
    for name,cols in models.items():
        c,_,_=fitted(z,cols);rows.extend(estimates(c,name,z));
        for pt in z.patient_id.unique():
            x=z[z.patient_id!=pt]
            try:
                m,_,_=fitted(x,cols)
                for feature in cols[:2]:
                    if feature.startswith('d'):influence.append(dict(model=name,feature=feature,hr=np.exp(m.params_[feature])))
            except Exception:continue
    pd.DataFrame(rows).to_csv(OUT/'vilnius_24h_model_variants.csv',index=False)
    pd.DataFrame(influence).groupby(['model','feature']).hr.agg(min='min',median='median',max='max',valid='count').reset_index().to_csv(OUT/'vilnius_24h_loo.csv',index=False)
    pd.DataFrame(paired(a,b,.95,24,'ZENODO',draws=2000)).to_csv(OUT/'vilnius_24h_paired_primary.csv',index=False)
    print('24h independent reassessment complete',flush=True)


if __name__=='__main__':run()
