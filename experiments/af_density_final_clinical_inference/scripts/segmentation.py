"""Historical-only versus full-sequence minimum-duration and confirmed-gap sensitivity."""
from concurrent.futures import ProcessPoolExecutor
from common import *
from timelines import read_timelines,coalesce,extension,PRIVATE,exact_density
from window_audit import density_of, prepare, fit_density

THRESHOLDS=[0,10,30,60,120,300,360]
GAPS=[0,5,10,30,60,120,300]


def merge_known(intervals,minimum,gap):
    out=[]
    for s,e,r in intervals:
        label='nonAF' if r=='AF' and e-s<minimum else r
        if out and out[-1][2]==label:out[-1]=(out[-1][0],e,label)
        else:out.append((s,e,label))
    if gap:
        for j in range(1,len(out)-1):
            if out[j][2]=='nonAF' and out[j-1][2]==out[j+1][2]=='AF' and out[j][1]-out[j][0]<=gap:out[j]=(*out[j][:2],'AF')
        collapsed=[]
        for s,e,r in out:
            if collapsed and collapsed[-1][2]==r:collapsed[-1]=(collapsed[-1][0],e,r)
            else:collapsed.append((s,e,r))
        out=collapsed
    return out


def reconstruct(task):
    minimum,gap,strategy=task;rows=[]
    for (cohort,patient,record),intervals in records:
        modified=merge_known(intervals,minimum,gap)
        indices=intervals if strategy=='historical_only' else modified
        start=intervals[0][0]
        for i,(onset,offset,r) in enumerate(indices):
            if r!='AF' or i==0 or indices[i-1][2]!='nonAF' or offset-onset<=360:continue
            for w,coverage in [(6,1.),(24,.95)]:
                length=w*3600;t0=onset-length
                if t0<start-1e-6:continue
                # For historical-only merging, truncate at onset before recoding/bridging so that the index run cannot bridge an earlier gap.
                hist=[]
                source=intervals if strategy=='historical_only' else modified
                for s,e,label in source:
                    if s>=onset:break
                    if e>t0:hist.append((s,e if e<=onset else onset,label))
                if strategy=='historical_only':hist=merge_known(hist,minimum,gap)
                spans=[(max(s,t0)-t0,min(e,onset)-t0,label) for s,e,label in hist if min(e,onset)>max(s,t0)]
                known=sum(e-s for s,e,label in spans if label!='unknown')
                if known/length<coverage-1e-9:continue
                af=[(s,e) for s,e,label in spans if label=='AF'];burden,density,n,share,recency=density_of(af,length)
                rows.append(dict(cohort=cohort,patient_id=f'{cohort}:{patient}',recording_id=f'{cohort}:{record}',remaining_sec=offset-onset-360,terminated=i+1<len(indices) and indices[i+1][2]=='nonAF',w6h_burden=burden*length/known,w6h_density=density,w6h_runs=n,b10=10*burden*length/known,d10=10*density,T=offset-onset-360,E=int(i+1<len(indices) and indices[i+1][2]=='nonAF'),window_hours=w))
    d=pd.DataFrame(rows);out=[]
    for (w,cohort),z in d.groupby(['window_hours','cohort']):
        x=z[z.d10.notna()];out.append(dict(minimum_af_sec=minimum,merge_gap_sec=gap,strategy=strategy,window_hours=w,cohort=cohort,eligible=len(z),**counts(x),median_density=x.w6h_density.median(),ceiling_fraction=(x.w6h_density>=1-1e-8).mean(),**fit_density(x,['d10','b10'])))
    for w,z in d[d.cohort!='ZENODO'].groupby('window_hours'):
        x=z[z.d10.notna()];out.append(dict(minimum_af_sec=minimum,merge_gap_sec=gap,strategy=strategy,window_hours=w,cohort='Holter',eligible=len(z),**counts(x),median_density=x.w6h_density.median(),ceiling_fraction=(x.w6h_density>=1-1e-8).mean(),**fit_density(x,['d10','b10'])))
    print(strategy,minimum,gap,flush=True);return out


def main():
    global records
    records=[(key,coalesce(g)) for key,g in read_timelines().groupby(['cohort','patient','record'])]
    tasks=[(m,0,s) for m in THRESHOLDS for s in ['historical_only','full_sequence']]+[(0,g,s) for g in GAPS[1:] for s in ['historical_only','full_sequence']]
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(reconstruct,tasks):rows.extend(batch)
    pd.DataFrame(rows).to_csv(OUT/'segmentation_sensitivity.csv',index=False)
    base=[]
    enriched=pd.read_parquet('/data/mithunmanivannan/datasets/zenodo_23921320/spitaler_aligned_local/spitaler_enriched_manifest.parquet',columns=['episode_id','prior_dur_complete_flag']).set_index('episode_id')
    for pop in ['holter','zenodo']:
        d=reference(pop);filters={'all':np.ones(len(d),bool),'at_least_two':d.w6h_runs>=2,'at_least_three':d.w6h_runs>=3,'at_least_five':d.w6h_runs>=5,'below_one':d.w6h_density<1-1e-8,'below_0.99':d.w6h_density<=.99,'prior_boundary_observed':d.episode_id.map(enriched.prior_dur_complete_flag).fillna(False).astype(bool)}
        for name,mask in filters.items():
            z=d[mask];base.append(dict(population=pop,subset=name,**counts(z),**fit_density(z,['d10','b10'])))
    pd.DataFrame(base).to_csv(OUT/'density_ceiling_sensitivity.csv',index=False)


if __name__=='__main__':main()
