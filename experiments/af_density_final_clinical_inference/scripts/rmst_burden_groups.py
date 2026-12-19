"""Paired RMST differences within predefined burden strata."""
from common import *
from duration import km_rmst,TAUS


def main():
    rows=[]
    for pop in ['holter','zenodo']:
        d=reference(pop);d['burden_group']=pd.cut(d.w6h_burden,[-1e-9,.25,.5,.75,1.000001],labels=['0–25%','25–50%','50–75%','75–100%'])
        for group,z in d.groupby('burden_group',observed=True):
            z=z.reset_index(drop=True);high=z.w6h_density.to_numpy()>=.75;time=z.remaining_sec.to_numpy();event=z.terminated.to_numpy(bool);groups=patient_groups(z);lo=z[~high];hi=z[high]
            base=dict(population=pop,burden_group=str(group),episodes=len(z),patients=z.patient_id.nunique(),low_episodes=len(lo),low_patients=lo.patient_id.nunique(),high_episodes=len(hi),high_patients=hi.patient_id.nunique())
            def contrast(idx):
                a=idx[high[idx]];b=idx[~high[idx]]
                if len(a)==0 or len(b)==0:return np.full(3,np.nan)
                return np.array([km_rmst(time[a],event[a],h)-km_rmst(time[b],event[b],h) for h in TAUS])
            if min(base['low_patients'],base['high_patients'])<3:
                rows.extend(dict(**base,horizon_min=h/60,status='unsupported') for h in TAUS);continue
            point=contrast(np.arange(len(z)));bs=np.asarray([contrast(bootstrap_sample(groups,r)[0]) for r in range(1000)])
            for i,h in enumerate(TAUS):rows.append(dict(**base,horizon_min=h/60,status='fit',difference_min=point[i],lo=np.nanquantile(bs[:,i],.025),hi=np.nanquantile(bs[:,i],.975),valid=np.isfinite(bs[:,i]).sum()))
    pd.DataFrame(rows).to_csv(OUT/'rmst_burden_matched_groups.csv',index=False)

if __name__=='__main__':main()
