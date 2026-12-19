"""Supplementary T7: matched multiscale density correlations in Zenodo."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'experiments/af_density_temporal_scale'
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
WINDOWS=[60,360,720,1440,2880]


def main():
    data={w:pd.read_parquet(PRIVATE/f'riskset_W{w}_L6_H60_coverage95.parquet').set_index('episode_id',drop=False) for w in WINDOWS}
    ids=set.intersection(*(set(d.index[(d.cohort=='ZENODO')&d.w6h_density.notna()]) for d in data.values()))
    ids=sorted(ids);base=data[360].loc[ids]
    x=pd.DataFrame(index=ids)
    for w in WINDOWS:x[f'D{w//60}h']=data[w].loc[ids,'w6h_density'].to_numpy(float)
    x['Burden6h']=base.w6h_burden_full_window.to_numpy(float)
    x['Run count']=base.w6h_runs.to_numpy(float)
    x['Recency']=base.w6h_recency_sec.to_numpy(float)
    x['Prior duration']=base.exact_last_af_dur_sec.to_numpy(float)
    x['Longest share']=base.w6h_longest_share.to_numpy(float)
    density=[f'D{w//60}h' for w in WINDOWS];features=['Burden6h','Run count','Recency','Prior duration','Longest share']
    matrices=[x[density].corr(),x[density+features].corr().loc[density,features]]
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    for ax,m,title in zip(axs,matrices,['Density across windows','Density versus conventional history']):
        im=ax.imshow(m.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm',aspect='equal')
        ax.set_xticks(range(len(m.columns)),m.columns,rotation=35,ha='right');ax.set_yticks(range(len(m.index)),m.index);ax.set_title(title)
        for i in range(len(m.index)):
            for j in range(len(m.columns)):
                v=m.iloc[i,j];ax.text(j,i,f'{v:.2f}' if np.isfinite(v) else '—',ha='center',va='center',fontsize=8,color='black')
    fig.suptitle(f'T7 supplement. Zenodo matched multiscale sample: {len(x)} episodes, {base.patient_id.nunique()} patients\nAt least 95% known rhythm; retrospective, density defined at all five windows')
    fig.subplots_adjust(left=.08,right=.87,bottom=.2,top=.78,wspace=.35)
    cax=fig.add_axes([.90,.25,.018,.45]);fig.colorbar(im,cax=cax,label='Pearson correlation')
    F=BASE/'figures';fig.savefig(F/'T7B_multiscale_redundancy.pdf',bbox_inches='tight');fig.savefig(F/'T7B_multiscale_redundancy.png',dpi=600,bbox_inches='tight');plt.close(fig)
    rows=[]
    for m,label in zip(matrices,['density_by_density','density_by_history']):
        for a in m.index:
            for b in m.columns:rows.append({'analysis':label,'feature_a':a,'feature_b':b,'pearson_correlation':m.loc[a,b],'n_episodes':len(x),'n_patients':base.patient_id.nunique(),'cohort':'ZENODO','coverage':'coverage95'})
    pd.DataFrame(rows).to_csv(BASE/'results/multiscale_redundancy.csv',index=False)
    print(f'wrote multiscale redundancy for {len(x)} episodes from {base.patient_id.nunique()} patients')


if __name__=='__main__':main()
