"""Figures T1-T7: exploratory temporal-scale eligibility, associations and prediction."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'experiments/af_density_temporal_scale'
R=BASE/'results'; F=BASE/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})


def save(fig,name):
    fig.tight_layout(w_pad=3);fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=600,bbox_inches='tight');plt.close(fig)


def err(ax,x,y,lo,hi,**kw):
    m=np.isfinite(x)&np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi)
    if np.any(m):ax.errorbar(x[m],y[m],yerr=[y[m]-lo[m],hi[m]-y[m]],capsize=2,**kw)


def main():
    meas=pd.read_csv(R/'measurement_audit.csv');a=pd.read_csv(R/'natural_matched_associations.csv')
    wb=pd.read_csv(R/'within_between_timeframe.csv');p=pd.read_csv(R/'timeframe_prediction_m03_m17.csv')
    assoc=pd.read_csv(R/'timeframe_associations_cox.csv');rob=pd.read_csv(R/'patient_stratified_robustness.csv')
    e=pd.read_csv(R/'timeframe_eligibility_summary.csv')

    fig,axs=plt.subplots(1,2,figsize=(10,4));
    for cov in ['strict100','coverage95']:
        g=meas[meas.coverage==cov].groupby('W_min',as_index=False).agg(n=('n_episodes','sum'),defined=('n_density_defined','sum'),ceil=('n_density_ceiling','sum'))
        axs[0].plot(g.W_min/60,g.n,'o-',label=f'{cov}: eligible');axs[0].plot(g.W_min/60,g.defined,'s--',label=f'{cov}: density defined')
        axs[1].plot(g.W_min/60,100*g.ceil/g.defined,'o-',label=cov)
    for ax in axs:ax.set_xscale('log');ax.set_xlabel('Historical window W (hours)');ax.grid(alpha=.2)
    axs[0].set_ylabel('Episodes, four cohorts combined');axs[0].legend(frameon=False,fontsize=7)
    axs[1].set_ylabel('Density at ceiling (% of defined)');axs[1].legend(frameon=False,fontsize=7)
    fig.suptitle('T1. Measurement support and ceiling; strict vs ≥95% known rhythm');save(fig,'T1_eligibility_coverage_ceiling')

    fig,ax=plt.subplots(figsize=(8,4.8))
    for name,label in [('natural','Natural eligibility'),('matched_to_6h','Matched to 6-hour density')]:
        g=a[(a.coverage=='strict100')&(a.population==name)&(a.status=='fit')].sort_values('W_min');
        x=g.W_min.to_numpy(float)/60;y=g.hr_density10.to_numpy(float);lo=g.lo_density10.to_numpy(float);hi=g.hi_density10.to_numpy(float)
        err(ax,x,y,lo,hi,fmt='o-',label=label)
        for xx,yy,n in zip(x,y,g.n_episodes):ax.annotate(str(n),(xx,yy),xytext=(0,6),textcoords='offset points',ha='center',fontsize=6)
    ax.axhline(1,color='gray',ls='--');ax.set_xscale('log');ax.set_xlabel('Historical window W (hours)');ax.set_ylabel('HR per 10-point density increase');ax.grid(alpha=.2);ax.legend(frameon=False)
    ax.set_title('T2. Burden-adjusted Cox associations; strict coverage\nCohort-stratified; patient-clustered 95% CI; labels: episodes');save(fig,'T2_density_hr_natural_matched')

    fig,ax=plt.subplots(figsize=(8,4.8));g=wb[(wb.coverage=='strict100')&(wb.L_min==6)&(wb.H_min==60)&(wb.model=='burden_density')&(wb.status=='fit')].sort_values('W_min')
    for name,label in [('density_within','Within patient'),('density_mean','Between patients')]:
        x=g.W_min.to_numpy(float)/60;y=g['hr_'+name].to_numpy(float);lo=g['lo_'+name].to_numpy(float);hi=g['hi_'+name].to_numpy(float)
        err(ax,x,y,lo,hi,fmt='o-',label=label)
    for xx,yy,n in zip(g.W_min/60,g.hr_density_within,g.n_patients):ax.annotate(str(n),(xx,yy),xytext=(0,6),textcoords='offset points',fontsize=6)
    ax.axhline(1,color='gray',ls='--');ax.set_xscale('log');ax.set_xlabel('W (hours)');ax.set_ylabel('HR per 10-point density increase');ax.set_title('T3. Within/between, burden-adjusted; strict four-cohort sample\nPatient-clustered 95% CI; labels: patients');ax.grid(alpha=.2);ax.legend(frameon=False);save(fig,'T3_within_between')

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for model,g in p[(p.coverage=='strict100')&(p.L_min==6)&(p.H_min==60)&p.model.notna()].groupby('model'):
        x=g[g.arm=='A6_Pers_Density'].sort_values('W_min');b=g[g.arm=='A5_ConvHistory_Pers'].set_index('W_min');x=x[x.W_min.isin(b.index)]
        xx=x.W_min.to_numpy(float)/60;y=x.delta_auc_A6_minus_A5.to_numpy(float)
        err(axs[0],xx,y,x.delta_auc_ci_lo.to_numpy(float),x.delta_auc_ci_hi.to_numpy(float),fmt='o-',label=model)
        err(axs[1],xx,x.delta_brier_A6_minus_A5.to_numpy(float),x.delta_brier_ci_lo.to_numpy(float),x.delta_brier_ci_hi.to_numpy(float),fmt='o-',label=model)
        for a0,b0,n in zip(xx,y,x.n_episodes):
            if np.isfinite(b0):axs[0].annotate(str(int(n)),(a0,b0),xytext=(0,5),textcoords='offset points',fontsize=6)
    for ax in axs:ax.axhline(0,color='gray',ls='--');ax.set_xscale('log');ax.set_xlabel('W (hours)');ax.grid(alpha=.2)
    axs[0].set_ylabel('Δ pooled IPCW AUROC: density added');axs[1].set_ylabel('Δ IPCW Brier: density added');axs[1].legend(frameon=False,fontsize=7)
    fig.suptitle('T4. Density increment; arms matched within each W, strict coverage\nPopulations vary by W; patient-bootstrap 95% CI; labels: episodes');save(fig,'T4_incremental_prediction_lookback')

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    g=assoc[(assoc.coverage=='strict100')&(assoc.W_min==360)&(assoc.H_min==60)&(assoc.model=='history_adjusted')&(assoc.status=='fit')]
    for c,z in g.groupby('cohort'):
        z=z.sort_values('L_min');err(axs[0],z.L_min.to_numpy(float),z.hr_density10.to_numpy(float),z.lo_density10.to_numpy(float),z.hi_density10.to_numpy(float),fmt='o-',label=c)
    for model,g in p[(p.coverage=='strict100')&(p.W_min==360)&(p.H_min==60)&(p.arm=='A6_Pers_Density')].groupby('model'):
        g=g.sort_values('L_min');err(axs[1],g.L_min.to_numpy(float),g.delta_auc_A6_minus_A5.to_numpy(float),g.delta_auc_ci_lo.to_numpy(float),g.delta_auc_ci_hi.to_numpy(float),fmt='o-',label=model)
        for xx,yy,n in zip(g.L_min,g.delta_auc_A6_minus_A5,g.n_episodes):
            if np.isfinite(yy):axs[1].annotate(str(int(n)),(xx,yy),xytext=(0,5),textcoords='offset points',fontsize=6)
    axs[0].axhline(1,color='gray',ls='--');axs[1].axhline(0,color='gray',ls='--')
    for ax in axs:ax.set_xscale('log');ax.set_xlabel('Landmark L (minutes)');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=6)
    axs[0].set_ylabel('HR per 10-point density increase');axs[1].set_ylabel('Δ pooled IPCW AUROC')
    fig.suptitle('T5. Landmark sensitivity; strict coverage, W=6h, H=60m\n95% intervals; prediction labels: density-defined episodes');save(fig,'T5_landmark_association_prediction')

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for model,g in p[(p.coverage=='strict100')&(p.W_min==360)&(p.L_min==6)&p.model.notna()].groupby('model'):
        x=g[g.arm=='A6_Pers_Density'].sort_values('H_min');b=g[g.arm=='A5_ConvHistory_Pers'].set_index('H_min');x=x[x.H_min.isin(b.index)]
        err(axs[0],x.H_min.to_numpy(float),x.delta_auc_A6_minus_A5.to_numpy(float),x.delta_auc_ci_lo.to_numpy(float),x.delta_auc_ci_hi.to_numpy(float),fmt='o-',label=model)
        err(axs[1],x.H_min.to_numpy(float),x.delta_brier_A6_minus_A5.to_numpy(float),x.delta_brier_ci_lo.to_numpy(float),x.delta_brier_ci_hi.to_numpy(float),fmt='o-',label=model)
    for ax in axs:ax.axhline(0,color='gray',ls='--');ax.set_xscale('log');ax.set_xlabel('Horizon H (minutes)');ax.grid(alpha=.2)
    axs[0].set_ylabel('Δ pooled IPCW AUROC');axs[1].set_ylabel('Δ IPCW Brier');axs[1].legend(frameon=False,fontsize=7)
    fig.suptitle('T6. Density increment by horizon, W=6h/L=6m\nStrict coverage; 553 density-defined episodes/117 patients; 95% intervals');save(fig,'T6_horizon_increment')

    fig,axs=plt.subplots(1,3,figsize=(18,4.5))
    g=meas[meas.coverage=='strict100']
    for c,z in g.groupby('cohort'):
        z=z.sort_values('W_min');axs[0].plot(z.W_min/60,z.corr_density_burden,'o-',label=c)
    axs[0].set_xscale('log');axs[0].set_xlabel('W (hours)');axs[0].set_ylabel('Correlation of density with burden');axs[0].grid(alpha=.2);axs[0].legend(frameon=False,fontsize=7)
    r=rob[(rob.coverage=='strict100')&(rob.W_min==360)&(rob.model=='mundlak_burden_adjusted')&(rob.status=='fit')]
    for j,(_,row) in enumerate(r.iterrows()):
        for name,off in [('density_within',-.13),('density_mean',.13)]:
            y=row['hr_'+name];lo=row['lo_'+name];hi=row['hi_'+name]
            axs[1].errorbar(y,j+off,xerr=[[y-lo],[hi-y]],fmt='o',capsize=2,color='#3264a8' if off<0 else '#db7a26')
        axs[1].text(.98,j,f"n={int(row.n_patients)}",transform=axs[1].get_yaxis_transform(),ha='right',va='center',fontsize=7)
    axs[1].axvline(1,color='gray',ls='--');axs[1].set_yticks(range(len(r)),r.subset.tolist());axs[1].set_xlabel('Within (blue) and between (orange) HR per 0.10');axs[1].grid(alpha=.2)
    inf=pd.read_csv(R/'patient_influence.csv')
    z=inf[(inf.coverage=='strict100')&(inf.W_min==360)&(inf.model=='burden_adjusted')&inf.scenario.isin(['all','drop_top1','drop_top2','drop_top3','patient_weighted'])&(inf.status=='fit')]
    for j,(_,row) in enumerate(z.iterrows()):
        axs[2].errorbar(row.hr_density10,j,xerr=[[row.hr_density10-row.lo_density10],[row.hi_density10-row.hr_density10]],fmt='o',capsize=2,color='#3264a8')
    short_names={'all':'All','drop_top1':'Drop top 1','drop_top2':'Drop top 2','drop_top3':'Drop top 3','patient_weighted':'Patient weighted'}
    axs[2].axvline(1,color='gray',ls='--');axs[2].set_yticks(range(len(z)),[f"{short_names[r.scenario]} ({r.n_patients})" for r in z.itertuples()]);axs[2].set_xlabel('Burden-adjusted HR at 6h');axs[2].grid(alpha=.2)
    fig.suptitle('T7. Redundancy, cohort and patient influence; strict coverage\nPatient-clustered 95% CI; patient counts shown');save(fig,'T7_redundancy_cohort_robustness')
    print('Wrote T1–T7 PDFs and PNGs')


if __name__=='__main__':main()
