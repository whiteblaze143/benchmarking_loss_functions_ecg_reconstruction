"""Public calibration and Schoenfeld diagnostic figures; no episode-level exports."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *
from figures_final import save,BLUE,ORANGE,GRAY,read,dynamics


def calibration():
    d=read('calibration_summary');fig,axs=plt.subplots(2,4,figsize=(12.,6.),sharex=True,sharey=True)
    for ax,(population,cohort) in zip(axs.ravel(),[(p,c) for p in ['eligible','defined'] for c in ['IRIDIA','LTAFDB','SHDB','ZENODO']]):
        ax.plot([0,1],[0,1],ls='--',color=GRAY)
        for model,color in [('M03_RegDiscreteLogit',BLUE),('M17_LogisticHazard',ORANGE)]:
            q=d[(d.population==population)&(d.cohort==cohort)&(d.arm=='P5')&(d.model==model)].sort_values('predicted_mean');ax.plot(q.predicted_mean,q.observed_ipcw,'o-',color=color,label='Discrete logistic' if color==BLUE else 'Logistic hazard');
        ax.set(xlim=(0,1),ylim=(0,1),title=f'{cohort} · {population}',xlabel='Predicted probability',ylabel='IPCW observed proportion');ax.legend(frameon=False,fontsize=7)
    fig.tight_layout();save(fig,'FIG_S3_CALIBRATION')


def vilnius_duration():
    from figures_final import plot_duration_heatmap
    d=read('duration_heatmap');d=d[(d.population=='zenodo')&(d.cohort=='ZENODO')]
    fig,axs=plt.subplots(1,2,figsize=(6.7,3.5),sharey=True)
    for ax,status in zip(axs,[True,False]):
        z=d[d.terminated==status];plot_duration_heatmap(ax,z,status,fig);ax.set_title(('Observed termination' if status else 'Right-censored')+f' ({int(z.episodes.sum())})',fontsize=9);ax.set_xlabel('Pre-onset AF density')
    axs[0].set_ylabel('Remaining AF duration (min)');fig.suptitle('Vilnius · 101 episodes / 11 patients');fig.tight_layout();save(fig,'FIG_S5_VILNIUS_DURATION')


def schoenfeld():
    rows=[];fig,axs=plt.subplots(1,2,figsize=(8,3.1))
    for ax,pop in zip(axs,['holter','zenodo']):
        d=reference(pop);c,x,_=fitted(d,['d10','b10']);res=c.compute_residuals(x,'scaled_schoenfeld');t=x.loc[res.index,'T'].to_numpy()/60
        # Aggregate events before plotting; counts and means remain public, individual residuals private.
        temp=pd.DataFrame({'minute':t,'density_residual':res.d10.to_numpy()});temp['bin']=pd.qcut(temp.minute,8,duplicates='drop')
        g=temp.groupby('bin',observed=True).agg(events=('minute','size'),median_minute=('minute','median'),mean_residual=('density_residual','mean'),sd=('density_residual','std')).reset_index(drop=True);g['population']=pop;rows.append(g)
        ax.axhline(0,color=GRAY,ls='--');ax.errorbar(g.median_minute,g.mean_residual,yerr=g.sd/np.sqrt(g.events),fmt='o-',color=BLUE,capsize=3);ax.set(xscale='log',xlabel='Remaining time to annotated cessation (min)',ylabel='Mean scaled density residual',title=pop.title())
    pd.concat(rows,ignore_index=True).to_csv(OUT/'density_ph_graphical_summary.csv',index=False);fig.tight_layout();save(fig,'FIG_S4_PROPORTIONAL_HAZARDS')


if __name__=='__main__':
    calibration();schoenfeld();dynamics();vilnius_duration()
