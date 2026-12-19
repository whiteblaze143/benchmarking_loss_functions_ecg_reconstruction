"""Publication figures built only from verified aggregate results and illustrative histories."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image
from common import BASE, OUT
from timelines import exact_density

FIG=BASE/'figures';BLUE='#17698d';ORANGE='#bb4c26';DARK='#25323c';GRAY='#687780';GREEN='#38755f'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,'text.color':DARK,'svg.fonttype':'none','pdf.fonttype':42})


def read(name):return pd.read_csv(OUT/f'{name}.csv')


def save(fig,name):
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight',facecolor='white');fig.savefig(FIG/f'{name}.svg',bbox_inches='tight',facecolor='white')
    for dpi in [300,600]:
        path=FIG/f'{name}_{dpi}dpi.png';fig.savefig(path,dpi=dpi,bbox_inches='tight',facecolor='white')
        with Image.open(path) as im:rgb=im.convert('RGB');rgb.save(path,dpi=(dpi,dpi))
    plt.close(fig)


def draw_schematic(ax, endpoint=66):
    dispersed=[(0,10),(60,70),(120,130),(180,190),(240,250),(300,310)]
    clustered=[(150,160),(162,172),(174,184),(186,196),(198,208),(210,220)]
    for y,spans,label in [(2,dispersed,'Dispersed'),(1,clustered,'Clustered')]:
        d=exact_density(spans,360);ax.hlines(y,-360,0,color=GRAY,lw=2)
        for a,b in spans:ax.hlines(y,a-360,b-360,color=BLUE,lw=8)
        # Identical illustrative index duration to avoid implying outcome from the schematic.
        ax.hlines(y,0,36,color=ORANGE,lw=8);ax.hlines(y,36,endpoint,color=GRAY,lw=2)
        ax.text(-355,y+.15,f'{label} · density {d:.2f}',fontsize=9,weight='bold')
    ax.vlines(0,.87,2.55,color=DARK,lw=1);ax.vlines(6,.87,2.55,color=ORANGE,linestyles='--',lw=1);ax.vlines(endpoint,.87,2.55,color=DARK,linestyles=':',lw=1)
    ax.annotate('6 min',(6,2.52),xytext=(12,2.88),ha='left',arrowprops={'arrowstyle':'-', 'lw':.7});ax.annotate('Onset',(0,2.52),xytext=(-12,2.88),ha='right',arrowprops={'arrowstyle':'-', 'lw':.7});ax.annotate('Termination',(36,.95),xytext=(27,.48),ha='center',arrowprops={'arrowstyle':'-', 'lw':.7})
    ax.text(-180,3.04,'6-hour history · 6 runs × 10 min · burden 16.7%',ha='center',fontsize=9)
    ax.annotate('',xy=(endpoint,.28),xytext=(6,.28),arrowprops={'arrowstyle':'<->','color':DARK});ax.text((endpoint+6)/2,.04,f'{endpoint-6}-min assessment',ha='center',fontsize=8)
    ax.set(xlim=(-365,75),ylim=(-.12,3.25),yticks=[],xticks=[-360,-180,0,endpoint],xticklabels=['−6 h','−3 h','0',f'{endpoint} min']);ax.set_title('A  Illustrative rhythm histories',loc='left',pad=7)
    ax.spines[['left','bottom']].set_visible(False);ax.tick_params(axis='x',length=0)


def probabilities(ax,population='holter',horizon=3600,title='B  Estimated termination probability'):
    d=read(f'{population}_standardized_probabilities');d=d[(d.fit_cap_sec=='full')&(d.horizon_sec==horizon)&(d.target=='original')]
    for m,color,label in [('M3',BLUE,'Adjusted for burden'),('M5',ORANGE,'Burden + episode history')]:
        z=d[d.model==m].sort_values('density');z=z[z.density>=.2];x=z.density.to_numpy();ax.plot(x,z.estimate,color=color,label=label,lw=2);ax.fill_between(x,z.lo,z.hi,color=color,alpha=.17)
    # Empirical distribution: density-group counts from locked cohort, stacked annotation at the axis base.
    support=read('duration_heatmap');q=support[(support.population==population)&(support.cohort=='all')].groupby('density_low').episodes.sum();bar=q/q.max()*.10;ax.bar(q.index+.05,bar,bottom=0,width=.083,color=GRAY,alpha=.42,label='Observed density (relative frequency)')
    ax.set(xlim=(0,1.02),ylim=(0,1.02),xlabel='Historical AF density',ylabel='Probability of termination');ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.18);ax.legend(loc='lower left',frameon=False,fontsize=7);ax.text(.99,.99,'452 episodes / 106 patients' if population=='holter' else '101 episodes / 11 patients',ha='right',va='top',transform=ax.transAxes,fontsize=8)


def hrs():
    for h,label in [(3600,'HRS_A'),(3240,'HRS_A_ONSET60')]:
        fig,axes=plt.subplots(1,2,figsize=(8.8,3.35),gridspec_kw={'width_ratios':[1.15,1]});draw_schematic(axes[0],66 if h==3600 else 60);probabilities(axes[1],horizon=h,title='B  Termination by '+('66 min from onset' if h==3600 else '60 min from onset'));fig.tight_layout(pad=1.2);save(fig,label)
    fig,axes=plt.subplots(1,2,figsize=(8.1,3.4));probabilities(axes[0],title='A  Three Holter cohorts');probabilities(axes[1],population='zenodo',title='B  Vilnius external cohort');fig.tight_layout();save(fig,'HRS_B')
    d=read('vilnius_24h_paired_primary');fig,ax=plt.subplots(figsize=(6.3,3.4));q=d[d.comparison=='separate'];
    y=np.arange(len(q));ax.axvline(0,color=GRAY,ls='--');ax.errorbar(q.coefficient_difference,y,xerr=[q.coefficient_difference-q.lo,q.hi-q.coefficient_difference],fmt='o',color=BLUE,capsize=3);ax.set_yticks(y,['Burden adjusted','Burden + history']);ax.set(xlabel='Difference in log hazard ratio (24 h minus 6 h)',title='Matched historical observation windows');ax.set_ylim(-.5,1.5);fig.text(.5,.01,'138 episodes / 13 patients · ≥95% rhythm coverage',ha='center',fontsize=8);fig.tight_layout(rect=(0,.05,1,1));save(fig,'HRS_C')
    fig,axs=plt.subplots(1,2,figsize=(8,3.5));probabilities(axs[0],horizon=3240,title='Termination by onset minute 60');probabilities(axs[1],horizon=3600,title='Termination by onset minute 66');fig.tight_layout();save(fig,'FIG2_ADJUSTED_TERMINATION_PROBABILITY')


def study_flow():
    d=read('cohort_flow');fig,ax=plt.subplots(figsize=(9.5,7.4));ax.axis('off');stages=[('Recordings','recordings'),('Monitored patients','monitored_patients'),('Monitoring duration (hours)','monitoring_hours'),('Known rhythm duration (hours)','interpretable_hours'),('Annotated AF runs','annotated_af_runs'),('Observed onset','observed_onset'),('AF lasting >6 min','lasting_gt_360'),('Eligible after known 6 hours','six_hours_known'),('With preceding AF','preceding_af'),('Defined AF density','density_defined'),('Observed terminations*','terminated'),('Unknown-rhythm censor*','censored_unknown'),('Recording-boundary censor*','censored_boundary')];
    for i,r in enumerate(d.itertuples()):
        x=i+1;ax.text(x,13.8,r.cohort,weight='bold',ha='center',fontsize=11)
        for j,(label,col) in enumerate(stages):
            y=13-j;value=f'{getattr(r,col):.1f}' if 'hours' in col else str(int(getattr(r,col)))
            if col=='six_hours_known':value+=f' / {int(r.eligible_patients)} pts'
            if col=='density_defined':value+=f' / {int(r.defined_patients)} pts'
            ax.text(x,y,value,ha='center',va='center',fontsize=9,bbox={'boxstyle':'round,pad=.25','fc':'#edf4f6','ec':'#b4c9d1'});
            if 4<=j<9:ax.annotate('',(x,y-.72),(x,y-.28),arrowprops={'arrowstyle':'->','color':GRAY,'lw':.65})
    for j,(label,_) in enumerate(stages):ax.text(.55,13-j,label,ha='right',va='center',fontsize=9)
    ax.set(xlim=(-1.5,4.7),ylim=(.3,14.2));ax.text(.01,.00,'*Among all eligible episodes; observed termination after the landmark. Terminations and censor reasons are parallel summaries of all eligible episodes.',transform=ax.transAxes,fontsize=8);fig.tight_layout();save(fig,'FIG_S1_STUDY_FLOW')


def plot_duration_heatmap(ax,z,status,fig):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    duration_edges=np.r_[0.,np.geomspace(1,1440*60,25),np.inf];density_edges=np.linspace(0,1,11)
    grid=np.zeros((len(duration_edges)-1,10))
    for r in z.itertuples():
        ix=min(np.searchsorted(density_edges,r.density_low+1e-8)-1,9);iy=min(np.searchsorted(duration_edges,r.duration_low+1e-8)-1,len(duration_edges)-2);grid[iy,ix]=r.episodes
    y=duration_edges.copy()/60;y[0]=1/120;y[-1]=y[-2]*2
    if grid.max()>0:
        color=plt.get_cmap('Blues' if status else 'Oranges');cmap=LinearSegmentedColormap.from_list('observed_counts',color(np.linspace(.30,.95,128)))
        max_count=int(grid.max());mesh=ax.pcolormesh(density_edges,y,np.ma.masked_equal(grid,0),norm=Normalize(1,max(2,max_count)),cmap=cmap)
        ticks=sorted({1,max_count,*[v for v in [2,4,6,8,10] if v<=max_count]})
        fig.colorbar(mesh,ax=ax,fraction=.045,pad=.035,label='Episodes',ticks=ticks)
    else:ax.text(.5,.5,'No censored episodes',ha='center',va='center',transform=ax.transAxes,color=GRAY,fontsize=9)
    ax.set(xscale='linear',yscale='log',xlim=(0,1),ylim=(.01,3000))


def durations():
    d=read('duration_heatmap');q=d[(d.population=='holter')&(d.cohort!='all')];fig,axs=plt.subplots(2,3,figsize=(9,6),sharex=True,sharey=True);flow=read('cohort_flow').set_index('cohort')
    for i,c in enumerate(['IRIDIA','LTAFDB','SHDB']):
        for j,status in enumerate([True,False]):
            ax=axs[j,i];z=q[(q.cohort==c)&(q.terminated==status)];plot_duration_heatmap(ax,z,status,fig)
            caption=f'{c} · '+('termination' if status else 'censored')+f' ({int(z.episodes.sum())})'
            if j==0:caption+=f'\n{int(flow.loc[c,"defined_patients"])} patients overall'
            ax.set_title(caption,fontsize=9)
            if j==1:ax.set_xlabel('Pre-onset density')
            if i==0:ax.set_ylabel('Remaining AF duration (min)')
    fig.tight_layout();save(fig,'FIG3_DENSITY_AND_TERMINATION_TIME')
    d=read('km_density_groups');q=d.query("population=='holter' and cohort=='all' and scheme=='binary'");fig,ax=plt.subplots(figsize=(6,3.6));
    for label,color in [('low',BLUE),('high',ORANGE)]:
        z=q[q.group==label];ax.step(z.minute,z.survival,where='post',color=color,label=f'{label.title()} density ({z.episodes.iloc[0]} episodes)');ax.fill_between(z.minute,z.lo,z.hi,color=color,step='post',alpha=.15)
    ax.set(xlim=(0,240),ylim=(0,1.02),xlabel='Minutes after six-minute eligibility',ylabel='Probability AF continues');ax.legend(frameon=False);fig.tight_layout();save(fig,'FIG_S2_KM_DENSITY')


def forest():
    d=read('progressive_adjustment');fig,ax=plt.subplots(figsize=(6.4,4.8));labels=['Density alone','+ Burden','+ Run count','+ Previous duration','+ Recency','+ Longest share','+ Duration & recency','+ Count, duration & recency','+ All history','+ Individual history'];y=np.arange(len(d))[::-1];ax.axvline(1,color=GRAY,ls='--');ax.errorbar(d.hr,y,xerr=[d.hr-d.boot_lo,d.boot_hi-d.hr],fmt='o',color=BLUE,capsize=3);ax.set_yticks(y,labels);ax.set(xlabel='Termination HR per 0.10 higher density (patient-bootstrap 95% CI)',title='Progressive adjustment · 452 episodes / 106 patients');fig.tight_layout();save(fig,'FIG4_PROGRESSIVE_ADJUSTMENT')
    d=read('within_between_summary');q=d[(d.population=='holter')&(((d.analysis=='overall')&(d.feature=='d10'))|((d.analysis=='within_between')&d.feature.isin(['dmean','dw']))|((d.analysis=='exclude_LTAFDB')&(d.feature=='dw'))|((d.analysis=='patient_stratified')&(d.feature=='d10')))];fig,ax=plt.subplots(figsize=(6.5,3.1));labels={'overall':'Overall','dmean':'Between patients','dw':'Within patients','exclude_LTAFDB':'Within, excluding LTAFDB','patient_stratified':'Patient-stratified'};y=np.arange(len(q))[::-1];ax.axvline(1,color=GRAY,ls='--');ax.errorbar(q.hr,y,xerr=[q.hr-q.lo,q.hi-q.hr],fmt='o',color=BLUE,capsize=3);ax.set_yticks(y,[labels.get(r.analysis,labels.get(r.feature,r.feature)) for r in q.itertuples()]);ax.set(xlabel='Termination HR per 0.10 density (95% CI)',title='Patient heterogeneity');fig.tight_layout();save(fig,'FIG6_PATIENT_HETEROGENEITY')


def dynamics():
    d=read('dynamic_landmark_probabilities');fig,axs=plt.subplots(1,2,figsize=(8,3.3));
    for ax,pop in zip(axs,['holter','zenodo']):
        z=d[(d.population==pop)&(d.status=='fit')];ax.plot(z.landmark_min,z.density_05,'o-',color=BLUE,label='Density 0.50');ax.fill_between(z.landmark_min,z.prob05_lo,z.prob05_hi,color=BLUE,alpha=.15);ax.plot(z.landmark_min,z.density_09,'o-',color=ORANGE,label='Density 0.90');ax.fill_between(z.landmark_min,z.prob09_lo,z.prob09_hi,color=ORANGE,alpha=.15);ax.set(xscale='log',ylim=(0,1),xlabel='Elapsed AF duration (min)',ylabel='Termination in next hour',title=pop.title());ax.set_xticks(z.landmark_min,z.landmark_min);ax.minorticks_off();ax.legend(frameon=False,fontsize=8)
    fig.tight_layout();save(fig,'FIG7_DYNAMIC_TERMINATION_PROBABILITY')


def window_figure():
    d=read('window_feasibility');q=d[(d.regime=='mixed')&(d.gap_cap_sec=='unrestricted')&(d.cohort=='ZENODO')&d.coverage.isin([1.,.95])];fig,axs=plt.subplots(1,2,figsize=(8,3.5))
    for cov,color in [(1.,BLUE),(.95,ORANGE)]:
        z=q[q.coverage==cov];axs[0].plot(z.window_hours,z.defined,'o-',color=color,label=f'{cov:.0%} known');
    axs[0].set(xscale='log',xlabel='History (hours)',ylabel='Density-defined episodes',title='Vilnius eligibility');axs[0].legend(frameon=False)
    c=read('window_paired_contrasts');q=c[(c.coverage==.95)&(c.cohort=='ZENODO')&(c.model=='M3')&(c.comparison=='separate')&(c.status=='fit')];axs[1].axhline(0,color=GRAY,ls='--');axs[1].errorbar(q.window_hours,q.coefficient_difference,yerr=[np.maximum(0,q.coefficient_difference-q.lo),np.maximum(0,q.hi-q.coefficient_difference)],fmt='o-',color=BLUE,capsize=3);axs[1].set(xscale='log',xlabel='History (hours)',ylabel='Log HR difference vs 6 h',title='Matched ≥95% coverage');fig.tight_layout();save(fig,'FIG5_OBSERVATION_WINDOW_COMPARISON')


def prediction_figure():
    d=read('paired_incremental_metrics_fixed');q=d[(d.population=='defined')&(d.metric=='auroc')&(d.cohort.isin(['macro','ZENODO']))];fig,axs=plt.subplots(1,2,figsize=(8.3,3.4),sharey=True);labels={'P2_minus_P1':'Density + burden','P4_minus_P3':'Density + episode history','P6_minus_P5':'Density + individual history','P5_minus_P3':'Prior individual outcomes'}
    for ax,c in zip(axs,['macro','ZENODO']):
        z=q[q.cohort==c];
        for i,(model,color) in enumerate([('M03_RegDiscreteLogit',BLUE),('M17_LogisticHazard',ORANGE)]):
            g=z[z.model==model];y=np.arange(len(g))+(i-.5)*.22;ax.errorbar(g.delta,y,xerr=[np.maximum(0,g.delta-g.lo),np.maximum(0,g.hi-g.delta)],fmt='o',color=color,capsize=3,label='Discrete logistic' if i==0 else 'Logistic hazard')
        ax.axvline(0,color=GRAY,ls='--');ax.set_yticks(np.arange(len(g)),[labels[v] for v in g.contrast]);ax.set(xlabel='AUROC difference (95% interval)',title='Held-out Holter cohorts' if c=='macro' else 'Vilnius external');ax.legend(frameon=False,fontsize=7)
    fig.tight_layout();save(fig,'FIG8_INCREMENTAL_PREDICTION')


if __name__=='__main__':
    hrs();study_flow();durations();forest();dynamics();prediction_figure()
    if (OUT/'window_paired_contrasts.csv').exists():window_figure()
