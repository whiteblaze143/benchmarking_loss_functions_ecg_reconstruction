"""Plot full-cohort and shared-onset endpoint comparisons with bootstrap intervals."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
BASE=Path(__file__).resolve().parents[1];old=pd.read_csv(BASE.parents[0]/'af_density_estimand_validity_audit/results/sustained_termination_sensitivity.csv');old=old[(old.population=='Holter')&(old.model=='M3')&(old.confirmation_sec.isin([0,30]))].sort_values('confirmation_sec');new=pd.read_csv(BASE/'results/matched_associations.csv');new=new[(new.population=='Holter')&(new.analysis=='density_burden')].set_index('definition').loc[['transition','sustained30','reconstructed30']]
fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharex=True)
for ax,frame,labels,title,cols in [(axes[0],old,['Any transition','30-second non-AF'],'All density-defined episodes\n452 episodes; 106 patients',('hr','bootstrap_lo','bootstrap_hi')),(axes[1],new,['Any transition','30-second non-AF','Reconstructed history + 30 seconds'],'Shared index onsets\n187 episodes; 78 patients',('hr','lo','hi'))]:
    y=list(range(len(frame)))[::-1];x=frame[cols[0]].to_numpy();lo=frame[cols[1]].to_numpy();hi=frame[cols[2]].to_numpy();ax.axvline(1,ls='--',lw=1,color='#777777');ax.errorbar(x,y,xerr=[x-lo,hi-x],fmt='o',color='#1a708d',capsize=4,lw=1.5);ax.set_yticks(y,labels);ax.set_title(title,fontsize=10,fontweight='bold');ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False);ax.set_xlim(.75,1.16)
fig.suptitle('AF density associations across termination definitions',fontweight='bold',fontsize=13);fig.text(.5,.06,'Adjusted for burden and cohort; hazard ratio per 0.10 density. Bars: patient-bootstrap 95% intervals.',ha='center',fontsize=9);fig.subplots_adjust(top=.76,bottom=.22,left=.16,right=.98,wspace=.95);p=BASE/'reports/endpoint_comparison.png';fig.savefig(p,dpi=220,facecolor='white');fig.savefig(BASE/'reports/endpoint_comparison.pdf',facecolor='white')
with Image.open(p) as im:im.convert('RGB').save(p,dpi=(220,220))
