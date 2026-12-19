"""Create a patient-free summary of the prespecified endpoint sensitivity."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
BASE=Path(__file__).resolve().parents[1]
d=pd.read_csv(BASE/'results/sustained_termination_sensitivity.csv');d=d[(d.population=='Holter')&(d.model=='M3')&(d.confirmation_sec.isin([0,10,30,60]))].sort_values('confirmation_sec')
fig,ax=plt.subplots(figsize=(7.3,3.5));y=list(range(len(d)))[::-1]
ax.axvline(1,color='#777777',linewidth=1,linestyle='--');ax.errorbar(d.hr,y,xerr=[d.hr-d.bootstrap_lo,d.bootstrap_hi-d.hr],fmt='o',color='#176889',ecolor='#176889',capsize=4,markersize=7,linewidth=1.7)
ax.set_yticks(y,[f'{s} seconds' if s else 'Any transition' for s in d.confirmation_sec]);ax.set_xlabel('Termination hazard ratio per 0.10 higher AF density');ax.set_ylabel('Required continuous non-AF');ax.set_xlim(.78,1.29);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
for yy,r in zip(y,d.itertuples()):ax.text(1.02,yy,f'{r.hr:.3f}  ({r.bootstrap_lo:.3f}–{r.bootstrap_hi:.3f})',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=9)
fig.suptitle('Density association depends on the termination definition',fontsize=13,fontweight='bold',x=.13,ha='left');fig.text(.13,.02,'Holter cohorts; 452 episodes, 106 patients. Points: adjusted estimates; bars: patient-bootstrap 95% intervals.',fontsize=8);fig.subplots_adjust(left=.20,right=.75,top=.82,bottom=.25);fig.savefig(BASE/'figures/HRS_endpoint_sensitivity.png',dpi=220,facecolor='white');fig.savefig(BASE/'figures/HRS_endpoint_sensitivity.pdf',facecolor='white')
path=BASE/'figures/HRS_endpoint_sensitivity.png'
with Image.open(path) as im: im.convert('RGB').save(path,dpi=(220,220))
