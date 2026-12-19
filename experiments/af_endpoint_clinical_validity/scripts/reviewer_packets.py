"""Prepare private, blinded waveform packets; no diagnostic decisions are made."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import h5py
import wfdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/af_endpoint_clinical_validity_local');PKT=PRIVATE/'blinded_review_v2';PKT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'experiments/af_density_final_clinical_inference/scripts'))
from timelines import read_timelines,coalesce
DATA=Path('/data/mithunmanivannan/datasets');rng=np.random.default_rng(20261219)


def wave(cohort,record,start,end):
    if cohort=='ZENODO':
        fs=500.;path=DATA/'zenodo_23921320'/f'{record}_ECG.mat'
        with h5py.File(path,'r') as f:
            d=f['ECG'];n=max(d.shape);a=int(round(start*fs));b=int(round(end*fs))
            if a<0 or b>n:raise ValueError('recording boundary')
            x=np.asarray(d[0,a:b] if d.shape[0]==1 else d[a:b,0],float)
    elif cohort in ['LTAFDB','SHDB']:
        fs=128. if cohort=='LTAFDB' else 200.;path=(DATA/'ltafdb_1.0.0_reference' if cohort=='LTAFDB' else DATA/'shdb_af')/record
        obj=wfdb.rdrecord(str(path),sampfrom=int(round(start*fs)),sampto=int(round(end*fs)),channels=[0]);x=obj.p_signal[:,0]
    else:
        fs=200.;path=DATA/'iridia_af_8405941_v1.0.1'/'ecg_hdf5'/record;files=sorted(path.glob('*.h5'));a=int(round(start*fs));b=int(round(end*fs));cursor=0;parts=[]
        if not files:raise FileNotFoundError('IRIDIA waveform')
        for path in files:
            with h5py.File(path,'r') as h:
                d=h['ecg'];n=len(d)
                if a<cursor+n and b>cursor:parts.append(np.asarray(d[max(0,a-cursor):min(n,b-cursor),0],float))
                cursor+=n
                if cursor>=b:break
        x=np.concatenate(parts) if parts else np.array([])
    if len(x)<int((end-start)*fs)-2:raise ValueError('incomplete waveform')
    if not np.isfinite(x).all():raise ValueError('nonfinite waveform')
    return fs,x


def figure(path,fs,x):
    fig,axes=plt.subplots(8,1,figsize=(14,10));seconds=np.arange(len(x))/fs-10
    # A common displayed amplitude range is applied across all eight strips.
    center=np.median(x);span=max(np.max(abs(x-center)),np.finfo(float).eps)
    for j,ax in enumerate(axes):
        lo=-10+j*10;hi=lo+10;mask=(seconds>=lo)&(seconds<hi);ax.plot(seconds[mask],x[mask],color='black',lw=.5);ax.set_xlim(lo,hi);ax.set_ylim(center-1.15*span,center+1.15*span);ax.set_ylabel(f'{lo} to {hi} s',fontsize=8);ax.tick_params(axis='y',labelsize=6);ax.grid(alpha=.2)
        if lo<=0<hi:ax.axvline(0,color='gray',ls='--',lw=.8)
    fig.suptitle('Blinded ECG: candidate marker at 0 seconds',fontsize=12);fig.text(.5,.02,'Time relative to marker (seconds); vertical scale uses native signal units.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.03,1,.97));fig.savefig(path,dpi=130);plt.close(fig)


def main():
    a=pd.read_parquet(PRIVATE/'transition.parquet');b=pd.read_parquet(PRIVATE/'sustained30.parquet').set_index('episode_id');z=a.join(b[['remaining_sec','terminated']],on='episode_id',rsuffix='_30');z=z[z.terminated].copy();z['changed']=(z.remaining_sec!=z.remaining_sec_30)|(z.terminated!=z.terminated_30);z['center']=z.onset_sec+360+z.remaining_sec
    z=z[(z.center-z.recording_start>=10)&(z.recording_end-z.center>=70)];chosen=[];inventory=[]
    timeline=read_timelines();controls=[]
    for (cohort,patient,record),g in timeline.groupby(['cohort','patient','record']):
        for start,end,rhythm in coalesce(g):
            if rhythm in ['AF','nonAF'] and end-start>=80:
                center=start+10+(end-start-80)/2
                controls.append(SimpleNamespace(cohort=cohort,patient_id=f'{cohort}:{patient}',recording_id=f'{cohort}:{record}',record=record,episode_id='',center=center,rhythm=rhythm))
    for cohort,g in z.groupby('cohort'):
        used=set()
        for changed in [True,False]:
            s=g[g.changed==changed].copy();s=s.iloc[rng.permutation(len(s))];selected=[]
            for r in s.itertuples(index=False):
                if r.patient_id in used:continue
                selected.append(r);used.add(r.patient_id)
                if len(selected)>=5:break
            label='changed' if changed else 'unchanged';chosen.extend((cohort,label,r) for r in selected);inventory.append(dict(cohort=cohort,stratum=label,available_episodes=len(s),available_patients=s.patient_id.nunique(),selected=len(selected)))
        for rhythm in ['AF','nonAF']:
            candidates=[r for r in controls if r.cohort==cohort and r.rhythm==rhythm and r.patient_id not in used]
            selected=[]
            if candidates:
                r=candidates[int(rng.integers(len(candidates)))];selected.append(r);used.add(r.patient_id)
            label='control_'+rhythm;chosen.extend((cohort,label,r) for r in selected);inventory.append(dict(cohort=cohort,stratum=label,available_episodes=len(candidates),available_patients=len({r.patient_id for r in candidates}),selected=len(selected)))
    rng.shuffle(chosen);key=[];forms=[]
    for i,(cohort,stratum,r) in enumerate(chosen,1):
        case=f'CASE_{i:03d}'
        try:
            fs,x=wave(cohort,str(r.record),r.center-10,r.center+70);figure(PKT/(case+'.png'),fs,x);status='prepared'
        except (OSError,ValueError,KeyError,IndexError) as exc:status=type(exc).__name__
        key.append(dict(case=case,cohort=cohort,patient_id=r.patient_id,recording_id=r.recording_id,episode_id=r.episode_id,center_sec=r.center,stratum=stratum,status=status))
        if status=='prepared':forms.append(dict(case=case,baseline_rhythm='',transition_present='',rhythm_after_transition='',sustained_10s='',sustained_30s='',sustained_60s='',signal_quality='',confidence='',comments='',reviewer=''))
    pd.DataFrame(key).to_csv(PRIVATE/'blinded_review_key_v2_PRIVATE.csv',index=False);pd.DataFrame(forms).to_csv(PKT/'BLINDED_REVIEW_FORM.csv',index=False)
    k=pd.DataFrame(key);out=pd.DataFrame(inventory);out['prepared']=[int(((k.cohort==r.cohort)&(k.stratum==r.stratum)&(k.status=='prepared')).sum()) for r in out.itertuples(index=False)];out.to_csv(BASE/'results/reviewer_packet_inventory.csv',index=False)
    print(out.to_string(index=False),flush=True)
if __name__=='__main__':main()
