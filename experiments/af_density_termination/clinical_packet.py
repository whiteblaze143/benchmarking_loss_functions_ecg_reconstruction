"""Make a blinded waveform packet and a separate internal analysis key."""
from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import wfdb

from run_all import FROZEN

root=Path(__file__).resolve().parent
data=Path("/data/mithunmanivannan/datasets")
source=pd.read_parquet(FROZEN/"stage1/beat_summary.parquet").set_index(["cohort","record"])
runs=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet").set_index("run_id")
x=pd.read_parquet(root/"tables/onset.parquet").query("hours==6 and status=='defined'").copy()
rng=np.random.default_rng(327)
selected=[]
review=root/"clinical_review"
if "--supplement" in sys.argv:
    original=pd.read_csv(review/"case_key.csv")
    used=set(original.patient)
    review=review/"supplement"
    review.mkdir(exist_ok=True)
    x["next_gap_sec"]=x.run.map(runs.next_gap_sec)
    alt=pd.read_parquet(root/"tables/onset_nonsinus_features.parquet")
    alternate_records=pd.read_parquet(FROZEN/"stage2/runs_g0_continuity_nonsinus_gaps.parquet",
                                      columns=["run_id","record"]).set_index("run_id").record
    alt=alt[alt.status=="defined"].copy()
    alt["record"]=alt.run.map(alternate_records)
    assert alt.record.notna().all()
    alt=alt[["patient","record","end","density"]].rename(columns={"density":"alternative_density"})
    x=x.merge(alt,on=["patient","record","end"],how="left",validate="many_to_one")
    criteria=[
        ("censored",~x.terminated),
        ("prolonged_observed",x.terminated & x.duration.ge(7200)),
        ("rapid_recurrence",x.terminated & x.next_gap_sec.le(60)),
        ("rapid_offset",x.terminated & x.duration.le(30)),
        ("non_sinus_offset",x.next_rhythm.isin(["ORGANIZED_ATRIAL","VENTRICULAR_OR_ECTOPIC"])),
        ("high_burden_annotation_sensitive",x.burden.ge(.8) & x.terminated &
              (x.density-x.alternative_density).abs().ge(.10)),
    ]
    cohort_counts={c:0 for c in x.cohort.unique()}
    for group,mask in criteria:
        subset=x[mask].sample(frac=1,random_state=327)
        group_counts={c:0 for c in cohort_counts}
        for _ in range(2):
            available=subset[~subset.patient.isin(used)]
            if available.empty:
                break
            cohort=min(available.cohort.unique(),key=lambda c:(group_counts[c],cohort_counts[c],c))
            row=available[available.cohort==cohort].iloc[0].copy()
            row["group"]=group
            selected.append(row)
            used.add(row.patient)
            cohort_counts[cohort]+=1
            group_counts[cohort]+=1
else:
    x=x[x.terminated].copy()
    x["group"]=np.select([x.runs.eq(1),x.density.ge(.99),x.density.lt(.8)],
                         ["single","multi_high","low"],default="intermediate")
    used=set()
    for _,group in x.groupby(["cohort","group"]):
        count=0
        for _,row in group.sample(frac=1,random_state=327).iterrows():
            if row.patient in used:
                continue
            selected.append(row)
            used.add(row.patient)
            count+=1
            if count==4:
                break
order=rng.permutation(len(selected))
key=[]
with PdfPages(review/"blinded_transition_strips.pdf") as pdf:
    for case,j in enumerate(order,1):
        row=selected[j]
        entry=source.loc[(row.cohort,row.record)]
        fs=float(entry.fs)
        t=runs.loc[row.run,"offset_sec"]
        anchor=t if row.terminated else max(runs.loc[row.run,"onset_sec"],t-6)
        center=round(anchor*fs)
        lo=max(0,center-round(12*fs))
        hi=min(int(entry.raw_samples),center+round(12*fs))
        if row.cohort=="IRIDIA":
            base=data/"iridia_af_8405941_v1.0.1/ecg_hdf5"/row.record
            parts=[]
            shift=0
            for f in sorted(base.glob("*.h5")):
                with h5py.File(f) as h:
                    array=h["ecg"]
                    if lo<shift+len(array) and hi>shift:
                        parts.append(np.asarray(array[max(0,lo-shift):min(len(array),hi-shift),:2]))
                    shift+=len(array)
            if not parts:
                raise FileNotFoundError(base)
            wave=np.concatenate(parts)
            labels=["Lead 1","Lead 2"]
            # IRIDIA export declares millivolts in the local waveform documentation.
        else:
            base=(data/"shdb_af"/row.record.zfill(3) if row.cohort=="SHDB"
                  else data/"ltafdb_1.0.0_reference"/row.record)
            sig=wfdb.rdrecord(str(base),sampfrom=lo,sampto=hi)
            assert sig.fs==fs
            wave=sig.p_signal[:,:2]
            labels=[f"{n} ({unit})" for n,unit in zip(sig.sig_name,sig.units)]
        fig, axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
        timeline=(np.arange(len(wave))+lo-center)/fs
        for k,ax in enumerate(axes):
            ax.plot(timeline,wave[:,k],color="#172c40",lw=.65)
            ax.axvline(0,color="#82422d",lw=.8)
            ax.set_ylabel(labels[k])
        axes[-1].set_xlabel("Seconds relative to review anchor" if "--supplement" in sys.argv else "Seconds relative to annotation")
        fig.suptitle(f"Case {case:02d} · ECG at review anchor" if "--supplement" in sys.argv else f"Case {case:02d} · ECG at annotated transition")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        key.append(dict(case=case,cohort=row.cohort,record=row.record,patient=row.patient,
                   run=row.run,offset=t,review_anchor=anchor,terminated=bool(row.terminated),prior_density=row.density,prior_burden=row.burden,
                   prior_runs=row.runs,longest_sec=row.longest_sec,history_start=row.start,
                   episode_duration=row.duration,annotation_after=row.next_rhythm,group=row.group))
pd.DataFrame(key).to_csv(review/"case_key.csv",index=False)
pd.DataFrame(dict(case=range(1,len(key)+1),af_before="",sinus_after="",true_offset="",
                  interruption_or_artifact="",recurrence="",rhythm_pattern="",
                  density_clinically_intuitive="",review_notes="")).to_csv(
                      review/"blank_reviewer_form.csv",index=False)
