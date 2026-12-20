"""Compare released AF timestamps using actual HDF5 chunk lengths against local timeline."""
from pathlib import Path
import h5py
import pandas as pd
import numpy as np
out=Path('outputs/audit_v2');root=out/'iridia_real_bundle';frames=[]
for file in root.rglob('*_ecg_labels.csv'):
 d=pd.read_csv(file);rid=file.parent.name;chunks=sorted((root/'ecg_hdf5'/rid).glob('*.h5'));lengths=[]
 for chunk in chunks:
  with h5py.File(chunk,'r') as f:lengths.append(len(f['ecg']))
 offsets=np.r_[0,np.cumsum(lengths)];d['record_id']=rid;d['start_sec']=(offsets[d.start_file_index.to_numpy(dtype=int)]+d.start_qrs_index)/200;d['end_sec']=(offsets[d.end_file_index.to_numpy(dtype=int)]+d.end_qrs_index)/200;frames.append(d)
a=pd.concat(frames,ignore_index=True).sort_values(['record_id','start_sec','end_sec']).reset_index(drop=True);b=pd.read_csv('/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/timeline_intervals.csv').sort_values(['record_id','start_seconds','end_seconds']).reset_index(drop=True)
assert len(a)==len(b) and (a.record_id==b.record_id).all()
ds=(a.start_sec-b.start_seconds).abs();de=(a.end_sec-b.end_seconds).abs();delta=((a.end_sec-a.start_sec)-a.af_duration).abs();r=pd.DataFrame([dict(files=len(frames),episodes=len(a),max_start_difference=ds.max(),max_end_difference=de.max(),max_duration_diff=delta.max(),start_disagreement_gt_1ms=int((ds>.001).sum()),end_disagreement_gt_1ms=int((de>.001).sum()),duration_disagreement_gt_5sec=int((delta>5).sum()))]);r.to_csv(out/'iridia_absolute_time_parity.csv',index=False);print(r.to_string(index=False))

locked=pd.read_parquet('/data/mithunmanivannan/datasets/zenodo_23921320/four_cohort_extension_local/manifest_holter_3cohort.parquet');locked=locked[locked.cohort=='IRIDIA'];calib=pd.read_csv('/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/calibration_exclusion_intervals.csv');overlap=0
for row in locked.itertuples():
 group=calib[calib.record_id==row.record];overlap+=int(any(float(x.excluded_start_sample)/200<row.onset_sec and float(x.excluded_end_sample_exclusive)/200>row.onset_sec-21600 for x in group.itertuples()))
pd.DataFrame([dict(locked_iridia_episodes=len(locked),episodes_with_calibration_in_lookback=overlap)]).to_csv(out/'iridia_calibration_overlap.csv',index=False);print('locked IRIDIA episodes overlapping calibration in lookback',overlap,'/',len(locked))
