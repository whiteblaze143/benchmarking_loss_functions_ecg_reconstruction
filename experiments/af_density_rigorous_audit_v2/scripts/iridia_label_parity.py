"""Compare released ECG labels to local derived annotations without exporting IDs."""
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('outputs/audit_v2');root=out/'iridia_real_bundle';rows=[]
for file in root.rglob('*_ecg_labels.csv'):
 d=pd.read_csv(file);d['record_id']=file.parent.name;d['start_sec']=d.start_file_index*86400+d.start_qrs_index/200;d['end_sec']=d.end_file_index*86400+d.end_qrs_index/200;rows.append(d)
raw=pd.concat(rows,ignore_index=True);ref=pd.read_csv('/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/timeline_intervals.csv')
raw=raw.sort_values(['record_id','start_sec','end_sec']).reset_index(drop=True);ref=ref.sort_values(['record_id','start_seconds','end_seconds']).reset_index(drop=True)
if len(raw)!=len(ref):raise ValueError('different raw/reference episode counts')
if not (raw.record_id==ref.record_id).all():raise ValueError('different record ids or episode order')
ds=np.abs(raw.start_sec-ref.start_seconds);de=np.abs(raw.end_sec-ref.end_seconds);dd=np.abs((raw.end_sec-raw.start_sec)-raw.af_duration)
summary=pd.DataFrame([dict(raw_files=len(rows),raw_episodes=len(raw),derived_episodes=len(ref),records=raw.record_id.nunique(),max_start_difference=ds.max(),max_end_difference=de.max(),max_duration_vs_reported=dd.max(),count_start_disagreement_gt_1ms=int((ds>.001).sum()),count_end_disagreement_gt_1ms=int((de>.001).sum()),count_reported_duration_diff_gt_5s=int((dd>5).sum()))]);summary.to_csv(out/'iridia_raw_label_parity.csv',index=False);print(summary.to_string(index=False))
