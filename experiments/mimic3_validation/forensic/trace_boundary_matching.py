"""Trace decoded ArNet2 boundary matching using saved predictions and deduplication."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit", base / "07_corrected_validation_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
records = pd.read_csv(base / "tables/bashar_45_records_reconciled.csv")
mismatch = records.loc[records.id_mismatch.fillna(False), "subject_id"]
records = records[records.found & ~records.subject_id.isin(mismatch)].copy()
keep = {}
for _, group in records.groupby("subject_id"):
    group = group.assign(start_dt=pd.to_datetime(group.start_dt), end_dt=pd.to_datetime(group.end_dt))
    union_end = None
    for row in group.sort_values(["start_dt", "wf_filename"]).itertuples():
        stop = (row.end_dt - row.start_dt).total_seconds()
        begin = max(0.0, (union_end - row.start_dt).total_seconds()) if union_end is not None else 0.0
        keep[row.wf_filename] = [(begin, stop)] if begin < stop else []
        union_end = max(union_end, row.end_dt) if union_end is not None else row.end_dt
existing = pd.read_csv(base / "tables/stage1_1to1_timing_errors.csv")
existing = existing.query("detector == 'ArNet2' and strategy == 'bridge60s_min60s'")
output = []
for row in records[records.has_af_ann].itertuples():
    prediction = pd.read_parquet(base / "predictions" / f"{row.wf_filename}.parquet")
    prediction = prediction[prediction.detector.eq("ArNet2")]
    predicted, usable = audit.decode_strict_within_usable(prediction, "bridge60s_min60s")
    predicted = audit.intersect_intervals(audit.merge_intervals(predicted), keep[row.wf_filename])
    usable = audit.intersect_intervals(audit.merge_intervals(usable), keep[row.wf_filename])
    annotation = [(float(row.onset_sec), float(row.offset_sec))]
    overlaps = [(audit.overlap_sec([interval], annotation), interval) for interval in predicted]
    best_overlap, best = max(overlaps, default=(0, None), key=lambda x: x[0])
    if best_overlap == 0:
        best = None
    for boundary, index, ref, edge in [("onset", 0, row.onset_sec, row.ann_touches_start),
                                       ("offset", 1, row.offset_sec, row.ann_touches_end)]:
        if edge:
            continue
        observed = existing[(existing.subject_id == row.subject_id) &
                            existing.wf_filename.eq(row.wf_filename) &
                            existing.boundary.eq(boundary)]
        if len(observed) != 1:
            continue
        endpoint = best[index] if best else np.nan
        inside = bool(best and any(a < endpoint < b for a, b in usable))
        ref_interior = any(a < ref < b for a, b in usable)
        at_edge = bool(best and any(np.isclose(endpoint, x, atol=1e-7, rtol=0)
                                    for interval in usable for x in interval))
        assert inside == bool(observed.matched.iloc[0])
        nearby = prediction[(prediction.start_sec <= ref + 120) & (prediction.end_sec >= ref - 120)]
        output.append(dict(subject_id=row.subject_id, recording=row.wf_filename, boundary=boundary,
                           reference_seconds=ref, reference_inside_usable=ref_interior,
                           matched=inside, best_overlap_seconds=best_overlap,
                           best_start=best[0] if best else np.nan, best_end=best[1] if best else np.nan,
                           endpoint_at_usable_edge=at_edge, endpoint_seconds=endpoint,
                           signed_error_if_eligible=endpoint - ref if inside else np.nan,
                           nearby_prediction_windows=len(nearby),
                           nearby_usable_windows=int(nearby.usable.sum()),
                           nearby_positive_windows=int((nearby.usable & nearby.pred.eq(1)).sum())))
frame = pd.DataFrame(output)
frame.to_csv(base / "forensic/arnet2_boundary_match_trace.csv", index=False)
print("Traced", len(frame), "boundaries")
print(frame.groupby(["boundary", "endpoint_at_usable_edge", "reference_inside_usable"]).size().to_string())
