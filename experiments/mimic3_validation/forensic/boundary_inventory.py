"""Inventory workbook boundary values and existing matching outcomes."""
from pathlib import Path
import datetime

import openpyxl
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
workbook = openpyxl.load_workbook(BASE / "data/Annotations_MIMIC_III_batch1.xlsx", data_only=True)
sheet = workbook["Sheet1"]
parsed = pd.read_csv(BASE / "tables/bashar_45_workbook_parsed.csv")
records = pd.read_csv(BASE / "tables/bashar_45_records_reconciled.csv")
matches = pd.read_csv(BASE / "tables/stage1_1to1_timing_errors.csv")
old = pd.read_csv(BASE / "tables/bashar_45_timing_errors.csv")
rows = []
for item in parsed.itertuples(index=False):
    rec = records.loc[(records.subject_id == item.subject_id) &
                      (records.wf_filename == item.wf_filename)]
    if len(rec) != 1:
        raise ValueError(f"Expected one header record for {item.wf_filename}")
    rec = rec.iloc[0]
    start = pd.to_datetime(rec.start_dt) if pd.notna(rec.start_dt) else pd.NaT
    for boundary, offset in (("onset", 2), ("offset", 3)):
        cell = sheet.cell(item.excel_row, 3 + 4 * (item.slot - 1) + offset)
        value = cell.value
        sec = getattr(item, boundary + "_sec")
        selection = ((matches.subject_id == item.subject_id) &
                     matches.wf_filename.eq(item.wf_filename) &
                     matches.detector.eq("ArNet2") &
                     matches.strategy.eq("bridge60s_min60s") &
                     matches.boundary.eq(boundary))
        selected = matches[selection]
        previous = old[(old.subject_id == item.subject_id) &
                       old.wf_filename.eq(item.wf_filename) &
                       old.detector.eq("ArNet2") &
                       old.strategy.eq("bridge60s_min60s") &
                       old.boundary.eq(boundary)]
        has_seconds = pd.notna(sec)
        fs = float(rec.fs) if pd.notna(rec.fs) else float("nan")
        rows.append(dict(excel_row=item.excel_row, slot=item.slot, subject_id=item.subject_id,
                         recording=item.wf_filename, af_status=item.af_status, boundary=boundary,
                         workbook_value=repr(value), workbook_value_type=type(value).__name__,
                         workbook_number_format=cell.number_format, parsed_seconds=sec,
                         header_start=rec.start_dt, header_end=rec.end_dt,
                         header_clock_source=rec.clock_source, sample_rate_hz=fs,
                         sample_index=round(sec * fs) if has_seconds and pd.notna(fs) else None,
                         boundary_absolute=(start + pd.to_timedelta(sec, unit="s"))
                             if has_seconds and pd.notna(start) else None,
                         in_record=bool(0 <= sec <= rec.total_samples / fs)
                             if has_seconds and pd.notna(fs) else None,
                         reference_touches_record_edge=getattr(rec, "ann_touches_start" if boundary == "onset" else "ann_touches_end"),
                         id_mismatch=rec.id_mismatch,
                         corrected_match=selected.matched.iloc[0] if len(selected) == 1 else None,
                         corrected_error_s=selected.signed_err_s.iloc[0] if len(selected) == 1 else None,
                         original_error_s=previous.err_sec.iloc[0] if len(previous) == 1 else None))
output = pd.DataFrame(rows)
output.to_csv(BASE / "forensic/bashar_boundary_inventory.csv", index=False)
print("Exported", len(output), "boundary rows")
print(output[output.parsed_seconds.notna()].groupby(["boundary", "corrected_match"], dropna=False).size())
