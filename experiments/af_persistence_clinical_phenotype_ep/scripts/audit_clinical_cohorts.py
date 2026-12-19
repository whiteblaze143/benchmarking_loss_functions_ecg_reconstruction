"""Clinical source coverage, verified keys, and monitoring-relative provenance."""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from audit_zenodo_workbook import FIELDS
from fit_fixed_baseline import baseline_episodes
from audit_fixed_baseline import KEY, baseline, parent

DATA_ROOT = parent.ZDIR.parent
JOIN = ["cohort", "patient_id", "record"]


def compare_dates(value, anchor):
    date = pd.to_datetime(value, errors="raise")
    reference = pd.to_datetime(anchor, errors="raise")
    known = date.notna() & reference.notna()
    return dict(before=int((known & (date < reference)).sum()),
                same_day=int((known & (date == reference)).sum()),
                after=int((known & (date > reference)).sum()), unknown=int((~known).sum()))


def clinical_sources():
    shdb = pd.read_csv(DATA_ROOT / "shdb_af/AdditionalData.csv", dtype=str)
    iridia = pd.read_csv(DATA_ROOT / "iridia_af_8405941_v1.0.1/iridia-af-metadata-v1.0.1.csv", dtype=str)
    workbook = load_workbook(parent.ZDIR / "subject_info.xlsx", read_only=True, data_only=True)
    zenodo = pd.DataFrame(list(workbook.active.values)[2:], columns=FIELDS).replace("?", pd.NA)
    headers = sorted((DATA_ROOT / "ltafdb_1.0.0_reference").glob("*.hea"))
    if any(line.startswith("#") for path in headers for line in path.read_text().splitlines()):
        raise ValueError("LTAFDB header comments require a clinical metadata review")

    shdb_meta = shdb.assign(
        cohort="SHDB", patient_id="SHDB:shdb_" + shdb.Subject_ID, record=shdb.Data_ID,
        age=pd.to_numeric(shdb.Age_at_Holter), sex=shdb.Sex.map({"F": "female", "M": "male"}),
        bmi=pd.to_numeric(shdb.BMI), hf=pd.to_numeric(shdb.CHF),
    )
    iridia_meta = iridia.assign(
        cohort="IRIDIA", patient_id="IRIDIA:" + iridia.patient_id, record=iridia.record_id,
        age=pd.to_numeric(iridia.patient_age), sex=iridia.patient_sex,
    )
    zenodo_id = zenodo.subject_id.astype(str).str.strip().str.zfill(3)
    zenodo_meta = zenodo.assign(
        cohort="ZENODO", patient_id="ZENODO:" + zenodo_id, record=zenodo_id,
        age=pd.to_numeric(zenodo.age_years), sex=zenodo.sex_source_code.map({0: "male", 1: "female"}),
        bmi=pd.to_numeric(zenodo.weight_kg) / (pd.to_numeric(zenodo.height_cm) / 100) ** 2,
        hf=zenodo[["hfref", "hfpef"]].apply(pd.to_numeric).max(axis=1, skipna=False),
    )
    return shdb, iridia, zenodo, headers, pd.concat([shdb_meta, iridia_meta, zenodo_meta], ignore_index=True)


def summarize(data, stage, cohort, window=None):
    # Repeated recordings are averaged within patient before summarizing across patients.
    grouped = data.groupby("patient_id")
    age = grouped.age.mean()
    bmi = grouped.bmi.mean()
    return dict(cohort=cohort, stage=stage, baseline_hours=window, recordings=len(data),
                patients=data.patient_id.nunique(), age_available=int(age.notna().sum()),
                mean_age=age.mean() if age.notna().sum() >= 5 else np.nan, bmi_available=int(bmi.notna().sum()),
                median_bmi=bmi.median() if bmi.notna().sum() >= 5 else np.nan,
                sex_available=int(grouped.sex.count().gt(0).sum()),
                female_patients=int(grouped.sex.apply(lambda series: series.eq("female").any()).sum()),
                hf_available=int(grouped.hf.count().gt(0).sum()),
                hf_patients=int(grouped.hf.max().eq(1).sum()))


def schema_rows(shdb, iridia, zenodo):
    shdb_timing = {
        "Age_at_Holter": "at_monitoring", "Sex": "pre_monitoring",
        "Date_Holter": "monitoring_date", "Holter_start_time": "monitoring_start",
        "Holter_recording_length": "derived_from_target_recording",
        "AF_Type": "potentially_target_derived", "Annotated": "derived_from_target_recording",
        "PPM_on_Holter": "at_monitoring", "PPM_after_Holter": "post_monitoring",
        "Previous_AF_Ablation": "pre_monitoring_by_source_definition",
        "Previously_Documented_AFL": "pre_monitoring_by_source_definition",
        "Echo_Date": "compare_with_monitoring_date",
        "Echo_LAD": "compare_echo_with_monitoring_date", "Echo_LVEF": "compare_echo_with_monitoring_date",
        "Echo_LV_Asynergy": "compare_echo_with_monitoring_date",
    }
    for name in ("Date_1st_AF_Ablation", "Date_Redo_AF_Ablation", "Date_of_First_Diagnosis_of_AF_AFL", "PPM_Date"):
        shdb_timing[name] = "compare_with_monitoring_date"
    for name in ("Ablation1_PVI", "Ablation1_CTI", "Ablation1_Others", "Redo_Detail", "PPM_Indication"):
        shdb_timing[name] = "requires_linked_procedure_date"
    for name in ("Moderate_or_Severe_MR", "Moderate_or_Severe_TR", "Moderate_or_Severe_AS", "Moderate_or_Severe_AR"):
        shdb_timing[name] = "compare_echo_with_monitoring_date"
    iridia_timing = {name: "at_monitoring" for name in ("patient_age", "record_date", "record_start_time")}
    iridia_timing.update(patient_sex="pre_monitoring", record_end_time="post_monitoring",
                         record_seconds="derived_from_target_recording", record_samples="derived_from_target_recording",
                         record_timedelta="derived_from_target_recording")
    for cohort, source, timing in [("SHDB", shdb, shdb_timing), ("IRIDIA", iridia, iridia_timing),
                                   ("ZENODO", zenodo, {"sex_source_code": "pre_monitoring"})]:
        for field in source:
            yield dict(cohort=cohort, source_field=field, records=len(source),
                       observed=int(source[field].notna().sum()),
                       timing=timing.get(field, "identifier" if field in (
                           "Data_ID", "Subject_ID", "subject_id", "patient_id", "record_id") else "undocumented"))
    yield dict(cohort="LTAFDB", source_field="patient_linkable_clinical_metadata",
               records=84, observed=0, timing="unavailable_in_audited_source")


def main():
    shdb, iridia, zenodo, headers, metadata = clinical_sources()
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    # Independent recording-to-patient verification for sources with both identifiers.
    for cohort in ("SHDB", "IRIDIA"):
        records = manifest.loc[manifest.cohort == cohort, JOIN].drop_duplicates()
        source = metadata.loc[metadata.cohort == cohort, JOIN]
        verified = records.merge(source, on=JOIN, validate="one_to_one")
        assert len(verified) == len(records)
    zenodo_records = manifest.loc[manifest.cohort == "ZENODO", ["patient_id", "raw_patient"]].drop_duplicates()
    assert set(zenodo_records.patient_id) <= set(metadata.patient_id)
    assert zenodo_records.patient_id.eq("ZENODO:" + zenodo_records.raw_patient.astype(str).str.zfill(3)).all()

    holter = baseline.build_holter_harmonized_intervals(
        pd.read_parquet(baseline.FROZEN / "stage1/rhythm_intervals.parquet"),
        pd.read_parquet(baseline.FROZEN / "stage2/runs_g0.parquet"),
    )
    rhythm = pd.read_parquet(baseline.ZLOCAL / "rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    intervals = pd.concat([holter, rhythm], ignore_index=True)
    annotated, onset = [], []
    for (cohort, patient, record), group in intervals.groupby(KEY, sort=True):
        key = dict(cohort=cohort, patient_id=f"{cohort}:{patient}", record=record)
        if group.rhythm.eq("AF").any():
            annotated.append(key)
            canonical = baseline.collapse_adjacent_intervals(group)
            if any(run["pre_rhythm"] == "nonAF" for run in baseline.extract_full_af_runs(canonical)):
                onset.append(key)
    fixed = baseline_episodes(intervals)
    stages = [("annotated_af", pd.DataFrame(annotated)), ("known_onset_af", pd.DataFrame(onset)),
              ("six_minute_landmark", manifest),
              ("strict_6h_history", manifest[manifest.is_strict_6h_manifest]),
              ("relaxed_6h_history", manifest[manifest.unk_frac_6h <= 0.05 + 1e-9])]
    for hours in (24, 48, 72):
        stages.append((f"rolling_{hours}h_density", manifest[
            manifest[f"density_unk_as_nonaf_{hours}h"].notna()
            & (manifest[f"unk_frac_{hours}h"] <= 0.05 + 1e-9)]))
    for hours, group in fixed.groupby("baseline_hours"):
        repeated = group.groupby("patient_id").patient_id.transform("size") > 1
        stages.extend([(f"fixed_baseline_{hours}h", group), (f"repeated_fixed_baseline_{hours}h", group[repeated])])

    fields = ["age", "sex", "bmi", "hf"]
    metadata_zenodo = metadata.loc[metadata.cohort == "ZENODO", ["cohort", "patient_id", *fields]]
    metadata_holter = metadata.loc[metadata.cohort != "ZENODO", JOIN + fields]
    rows = [summarize(group, "all_source", cohort) for cohort, group in metadata.groupby("cohort")]
    rows.append(dict(cohort="LTAFDB", stage="all_source", recordings=len(headers), patients=len(headers),
                     age_available=0, bmi_available=0, sex_available=0, hf_available=0))
    for name, eligible in stages:
        for cohort in ("IRIDIA", "LTAFDB", "SHDB", "ZENODO"):
            keys = eligible.loc[eligible.cohort == cohort, JOIN].drop_duplicates()
            source, merge_keys = ((metadata_zenodo, ["cohort", "patient_id"]) if cohort == "ZENODO"
                                  else (metadata_holter, JOIN))
            linked = keys.merge(source, on=merge_keys, how="left", validate="many_to_one")
            rows.append(summarize(linked, name, cohort))

    dates = [dict(source_field=field, **compare_dates(shdb[field], shdb.Date_Holter))
             for field in ("Echo_Date", "Date_1st_AF_Ablation", "Date_Redo_AF_Ablation", "PPM_Date",
                           "Date_of_First_Diagnosis_of_AF_AFL")]
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(schema_rows(shdb, iridia, zenodo)).to_csv(out / "clinical_source_provenance.csv", index=False)
    pd.DataFrame(dates).to_csv(out / "shdb_temporal_clinical_provenance.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "clinical_eligibility_cascade.csv", index=False)


if __name__ == "__main__":
    main()
