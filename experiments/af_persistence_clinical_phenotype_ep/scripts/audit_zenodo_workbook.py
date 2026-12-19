"""Verify Zenodo v6 workbook provenance and emit aggregate schema coverage."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from replay_predictive_uncertainty import parent


FIELDS = (
    "subject_id", "sex_source_code", "age_years", "height_cm", "weight_kg", "alcohol_source_code",
    "smoking", "physical_inactivity", "excessive_physical_activity", "familial_af", "sleep_apnoea",
    "hyperlipidaemia", "hyperglycaemia", "impaired_fasting_glycaemia", "hyperthyroidism",
    "adrenal_hyperfunction", "hfref", "hfpef", "coronary_artery_disease", "chronic_kidney_disease",
    "copd_asthma", "stroke_tia", "metabolic_syndrome", "elevated_blood_pressure_criterion",
    "elevated_triglyceride_criterion", "low_hdl_criterion", "elevated_waistline_criterion",
    "impaired_glucose_tolerance_diabetes", "hypertension_stage", "antihypertensive_treatment",
    "antihypertensive_medication_text", "other_medication_text",
)


def main():
    root = parent.ZDIR
    workbook_path = root / "subject_info.xlsx"
    metadata = json.loads((root / "provenance/release_metadata_refetched.json").read_text())
    source = next(file for file in metadata["files"] if file["key"] == workbook_path.name)
    digest = hashlib.md5(workbook_path.read_bytes()).hexdigest()
    assert metadata["id"] == 23921320 and source["checksum"] == f"md5:{digest}"

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    assert len(workbook.worksheets) == 1
    sheet = workbook.active
    first, second, *data = list(sheet.values)
    assert len(first) == 32 and len(data) == 39
    ids = {str(row[0]).strip().zfill(3) for row in data}
    assert len(ids) == 39
    raw_ecg_ids = {path.name.removesuffix("_ECG.mat") for path in root.glob("*_ECG.mat")}
    assert ids == raw_ecg_ids
    manifest = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet",
                               columns=["cohort", "raw_patient"])
    manifest_ids = {str(value).strip().zfill(3)
                    for value in manifest.loc[manifest.cohort == "ZENODO", "raw_patient"]}
    assert manifest_ids <= ids

    clinical = pd.DataFrame(data, columns=FIELDS)
    rows = []
    for index, (header, subheader) in enumerate(zip(first, second)):
        present = sum(row[index] is not None and str(row[index]).strip() != "" for row in data)
        unknown = sum(str(row[index]).strip() == "?" for row in data)
        rows.append(dict(
            excel_column=get_column_letter(index + 1), normalized_name=FIELDS[index],
            source_label=(subheader or header).strip(),
            source_group=first[22] if 22 <= index <= 27 else "",
            observed=present - unknown, explicit_unknown=unknown, blank=len(data) - present,
        ))
    out = Path(__file__).resolve().parents[1] / "results" / "zenodo_v6_workbook_schema.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    numeric = clinical.drop(columns=["subject_id", "antihypertensive_medication_text", "other_medication_text"])
    numeric = numeric.replace("?", pd.NA).apply(pd.to_numeric, errors="raise")
    bmi = numeric.weight_kg / (numeric.height_cm / 100) ** 2
    summary = {
        "male": numeric.sex_source_code.eq(0).sum(), "female": numeric.sex_source_code.eq(1).sum(),
        "age_min": numeric.age_years.min(), "age_max": numeric.age_years.max(),
        "age_mean": numeric.age_years.mean(), "bmi_median": bmi.median(),
        "hypertension_stage_positive": numeric.hypertension_stage.gt(0).sum(),
        "hfpef_positive": numeric.hfpef.eq(1).sum(), "hfpef_missing": numeric.hfpef.isna().sum(),
        "hfref_positive": numeric.hfref.eq(1).sum(), "hfref_missing": numeric.hfref.isna().sum(),
        "hyperlipidaemia_positive": numeric.hyperlipidaemia.eq(1).sum(),
        "familial_af_positive": numeric.familial_af.eq(1).sum(),
    }
    pd.DataFrame(summary.items(), columns=["measure", "value"]).to_csv(
        out.with_name("zenodo_v6_workbook_summary.csv"), index=False)
    print(f"Workbook checksum {digest}; {len(ids)} ECG subjects; {len(manifest_ids)} matched analysis subjects")


if __name__ == "__main__":
    main()
