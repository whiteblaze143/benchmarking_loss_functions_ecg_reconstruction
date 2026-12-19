"""Correct validation provenance in the frozen aggregate table without refitting."""
import csv
from pathlib import Path

experiment = Path(__file__).resolve().parents[1]
source = experiment.parent / "af_density_multiday_termination/results/fixed_baseline_density.csv"
destination = experiment / "results/fixed_baseline_parent_label_correction.csv"
with source.open(newline="") as stream:
    reader = csv.DictReader(stream)
    fields = reader.fieldnames
    rows = list(reader)
assert fields and "validation_scheme" in fields and rows

for row in rows:
    original = row["validation_scheme"]
    assert original in {"LOCO_MultiCohort", "INTERNAL_PATIENT_GROUPED_5FOLD_CV_NOT_EXTERNAL", "NONE"}
    row["parent_validation_scheme"] = original
    row["validation_scheme"] = (
        "INTERNAL_PATIENT_GROUPED_5FOLD_CV" if row["cv_auroc"].strip()
        else "AUROC_UNAVAILABLE"
    )

with destination.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[*fields, "parent_validation_scheme"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} rows, {sum(r['parent_validation_scheme'] == 'LOCO_MultiCohort' and r['cv_auroc'].strip() != '' for r in rows)} AUROCs relabeled")
