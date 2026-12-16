# Zenodo v6 clinical workbook

The local subject workbook matches the MD5 from the archived official metadata for record 23921320. It contains one worksheet, two header rows, 32 source columns, and 39 unique subjects. Version-specific subject identifiers match all 39 ECG filename stems and all 21 Zenodo patients in the multiscale manifest. Joins use normalized identifiers, with leading zeroes restored where spreadsheet cells contain integers.

The schema CSV preserves source labels and the metabolic syndrome header group, and counts observed values, explicit question marks, and blanks separately. The summary reproduces the reported sex counts, age range, BMI, hypertension, heart failure, hyperlipidaemia, and familial AF counts. BMI was derived from height and weight. The aggregate outputs contain no subject identifiers or medication text.

The workbook has no columns for quantitative LAD, quantitative LVEF, cardioversion, ablation, or medication administration times. The audit used the archived release metadata because the live Zenodo page was unavailable through the browser tool. Treatment parsing and clinical model adjustment remain pending.
