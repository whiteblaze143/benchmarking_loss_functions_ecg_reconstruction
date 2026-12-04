"""Export protocol-named analysis tables from the canonical run outputs."""
from pathlib import Path
from shutil import copyfile

import pandas as pd

tables=Path(__file__).resolve().parent/"tables"
for source,destination in [
    ("window.parquet","window_density_metrics.parquet"),
    ("onset.parquet","onset_aligned_features.parquet"),
    ("landmark.parquet","landmark_density_features.parquet"),
    ("landmark_support.csv","landmark_eligibility.csv"),
]:
    copyfile(tables/source,tables/destination)
d=pd.read_csv(tables/"conditional_termination_and_recurrence_km.csv")
d[d.analysis.str.startswith("offset_")].to_csv(tables/"conditional_termination_probabilities.csv",index=False)
d=pd.read_csv(tables/"primary_survival_checks.csv")
d[d.analysis=="within_between"].to_csv(tables/"within_between_models.csv",index=False)
d=pd.read_csv(tables/"external_paired_patient_bootstrap.csv")
d.to_csv(tables/"incremental_density_value.csv",index=False)
d=pd.read_csv(tables/"fixed_horizon_models.csv")
d[d.analysis.str.startswith("recurrence")].to_csv(tables/"density_reinitiation_models.csv",index=False)
