"""Phase 4 Prep: Build 1,132 / 834 AF-enriched expansion cohort from Ext-PPG metadata, excluding Bashar-45."""
import pandas as pd

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
EXT_PARQ = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit/work/metadata_slim.parquet"

bashar = pd.read_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv")
bashar_sids = set(bashar["subject_id"].astype(str)) | set(bashar["wf_pdir"].str.lstrip("p0").astype(str))
print(f"Bashar exclusion subject IDs ({len(bashar_sids)}): {sorted(bashar_sids)[:10]}...")

df = pd.read_parquet(EXT_PARQ, columns=[
    "patient", "subject_id", "icustay_id", "record_id", "event_id",
    "event_time", "start_segment", "event_rhythm", "vector_10s_ecg_sqi_has", "vector_10s_abp_sqi_has"
])
df["is_af"] = df["event_rhythm"] == "AF"
af_pats = set(df.loc[df["is_af"], "patient"].unique())
sub = df[df["patient"].isin(af_pats)].copy()

# Deduplicate repeated segments per chart event for event counts
pat_summary = sub.groupby("patient").agg(
    subject_id=("subject_id", "first"),
    n_icustays=("icustay_id", "nunique"),
    n_records=("record_id", "nunique"),
    total_segments=("record_id", "size"),
    af_segments=("is_af", "sum"),
    nonaf_segments=("is_af", lambda s: (~s).sum()),
    distinct_events=("event_id", "nunique"),
    distinct_rhythms=("event_rhythm", "nunique"),
    first_af_time=("event_time", "min"),
    last_af_time=("event_time", "max"),
    ecg_sqi_frac=("vector_10s_ecg_sqi_has", "mean"),
    abp_sqi_frac=("vector_10s_abp_sqi_has", "mean"),
).reset_index()

# Sweep the absolute 30-second excerpts once per patient. A second
# covered by conflicting chart labels belongs to neither category.
sub["start"] = pd.to_datetime(sub["start_segment"], errors="raise")
sub["rhythm"] = sub["is_af"].map({True: "af", False: "nonaf"})
sub.loc[sub["event_rhythm"].isna() | sub["event_rhythm"].eq("OTHER"), "rhythm"] = "unknown"
intervals = sub[["patient", "start", "rhythm"]].drop_duplicates()
edges = pd.concat([
    intervals.assign(delta=1),
    intervals.assign(start=intervals["start"] + pd.Timedelta(seconds=30), delta=-1),
])
active = edges.groupby(["patient", "start", "rhythm"])["delta"].sum().unstack(fill_value=0)
active = active.reindex(columns=["af", "nonaf", "unknown"], fill_value=0).groupby(level="patient").cumsum()
times = active.index.to_frame(index=False)
seconds = (times.groupby("patient")["start"].shift(-1) - times["start"]).dt.total_seconds().fillna(0)
seconds.index = active.index
exclusive = active.gt(0) & active.gt(0).sum(axis=1).eq(1).to_numpy()[:, None]
duration = exclusive.mul(seconds, axis=0).groupby(level="patient").sum()
pat_summary = pat_summary.merge(duration[["af", "nonaf"]].add_suffix("_labeled_s"),
                                left_on="patient", right_index=True, validate="one_to_one")
af_bounds = sub[sub["is_af"]].groupby("patient")["event_time"].agg(["min", "max"])
pat_summary["first_af_time"] = pat_summary["patient"].map(af_bounds["min"])
pat_summary["last_af_time"] = pat_summary["patient"].map(af_bounds["max"])

pat_summary["has_both_af_nonaf"] = (pat_summary["af_labeled_s"] > 0) & (pat_summary["nonaf_labeled_s"] > 0)
pat_summary["priority_tier"] = pat_summary["has_both_af_nonaf"].map({True: "Primary_834", False: "Secondary_298"})
pat_summary["in_bashar_45_validation"] = pat_summary["subject_id"].astype(str).isin(bashar_sids)
pat_summary.to_csv(f"{BASE}/tables/mimic3_expansion_1132_cohort.csv", index=False)

print("Total AF-enriched patients:", len(pat_summary))
print("Priority counts:\n", pat_summary["priority_tier"].value_counts())
print("Overlap with Bashar-45 validation:", pat_summary.groupby("priority_tier")["in_bashar_45_validation"].sum().to_dict())
