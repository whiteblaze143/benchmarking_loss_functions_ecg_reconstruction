"""Stage 4a: Prespecified stratified selection of 50 independent pilot patients."""
import pandas as pd
import numpy as np

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
coh = pd.read_csv(f"{BASE}/tables/expansion_1132_header_audit_summary.csv")
recs = pd.read_csv(f"{BASE}/tables/expansion_1132_master_headers.csv")

# Exclude Bashar-45 validation subjects; keep independent Primary with >=1h AF & non-AF chart labels
elig_pts = coh[(coh["priority_tier"] == "Primary_834") & (~coh["in_bashar_45_validation"]) & coh["ge_1h_both"]].copy()
elig_pts["af_prop"] = elig_pts["af_labeled_s"] / (elig_pts["af_labeled_s"] + elig_pts["nonaf_labeled_s"])
elig_pts["af_bin"] = pd.cut(elig_pts["af_prop"], bins=[0, 0.25, 0.60, 1.0], labels=["low_<25%", "mid_25_60%", "high_>60%"])

# Require at least 24 continuous ECG hours and at most 72 cumulative ECG hours.
r_elig = recs[recs["subject_id"].isin(set(elig_pts["subject_id"])) & recs["missing_segment_headers"].eq(0) & (recs["longest_ecg_h"] >= 24.0) & (recs["ecg_h"] <= 72.0)].copy()
r_elig["est_gb"] = r_elig["est_bytes"] / (1024**3)
# Prefer longer continuous ECG among records with the same ABP availability.
r_elig = r_elig.sort_values(["has_abp_layout", "longest_ecg_h", "wf_filename"],
                            ascending=[False, False, True])
best_rec = r_elig.drop_duplicates("subject_id")

cand = elig_pts.merge(best_rec, on="subject_id", suffixes=("_pt", "_rec"))
cand["est_gb"] = cand["est_gb_rec"]
print("Eligible ECG coverage candidates:", len(cand))
print("By AF proportion bin:\n", cand["af_bin"].value_counts())

# Stratified sample of 50 patients across low/mid/high AF proportion (17, 17, 16)
rng = np.random.RandomState(42)
picked = []
for b, n_take in [("low_<25%", 17), ("mid_25_60%", 17), ("high_>60%", 16)]:
    sub = cand[cand["af_bin"] == b].sort_values("subject_id")
    if len(sub) >= n_take:
        idx = rng.choice(len(sub), size=n_take, replace=False)
        picked.append(sub.iloc[idx])
    else:
        picked.append(sub)

pilot = pd.concat(picked, ignore_index=True).sort_values("subject_id").reset_index(drop=True)
pilot["batch_id"] = (np.arange(len(pilot)) // 17) + 1  # 3 batches of ~17 patients (10-25 range)
pilot.to_csv(f"{BASE}/tables/pilot50_selected_cohort.csv", index=False)
print(f"\nSelected Pilot-50: {len(pilot)} patients, {pilot['nonnull_h'].sum():.1f} non-null hours, est {pilot['est_gb'].sum():.2f} GB")
print("Batch breakdown:\n", pilot.groupby("batch_id").agg(patients=("subject_id","count"), hours=("nonnull_h","sum"), est_gb=("est_gb","sum")))
print("ABP available records:", int(pilot["has_abp_layout"].sum()), "/ 50")
