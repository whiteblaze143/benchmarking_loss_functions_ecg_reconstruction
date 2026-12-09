"""Lock authoritative Pilot-50 manifest, isolate stale prediction files, and reconcile 567 vs 1007 offsets."""
import os, glob, shutil
import pandas as pd

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
PRED_DIR = f"{BASE}/predictions_pilot50"
STALE_DIR = f"{BASE}/stale_predictions_pilot50"
os.makedirs(STALE_DIR, exist_ok=True)

pilot = pd.read_csv(f"{BASE}/tables/pilot50_selected_cohort.csv")
locked_wfs = set(pilot["wf_filename"].astype(str))
locked_sids = set(pilot["subject_id"].astype(int))
assert len(pilot) == 50 and len(locked_wfs) == 50 and len(locked_sids) == 50

all_pqs = sorted(glob.glob(f"{PRED_DIR}/*.parquet"))
kept, moved = [], []
for p in all_pqs:
    wf = os.path.basename(p)[:-8]
    if wf in locked_wfs:
        df = pd.read_parquet(p, columns=["subject_id"])
        assert set(df["subject_id"].astype(int)).issubset(locked_sids)
        kept.append(wf)
    else:
        shutil.move(p, os.path.join(STALE_DIR, os.path.basename(p)))
        moved.append(wf)

print(f"Authoritative Pilot-50 manifest: {len(locked_sids)} patients, {len(locked_wfs)} records")
print(f"predictions_pilot50 kept={len(kept)}, moved_to_stale={len(moved)}")
assert len(kept) == 50, f"Expected 50 kept, got {len(kept)}"

# Save authoritative manifest
pilot.to_csv(f"{BASE}/validity/pilot50_authoritative_manifest.csv", index=False)
pd.DataFrame({"stale_wf_filename": moved}).to_csv(f"{BASE}/validity/pilot50_stale_files_isolated.csv", index=False)
