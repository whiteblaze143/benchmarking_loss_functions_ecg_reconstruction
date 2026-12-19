"""Rebuild onset/landmark/horizon risk sets across every proposed W, L and H."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
FROZEN = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0")
ZDIR = Path("/data/mithunmanivannan/datasets/zenodo_23921320")
OUT = ROOT / "experiments/af_density_temporal_scale/results"
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets")
OUT.mkdir(parents=True, exist_ok=True)
PRIVATE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXT / "scripts"))
from importlib import import_module
m = import_module("02_build_four_cohort_manifests")

W_MIN = [15, 30, 60, 120, 180, 360, 720, 1440, 2880, 4320, 5760, 7200]
L_MIN = [1, 3, 6, 15, 30, 60, 120]
H_MIN = [15, 30, 60, 120, 240, 360, 720, 1440]


def get_intervals():
    raw = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    holter = m.build_holter_harmonized_intervals(raw, runs)
    z = pd.read_parquet(ZDIR / "viability_audit_local/rhythm_intervals_gap10s.parquet").assign(cohort="ZENODO")
    return pd.concat([holter, z[["cohort", "patient", "record", "start_sec", "end_sec", "dur_sec", "rhythm"]]], ignore_index=True)


def summarize(df, w_min, l_min, h_min, coverage):
    if df.empty:
        return []
    d = df.copy()
    d["horizon_event"] = ((d.terminated.astype(bool)) & (d.remaining_sec <= h_min * 60)).astype(int)
    d["censored_before_horizon"] = ((~d.terminated.astype(bool)) & (d.remaining_sec < h_min * 60)).astype(int)
    d["resolved"] = ((d.horizon_event == 1) | (d.censored_before_horizon == 0)).astype(int)
    rows=[]
    for cohort,g in d.groupby("cohort"):
        defined=g[g.w6h_density.notna()]
        rows.append({"W_min":w_min,"L_min":l_min,"H_min":h_min,"coverage":coverage,
          "cohort":cohort,"n_eligible_episodes":len(g),"n_patients":g.patient_id.nunique(),
          "n_density_defined":len(defined),"n_events_H":int(g.horizon_event.sum()),
          "n_controls_resolved":int(((g.horizon_event==0)&(g.resolved==1)).sum()),
          "n_censored_before_H":int(g.censored_before_horizon.sum()),
          "median_known_coverage":float(g.historical_coverage.median()),
          "median_density":float(defined.w6h_density.median()) if len(defined) else np.nan,
          "median_burden":float(g.w6h_burden.median()),
          "density_ceiling_pct":float(100*(defined.w6h_density>=1-1e-8).mean()) if len(defined) else np.nan,
          "undefined_zero_burden":int((g.w6h_burden<=1e-12).sum()),
          "density_single_run_n":int((defined.w6h_runs==1).sum()),
          "density_single_run_ceiling_n":int(((defined.w6h_runs==1)&(defined.w6h_density>=1-1e-8)).sum()),
          "max_episodes_per_patient":int(g.patient_id.value_counts().max())})
    return rows


def main():
    iv=get_intervals()
    all_rows=[]
    # One scale changes at a time, plus the required common W sample.
    specs={(w,6,60) for w in W_MIN}
    specs|={(360,l,60) for l in L_MIN}
    specs|={(360,6,h) for h in H_MIN}
    # all triple-scale combinations for clear synthetic/clinical scale interactions are not implied.
    for w,l,h in sorted(specs):
        # Strict primary and 95% point-imputation sensitivity.
        for label, max_unk in [("strict100",0.0),("coverage95",0.05)]:
            risk=m.extract_episodes_from_intervals(iv,lookback_sec=w*60.0,
                landmark_sec=l*60.0,horizon_sec=h*60.0,max_unk_frac=max_unk,
                compute_denom_bounds=True)
            if risk.empty: continue
            # Preserve the helper's canonical strict density as the primary measurement.
            risk["coverage_regime"]=label
            risk["density_unk_as_nonAF"] = risk.w6h_density_unk_as_nonaf if "w6h_density_unk_as_nonaf" in risk else np.nan
            risk["density_unk_as_AF"] = risk.w6h_density_unk_as_af if "w6h_density_unk_as_af" in risk else np.nan
            risk["w6h_density"] = risk.w6h_density
            all_rows += summarize(risk,w,l,h,label)
            risk.to_parquet(PRIVATE/f"riskset_W{w}_L{l}_H{h}_{label}.parquet",index=False)
    pd.DataFrame(all_rows).to_csv(OUT/"timeframe_eligibility_summary.csv",index=False)
    print(pd.DataFrame(all_rows).to_string(index=False))

if __name__=="__main__": main()
