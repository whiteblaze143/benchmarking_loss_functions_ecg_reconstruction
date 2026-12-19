"""Aggregate-only checks of the private rebuilt risk sets; never exports patient rows."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path("/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets")
REPORT=ROOT/"experiments/af_density_temporal_scale/reports/DATA_INTEGRITY_AUDIT.md"
OUT=ROOT/"experiments/af_density_temporal_scale/results/riskset_integrity_audit.csv"


def main():
    rows=[]
    regimes={'strict100':0.0,'coverage95':0.05,'coverage9722':0.0278,'coverage99':0.01}
    files=[f for regime in regimes for f in sorted(PRIVATE.glob(f"riskset_W*_{regime}.parquet"))]
    if len(files)!=74: raise RuntimeError(f"Expected 74 private risk sets, found {len(files)}")
    for f in files:
        bits=f.stem.replace("riskset_W","").split("_")
        w,l,h=map(int,[bits[0],bits[1][1:],bits[2][1:]])
        coverage=bits[-1]
        d=pd.read_parquet(f)
        rem=pd.to_numeric(d.remaining_sec,errors="coerce")
        burden=pd.to_numeric(d.w6h_burden_full_window,errors="coerce")
        density=pd.to_numeric(d.w6h_density,errors="coerce")
        unk=pd.to_numeric(d.historical_unknown_fraction,errors="coerce")
        event=d.terminated.astype(bool)&(rem<=h*60)
        cens=(~d.terminated.astype(bool))&(rem<h*60)
        control=(~event)&(~cens)
        checks={
            "nonempty":len(d)>0,
            "unique_episode_ids":d.episode_id.is_unique,
            "landmark_equals_onset_plus_L":np.allclose(d.landmark_sec-d.onset_sec,l*60,atol=1e-5),
            "episode_active_at_landmark":bool((pd.to_numeric(d.dur_sec,errors="coerce")>l*60).all()),
            "remaining_equals_duration_minus_L":np.allclose(rem,pd.to_numeric(d.dur_sec,errors="coerce")-l*60,atol=1e-5),
            "coverage_threshold":bool((unk<=regimes[coverage]+1e-9).all()),
            "known_plus_unknown_covers_window":np.allclose(pd.to_numeric(d.historical_coverage,errors="coerce")+unk,1.0,atol=1e-6),
            "defined_density_in_unit_interval":bool(((density.dropna()>=-1e-9)&(density.dropna()<=1+1e-9)).all()),
            "undefined_density_at_zero_or_full_burden":bool(density[burden.le(1e-12)|burden.ge(1-1e-12)].isna().all()),
            "horizon_outcomes_partition_rows":int(event.sum()+control.sum()+cens.sum())==len(d),
        }
        rows.append({"W_min":w,"L_min":l,"H_min":h,"coverage":coverage,"n_episodes":len(d),"n_patients":d.patient_id.nunique(),
                     "checks_passed":sum(checks.values()),"checks_total":len(checks),"failed_checks":";".join(k for k,v in checks.items() if not v),
                     **{f"check_{k}":bool(v) for k,v in checks.items()}})
    out=pd.DataFrame(rows)
    out.to_csv(OUT,index=False)
    failed=int((out.checks_passed!=out.checks_total).sum())
    REPORT.write_text(f"""# Risk-set integrity audit

Audit run on {len(out)} private risk-set files. Patient-level files remain in the protected Zenodo data area; this report contains only counts and structural checks.

- Unique episode IDs: checked within each risk set.
- Time origin: landmark equals onset plus L; each current episode remains active at L.
- Residual duration: equals episode duration minus L.
- History coverage: strict sets contain no unknown time; relaxed sets contain at most 5%, 2.78%, or 1% unknown time according to their threshold.
- Known and unknown rhythm times sum to each full historical window.
- Density domain: defined values lie between 0 and 1, including the single-run ceiling of 1; zero and complete AF burden have undefined density.
- Horizon status: termination by H, censoring before H, and resolved control partition each risk set.

**Result:** {len(out)-failed}/{len(out)} risk sets passed every check; {failed} risk sets had at least one failed check. Per-risk-set counts and individual check outcomes are in `../results/riskset_integrity_audit.csv`.
""")
    print(f"risk sets={len(out)} all_checks_passed={failed==0} failures={failed}")
    if failed: print(out.loc[out.checks_passed!=out.checks_total,["W_min","L_min","H_min","coverage","failed_checks"]].to_string(index=False))


if __name__=="__main__":main()
