#!/home/mithunmanivannan/.venv/bin/python3
"""
Stage D: Post-AF Pause Feasibility Audit (3s and 5s RR intervals from verified WFDB
beat annotations in LTAFDB & SHDB) and Corrected 30s vs 6m ARC Discordance Audit.
Outputs in experiments/density_af_clinical_endpoints/:
  - post_af_pause_feasibility.csv
  - arc_threshold_discordance_corrected.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import wfdb
import yaml

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
FROZEN = ROOT / "experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0"
COHORTS_YAML = ROOT / "experiments/entrench_af/config/cohorts.yaml"
OUT_DIR = ROOT / "experiments/density_af_clinical_endpoints"

NON_BEAT_SYMBOLS = {"+", "~", "|", "s", "T", "*", "D", "=", '"', "@", "[", "]", "!", "x", "(", ")", "p", "t", "u", "`", "'", "^"}


def run_pause_feasibility(ri: pd.DataFrame, runs_g0: pd.DataFrame, bs: pd.DataFrame):
    print("--- Running Post-AF Pause Feasibility Audit ---")
    with open(COHORTS_YAML) as f:
        cfg = yaml.safe_load(f)

    # Map (cohort, record) -> (fs, base_dir)
    fs_map = {(r["cohort"], r["record"]): float(r["fs"]) for _, r in bs.iterrows()}
    term_runs = runs_g0[(~runs_g0["boundary_censored_start"]) & (~runs_g0["boundary_censored_end"])].copy()

    # Check SBR tags following AF offset
    pause_rows = []
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        sub = term_runs[term_runs["cohort"] == coh]
        n_sbr = int((sub["next_rhythm_class"] == "SINUS_BRADYCARDIA").sum())
        n_sin = int((sub["next_rhythm_class"] == "CONFIRMED_SINUS_N").sum())

        if coh == "IRIDIA":
            pause_rows.append({
                "cohort": coh, "beat_annotations_available": False,
                "n_terminated_episodes": len(sub), "n_patients": int(sub["patient"].nunique()),
                "n_post_offset_sbr_tag": n_sbr, "n_post_offset_sinus_tag": n_sin,
                "n_ep_with_rr_ge_3s_in_60s": np.nan, "n_pts_rr_ge_3s": np.nan,
                "n_ep_with_rr_ge_5s_in_60s": np.nan, "n_pts_rr_ge_5s": np.nan,
                "notes": "IRIDIA lacks reference beat annotations in frozen WFDB directory",
            })
            continue

        base = Path(cfg["cohorts"][coh]["base_dir"])
        ep_ge3, ep_ge5 = 0, 0
        pts_ge3, pts_ge5 = set(), set()
        n_checked = 0
        for rec, grp in sub.groupby("record"):
            fs = fs_map.get((coh, rec), 128.0 if coh == "LTAFDB" else 250.0)
            try:
                if coh == "LTAFDB":
                    ann = wfdb.rdann(str(base / rec), "atr")
                else:
                    ext = "qrs" if (base / f"{rec}.qrs").exists() else "atr"
                    ann = wfdb.rdann(str(base / rec), ext)
                beats = np.sort(np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym not in NON_BEAT_SYMBOLS], dtype=float) / fs)
            except Exception:
                continue

            for _, r in grp.iterrows():
                t0 = float(r["offset_sec"])
                # Beats in [t0 - 2s, t0 + 60s]
                lo = int(np.searchsorted(beats, t0 - 2.0, side="left"))
                hi = int(np.searchsorted(beats, t0 + 60.0, side="right"))
                b_win = beats[lo:hi]
                if len(b_win) >= 2:
                    n_checked += 1
                    max_rr = float(np.max(np.diff(b_win)))
                    if max_rr >= 3.0:
                        ep_ge3 += 1
                        pts_ge3.add(r["patient"])
                    if max_rr >= 5.0:
                        ep_ge5 += 1
                        pts_ge5.add(r["patient"])

        pause_rows.append({
            "cohort": coh, "beat_annotations_available": True,
            "n_terminated_episodes": len(sub), "n_patients": int(sub["patient"].nunique()),
            "n_post_offset_sbr_tag": n_sbr, "n_post_offset_sinus_tag": n_sin,
            "n_ep_with_rr_ge_3s_in_60s": ep_ge3, "n_pts_rr_ge_3s": len(pts_ge3),
            "n_ep_with_rr_ge_5s_in_60s": ep_ge5, "n_pts_rr_ge_5s": len(pts_ge5),
            "notes": f"Checked {n_checked} episodes; unverified RR gaps may reflect missed R-peaks/artifact requiring ECG adjudication",
        })

    p_df = pd.DataFrame(pause_rows)
    p_df.to_csv(OUT_DIR / "post_af_pause_feasibility.csv", index=False)
    print(p_df[["cohort", "beat_annotations_available", "n_terminated_episodes", "n_post_offset_sbr_tag", "n_ep_with_rr_ge_3s_in_60s", "n_pts_rr_ge_3s", "n_ep_with_rr_ge_5s_in_60s", "n_pts_rr_ge_5s"]].to_string(index=False))


def run_arc_discordance(ri: pd.DataFrame, runs_g0: pd.DataFrame, bs: pd.DataFrame):
    print("\n--- Running ARC 30s vs 6m Threshold Discordance Audit ---")
    # Known rhythm duration per (cohort, record)
    known_dur = ri[ri["rhythm"] != "unknown"].groupby(["cohort", "record"])["dur_sec"].sum().to_dict()
    all_recs = bs[["cohort", "record", "patient"]].drop_duplicates().reset_index(drop=True)

    rows = []
    for def_name in ["raw_AF_occupancy", "harmonized_runs_g0", "AF_plus_AFL_only", "AF_AFL_AT_organized"]:
        disc_recs = []
        for _, rr in all_recs.iterrows():
            coh, rec, pt = rr["cohort"], rr["record"], f"{rr['cohort']}:{rr['patient']}"
            k_dur = float(known_dur.get((coh, rec), 0.0))
            if k_dur <= 0:
                continue
            if def_name == "harmonized_runs_g0":
                sub = runs_g0[(runs_g0["cohort"] == coh) & (runs_g0["record"] == rec)]
                durs = sub["dur_sec"].values if len(sub) else np.array([])
                occ_sec = float(sub["af_only_dur_sec"].sum()) if len(sub) else 0.0
            else:
                g = ri[(ri["cohort"] == coh) & (ri["record"] == rec)]
                if def_name == "raw_AF_occupancy":
                    sub = g[g["rhythm"] == "AF"]
                elif def_name == "AF_plus_AFL_only":
                    sub = g[(g["rhythm"] == "AF") | (g["rhythm_native"] == "AFL")]
                else:
                    sub = g[(g["rhythm"] == "AF") | (g["rhythm_class"] == "ORGANIZED_ATRIAL")]
                durs = sub["dur_sec"].values if len(sub) else np.array([])
                occ_sec = float(durs.sum()) if len(durs) else 0.0

            if len(durs) == 0:
                continue
            max_d = float(np.max(durs))
            if (max_d >= 30.0 - 1e-9) and (max_d < 360.0 - 1e-9):
                disc_recs.append({
                    "cohort": coh, "record": rec, "patient": pt,
                    "n_ep_ge30s": int(np.sum(durs >= 30.0)),
                    "cum_af_min": occ_sec / 60.0,
                    "burden_pct": 100.0 * occ_sec / k_dur,
                    "max_ep_sec": max_d,
                })
        ddf = pd.DataFrame(disc_recs)
        rows.append({
            "definition": def_name,
            "n_discordant_recordings": len(ddf),
            "n_discordant_patients": int(ddf["patient"].nunique()) if len(ddf) else 0,
            "total_cum_af_hours": float(ddf["cum_af_min"].sum() / 60.0) if len(ddf) else 0.0,
            "median_burden_pct": float(ddf["burden_pct"].median()) if len(ddf) else 0.0,
            "max_burden_pct": float(ddf["burden_pct"].max()) if len(ddf) else 0.0,
            "n_with_burden_ge_1pct": int((ddf["burden_pct"] >= 1.0).sum()) if len(ddf) else 0,
            "max_episodes_in_recording": int(ddf["n_ep_ge30s"].max()) if len(ddf) else 0,
        })
    arc_df = pd.DataFrame(rows)
    arc_df.to_csv(OUT_DIR / "arc_threshold_discordance_corrected.csv", index=False)
    print(arc_df.to_string(index=False))


def main():
    ri = pd.read_parquet(FROZEN / "stage1/rhythm_intervals.parquet")
    runs_g0 = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet")
    bs = pd.read_parquet(FROZEN / "stage1/beat_summary.parquet")
    run_pause_feasibility(ri, runs_g0, bs)
    run_arc_discordance(ri, runs_g0, bs)


if __name__ == "__main__":
    main()
