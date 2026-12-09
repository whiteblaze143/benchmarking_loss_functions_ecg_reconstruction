"""Part 5: Reconciled window eligibility denominator ledger across 6h, 12h, 24h, 48h, 72h for Pilot-50."""
import os, sys, glob
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_pilot50"
PRED_DIR = f"{BASE}/predictions_pilot50"
OUT = f"{BASE}/validity"

def merge_ivs(ivs, gap_tol=0.0):
    if not ivs: return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return [(float(a), float(b)) for a, b in out]

def intersect_ivs(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo: out.append((lo, hi))
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return out

def decode_within_usable(df_det):
    u = df_det[df_det["usable"]].sort_values(["block_idx", "start_sec"])
    u_ivs = merge_ivs([(float(r.start_sec), float(r.end_sec)) for r in u.itertuples(index=False)], gap_tol=1.0)
    pos = u[u["pred"] == 1]
    p_ivs = [(float(r.start_sec), float(r.end_sec)) for r in pos.itertuples(index=False)]
    dec = []
    for u0, u1 in u_ivs:
        sp = [(max(a, u0), min(b, u1)) for a, b in p_ivs if b > u0 and a < u1]
        if not sp: continue
        m = [x for x in merge_ivs(sp, gap_tol=60.0) if (x[1] - x[0]) >= 60.0]
        dec.extend(m)
    return dec, u_ivs

def main():
    pilot = pd.read_csv(f"{OUT}/pilot50_authoritative_manifest.csv")
    pqs = sorted(glob.glob(f"{PRED_DIR}/*.parquet"))
    assert len(pqs) == 50
    preds = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)

    # Parse physical ECG hours per pilot record from master header
    phys_map = {}
    for r in pilot.itertuples(index=False):
        phys_map[r.wf_filename] = (float(r.duration_h), float(r.nonnull_h))

    rows = []
    for h_name, h_sec in [("6h", 21600.0), ("12h", 43200.0), ("24h", 86400.0), ("48h", 172800.0), ("72h", 259200.0)]:
        h_hr = h_sec / 3600.0
        n_hdr = int((pilot["duration_h"] >= h_hr * 0.90).sum())
        n_phys = int(((pilot["duration_h"] >= h_hr * 0.90) & (pilot["nonnull_h"] >= h_hr * 0.90)).sum())

        for det in ["ArNet2", "ArNetECG"]:
            n_det_90 = n_det_100 = n_mixed_90 = n_defD_90 = n_multi_90 = 0
            n_elig_ep = n_obs_off = n_cens = 0
            for wf, g_wf in preds.groupby("wf_filename"):
                if phys_map.get(wf, (0, 0))[0] < h_hr * 0.90:
                    continue
                af, u = decode_within_usable(g_wf[g_wf["detector"] == det])
                u_h = intersect_ivs(u, [(0.0, h_sec)])
                u_s = sum(b - a for a, b in u_h)
                if u_s >= 0.90 * h_sec:
                    n_det_90 += 1
                    if u_s >= 0.995 * h_sec:
                        n_det_100 += 1
                    af_h = intersect_ivs(af, u_h)
                    af_s = sum(b - a for a, b in af_h)
                    if 0 < af_s < u_s:
                        n_mixed_90 += 1
                        D = charitos_density(af_h, h_sec)
                        if D is not None:
                            n_defD_90 += 1
                    if len(af_h) >= 2:
                        n_multi_90 += 1
                    for a, b in af_h:
                        blk = next(((u0, u1) for u0, u1 in u_h if u0 - 1e-6 <= a and a <= u1 + 1e-6), None)
                        if blk and a > blk[0] + 1.0:
                            n_elig_ep += 1
                            if b < blk[1] - 1.0:
                                n_obs_off += 1
                            else:
                                n_cens += 1

            rows.append({
                "window": h_name, "detector": f"{det}_decoded",
                "header_eligible": n_hdr, "phys_ecg_ge90pct": n_phys,
                "detector_cov_ge90pct": n_det_90, "fully_observed_100pct": n_det_100,
                "mixed_rhythm_ge90pct": n_mixed_90, "defined_density_ge90pct": n_defD_90,
                "multiple_runs_ge90pct": n_multi_90, "eligible_index_episodes": n_elig_ep,
                "observed_offsets": n_obs_off, "right_censored_episodes": n_cens
            })

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/pilot50_window_eligibility_ledger.csv", index=False)
    print("=== PILOT-50 WINDOW ELIGIBILITY LEDGER ===")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
