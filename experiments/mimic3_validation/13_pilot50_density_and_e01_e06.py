"""Stage 6 & 7: Pilot-50 AF density, E01-E06 termination/recurrence, detector agreement, and adjudication packet."""
import os, sys, glob, json
import numpy as np
import pandas as pd
import wfdb
from scipy.stats import CensoredData, weibull_min
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_pilot50"
PRED_DIR = f"{BASE}/predictions_pilot50"
TAB = f"{BASE}/tables"
FIG = f"{BASE}/figures"
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

def merge_ivs(ivs, gap_tol=0.0):
    if not ivs: return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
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

def subtract_ivs(a, b):
    res = list(a)
    for b0, b1 in b:
        nxt = []
        for a0, a1 in res:
            if b1 <= a0 or b0 >= a1: nxt.append((a0, a1))
            else:
                if b0 > a0: nxt.append((a0, b0))
                if b1 < a1: nxt.append((b1, a1))
        res = nxt
    return res

def decode_within_usable(df_det, strategy, lo=0.0, hi=1e12):
    gap_tol = 60.0 if "bridge60s" in strategy else 0.0
    min_dur = 60.0 if "min60s" in strategy else 0.0
    sub = df_det[(df_det["end_sec"] > lo) & (df_det["start_sec"] < hi)]
    u = sub[sub["usable"]].sort_values(["block_idx", "start_sec"])
    u_ivs = merge_ivs([(max(r.start_sec, lo), min(r.end_sec, hi)) for r in u.itertuples(index=False)], gap_tol=0.0)
    pos = u[u["pred"] == 1]
    p_ivs = [(max(r.start_sec, lo), min(r.end_sec, hi)) for r in pos.itertuples(index=False)]
    dec = []
    for u0, u1 in u_ivs:
        sp = [(max(a, u0), min(b, u1)) for a, b in p_ivs if b > u0 and a < u1]
        if not sp: continue
        m = merge_ivs(sp, gap_tol=gap_tol)
        if min_dur > 0:
            m = [(a, b) for a, b in m if (b - a) >= min_dur]
        dec.extend(m)
    return dec, u_ivs

def episode_rows(wf, sid, label, full_af, full_u):
    for idx_e, (a, b) in enumerate(full_af):
        dur = b - a
        u0, u1 = next((lo, hi) for lo, hi in full_u if lo <= a < b <= hi)
        has_ons = u0 < a
        has_off = b < u1
        next_onset = full_af[idx_e + 1][0] if idx_e + 1 < len(full_af) else np.inf
        rec_event = has_off and next_onset < u1
        rec_time = min(next_onset, u1) - b if has_off else np.nan
        yield {
            "subject_id": sid, "wf_filename": wf, "estimator": label,
            "start_s": a, "end_s": b, "dur_s": dur, "sustained_6m": dur >= 360.0,
            "has_ons": has_ons, "has_off": has_off, "complete": has_ons and has_off,
            "recurrence_followup_s": rec_time, "recurrence_observed": rec_event,
        }


def event_probability(times, events, horizon):
    """Kaplan–Meier event probability, undefined beyond supported follow-up."""
    survival = 1.0
    for time in np.unique(times[(times <= horizon) & events]):
        survival *= 1 - np.sum((times == time) & events) / np.sum(times >= time)
    if not np.any(times >= horizon) and survival > 0:
        return np.nan
    return 1 - survival


def main():
    pilot = pd.read_csv(f"{BASE}/tables/pilot50_selected_cohort.csv")
    pqs = [f"{PRED_DIR}/{wf}.parquet" for wf in pilot["wf_filename"]
           if os.path.isfile(f"{PRED_DIR}/{wf}.parquet")]
    if not pqs:
        print("No Pilot-50 predictions found.")
        return
    preds = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)

    configs = [
        ("ArNet2", "bridge60s_min60s", "ArNet2_decoded"),
        ("ArNet2", "raw", "ArNet2_raw"),
        ("ArNetECG", "bridge60s_min60s", "ArNetECG_decoded"),
        ("ECGFounder_ZNorm_10s", "bridge60s_min60s", "ECGFounder_decoded"),
        ("Consensus_ArNet2_ArNetECG", "bridge60s_min60s", "Consensus_HighConf"),
    ]

    # 1. Fixed-window density at 6, 12, 24, 48, 72h
    win_rows = []
    ep_rows = []
    agree_rows = []

    for wf, g_wf in preds.groupby("wf_filename"):
        sid = int(g_wf["subject_id"].iloc[0])
        max_t = float(g_wf["end_sec"].max())

        # Compute ArNet2 & ArNetECG decoded intervals for consensus & agreement
        a2_af, a2_u = decode_within_usable(g_wf[g_wf["detector"] == "ArNet2"], "bridge60s_min60s", 0.0, max_t)
        ae_af, ae_u = decode_within_usable(g_wf[g_wf["detector"] == "ArNetECG"], "bridge60s_min60s", 0.0, max_t)
        both_u = intersect_ivs(a2_u, ae_u)
        a2_no = subtract_ivs(both_u, a2_af)
        ae_no = subtract_ivs(both_u, ae_af)
        cons_af = intersect_ivs(a2_af, ae_af)
        cons_no = intersect_ivs(a2_no, ae_no)
        cons_known = merge_ivs(cons_af + cons_no, gap_tol=0.0)
        both_u_s = sum(b - a for a, b in both_u)
        agree_s = sum(b - a for a, b in cons_known)
        if both_u_s > 0:
            agree_rows.append({"subject_id": sid, "wf_filename": wf, "common_usable_h": both_u_s / 3600.0, "agreement_frac": agree_s / both_u_s})

        for det_raw, strat, label in configs:
            if det_raw == "Consensus_ArNet2_ArNetECG":
                full_af, full_u = cons_af, cons_known
            else:
                full_af, full_u = decode_within_usable(g_wf[g_wf["detector"] == det_raw], strat, 0.0, max_t)

            for h_name, h_sec in [("6h", 21600.0), ("12h", 43200.0), ("24h", 86400.0), ("48h", 172800.0), ("72h", 259200.0)]:
                if max_t < h_sec * 0.9:
                    continue
                anchor = next((a for a, b in full_u if a + h_sec <= b), None)
                start = 0.0 if anchor is None else anchor
                stop = start + h_sec
                u_h = intersect_ivs(full_u, [(start, stop)])
                u_s = sum(b - a for a, b in u_h)
                if u_s < 0.90 * h_sec:
                    continue
                af_h = intersect_ivs(full_af, u_h)
                af_s = sum(b - a for a, b in af_h)
                bur = af_s / u_s if u_s > 0 else np.nan
                continuous = anchor is not None
                D = charitos_density([(a - start, h_sec if b == stop else b - start) for a, b in af_h], h_sec) if continuous else None
                offs = sum(1 for _, b in af_h if any(u0 < b < u1 for u0, u1 in u_h))
                win_rows.append({
                    "subject_id": sid, "wf_filename": wf, "horizon": h_name, "estimator": label,
                    "window_start_s": start, "usable_h": u_s / 3600.0, "continuous": continuous, "burden": bur, "density": D,
                    "density_defined": D is not None, "density_ge_0_99": (D >= 0.99) if D is not None else False,
                    "n_episodes": len(af_h), "multirun": len(af_h) >= 2,
                    "longest_h": max((b - a for a, b in af_h), default=0.0) / 3600.0,
                    "offsets_observed": offs, "offsets_per_af_h": (offs / (af_s / 3600.0)) if af_s > 0 else np.nan
                })

            ep_rows.extend(episode_rows(wf, sid, label, full_af, full_u))

    wdf = pd.DataFrame(win_rows)
    edf = pd.DataFrame(ep_rows)
    adf = pd.DataFrame(agree_rows)
    wdf.to_csv(f"{TAB}/pilot50_density_windows.csv", index=False)
    edf.to_csv(f"{TAB}/pilot50_episodes.csv", index=False)
    adf.to_csv(f"{TAB}/pilot50_detector_agreement.csv", index=False)

    print("=== PILOT-50 FIXED-WINDOW SUMMARY (ArNet2_decoded) ===")
    sub_a2 = wdf[wdf["estimator"] == "ArNet2_decoded"]
    for h in ["6h", "12h", "24h", "48h", "72h"]:
        g = sub_a2[sub_a2["horizon"] == h]
        if g.empty: continue
        d_def = g["density"].dropna()
        print(f"  {h:3s}: n={len(g):2d} pts | defined D={len(d_def):2d} | D>=0.99={(d_def>=0.99).sum():2d} | multirun={g['multirun'].sum():2d} | med_bur={g['burden'].median():.3f} | med_D={d_def.median() if len(d_def) else np.nan:.3f} | offsets={g['offsets_observed'].sum()}")

    print("\n=== PILOT-50 24h CROSS-ESTIMATOR COMPARISON ===")
    sub24 = wdf[wdf["horizon"] == "24h"].groupby("estimator").agg(
        pts=("subject_id", "nunique"), defined_D=("density_defined", "sum"),
        sat_99=("density_ge_0_99", "sum"), med_bur=("burden", "median"),
        med_ep=("n_episodes", "median"), total_offsets=("offsets_observed", "sum")
    )
    print(sub24.to_string())

    print("\n=== PILOT EPISODE TERMINATION AND RECURRENCE ===")
    for est, g in edf.groupby("estimator"):
        incident = g[g["has_ons"]]
        durs = incident["dur_s"].to_numpy()
        events = incident["has_off"].to_numpy()
        shape = np.nan
        if events.sum() >= 10:
            shape = weibull_min.fit(CensoredData.right_censored(durs, ~events), floc=0)[0]
        for landmark in (360, 1800, 3600, 7200):
            at_risk = durs > landmark
            p = event_probability(durs[at_risk] - landmark, events[at_risk], 3600)
            print(f"{est} landmark_s={landmark} at_risk={at_risk.sum()} termination_1h={p:.3f}")
        offsets = g[g["has_off"]]
        recurrence = event_probability(offsets["recurrence_followup_s"].to_numpy(),
                                       offsets["recurrence_observed"].to_numpy(), 360)
        print(f"{est} incident={len(incident)} observed_offsets={events.sum()} "
              f"weibull_shape={shape:.3f} recurrence_6m={recurrence:.3f}")

if __name__ == "__main__":
    main()
