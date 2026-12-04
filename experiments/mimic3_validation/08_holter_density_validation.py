from waveform_blocks import continuous_ecg
"""Stage 2: Direct density reconstruction validation on IRIDIA-AF, SHDB-AF, and LTAFDB
using the exact same 4 frozen detectors and 6 temporal decoding strategies intended for MIMIC."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import wfdb
import joblib
import torch
import tensorflow as tf
import neurokit2 as nk
from scipy.signal import resample
from scipy.stats import spearmanr, weibull_min

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from metrics import charitos_density
from rr_features import features as rr_features, layout as rr_layout
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_prediction_v7p/src")
from foundation_adapters import get_model_adapter
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_v8/src")
from v8_m3_ecgfounder_matched_eval import fit_ecgfounder_head, gpu_resample_and_optionally_znorm

BASE = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation")
CACHE_DIR = BASE / "work" / "holter_preds"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
TAB = BASE / "tables"

LTAF_DIR = Path("/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference")
SHDB_DIR = Path("/data/mithunmanivannan/datasets/shdb_af")
IRIDIA_H5 = Path("/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/ecg_hdf5")
RR_BASE = Path("/data/mithunmanivannan/codex_artifacts/af_density_20261120/rr_baseline_v1")

STRATEGIES = ["raw", "min60s", "bridge30s", "bridge60s_min60s", "bridge120s_min60s", "bridge300s_min60s"]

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

def clip_ivs(ivs, lo, hi):
    out = []
    for a, b in ivs:
        c, d = max(a, lo), min(b, hi)
        if d > c:
            out.append((c, d))
    return out

def decode_ivs(df_det, strategy, lo, hi):
    gap_tol = 0.0
    if "bridge30s" in strategy: gap_tol = 30.0
    elif "bridge60s" in strategy: gap_tol = 60.0
    elif "bridge120s" in strategy: gap_tol = 120.0
    elif "bridge300s" in strategy: gap_tol = 300.0
    min_dur = 60.0 if "min60s" in strategy else 0.0
    sub = df_det[(df_det["end_sec"] > lo) & (df_det["start_sec"] < hi)]
    u = sub[sub["usable"]].sort_values("start_sec")
    u_ivs = merge_ivs([(max(r.start_sec, lo), min(r.end_sec, hi)) for r in u.itertuples(index=False)], gap_tol=0.0)
    pos = u[u["pred"] == 1]
    p_ivs = [(max(r.start_sec, lo), min(r.end_sec, hi)) for r in pos.itertuples(index=False)]
    decoded = []
    for u0, u1 in u_ivs:
        sp = [(max(a, u0), min(b, u1)) for a, b in p_ivs if b > u0 and a < u1]
        if not sp: continue
        m = merge_ivs(sp, gap_tol=gap_tol)
        if min_dur > 0:
            m = [(a, b) for a, b in m if (b - a) >= min_dur]
        decoded.extend(m)
    return decoded, u_ivs

def load_holter_signal(ds, rid):
    if ds == "LTAFDB":
        rec = wfdb.rdrecord(str(LTAF_DIR / rid), channels=[0])
        return rec.p_signal[:, 0].astype(np.float32), float(rec.fs)
    elif ds == "SHDB-AF":
        rec = wfdb.rdrecord(str(SHDB_DIR / rid), channels=[0])
        return rec.p_signal[:, 0].astype(np.float32), float(rec.fs)
    else:
        with h5py.File(IRIDIA_H5 / rid / f"{rid}_ecg_00.h5", "r") as f:
            sig = f["ecg"][:, 0].astype(np.float32)
        return sig, 200.0

def run_detectors_on_records(rec_list, models):
    dev, adapter, sc_z, clf_z, thr_z, arnet_ecg, arnet2, rr_model = models
    for idx, (ds, rid, pid, split_tag) in enumerate(rec_list):
        out_pq = CACHE_DIR / f"{ds}_{rid}.parquet"
        if (os.path.exists(out_pq) and os.path.getmtime(out_pq) >
                max(os.path.getmtime(__file__), os.path.getmtime(continuous_ecg.__code__.co_filename))):
            continue
        sig, fs = load_holter_signal(ds, rid)
        n_samp = len(sig)
        rows = []

        for start, _, sig in continuous_ecg([(0, n_samp / fs, "ECG", sig, fs)], fs):
            first_row = len(rows)
            # 1) ECGFounder 10s
            win10 = int(round(10.0 * fs))
            n10 = n_samp // win10
            if n10 > 0:
                w10 = sig[:n10 * win10].reshape(n10, win10)
                usable = np.std(w10, axis=1) > 1e-6
                probs10 = np.full(n10, np.nan, dtype=np.float32)
                if usable.any():
                    u_arr = w10[usable]
                    embs = []
                    with torch.no_grad():
                        for i in range(0, len(u_arr), 1024):
                            x500 = gpu_resample_and_optionally_znorm(u_arr[i:i+1024], fs, True, dev)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                embs.append(adapter(x500).float().cpu().numpy())
                    probs10[usable] = clf_z.predict_proba(sc_z.transform(np.vstack(embs)))[:, 1].astype(np.float32)
                for j in range(n10):
                    rows.append(("ECGFounder_ZNorm_10s", j * 10.0, (j + 1) * 10.0, bool(usable[j]), int(probs10[j] >= thr_z) if usable[j] else -1))

            # 2) ArNetECG 30s @ 200Hz
            win30 = int(round(30.0 * fs))
            n30 = n_samp // win30
            if n30 > 0:
                w30 = sig[:n30 * win30].reshape(n30, win30)
                usable30 = np.std(w30, axis=1) > 1e-6
                preds30 = np.full(n30, -1, dtype=np.int32)
                if usable30.any():
                    u30 = w30[usable30]
                    u30_200 = u30 if abs(fs - 200.0) < 0.1 else resample(u30, 6000, axis=1).astype(np.float32)
                    nu = len(u30_200)
                    y_list = []
                    for i in range(0, nu, 512):
                        ch = u30_200[i:i+512]
                        nc = len(ch)
                        out = arnet_ecg(
                            x=tf.constant(ch, dtype=tf.float32),
                            prec_windows=tf.constant(np.arange(i, i+nc, dtype=np.int32)),
                            succ_windows=tf.constant(np.arange(nu - i - 1, nu - i - nc - 1, -1, dtype=np.int32)),
                            glob_lab=tf.constant(np.ones(nc, dtype=np.float32)),
                            ids=tf.constant([f"{ds}_{rid}"] * nc, dtype=tf.string)
                        )
                        y_list.append(out["pred"].numpy().ravel())
                    preds30[usable30] = np.concatenate(y_list).astype(np.int32)
                for j in range(n30):
                    rows.append(("ArNetECG", j * 30.0, (j + 1) * 30.0, bool(usable30[j]), int(preds30[j]) if usable30[j] else -1))

            # 3 & 4) QRS -> ArNet2 & RR_GBDT
            try:
                _, info = nk.ecg_peaks(sig, sampling_rate=int(round(fs)), method="neurokit")
                q = np.sort(np.asarray(info["ECG_R_Peaks"], dtype=np.int64))
                q = q[np.r_[True, np.diff(q) > 0]]
            except Exception:
                q = np.array([], dtype=np.int64)
            if len(q) >= 62:
                rr_sec = np.diff(q).astype(float) / fs
                rr_ms = rr_sec * 1000.0
                starts, assigned, ends = rr_layout(len(rr_ms), 0)
                if len(starts) > 0:
                    X_rr, valid_rr = rr_features(rr_ms[starts[:, None] + np.arange(60)])
                    sc = np.full(len(starts), np.nan)
                    if valid_rr.any():
                        sc[valid_rr] = rr_model.predict_proba(X_rr[valid_rr].astype(np.float32))[:, 1]
                    for i, (lo, hi) in enumerate(zip(assigned, ends)):
                        t0, t1 = float(q[lo]) / fs, float(q[hi]) / fs
                        if t1 > t0:
                            rows.append(("RR_GBDT_AutoQRS", t0, t1, bool(valid_rr[i]), int(sc[i] >= 0.48) if valid_rr[i] else -1))
                nw_a2 = len(rr_sec) // 60
                if nw_a2 > 0:
                    rr_w = rr_sec[:nw_a2 * 60].reshape(nw_a2, 60).astype(np.float32)
                    q_w = q[:nw_a2 * 60 + 1]
                    valid_a2 = (rr_w > 0.05).all(axis=1) & (rr_w < 10.0).all(axis=1)
                    if valid_a2.any():
                        rr_v = rr_w[valid_a2]
                        nv = len(rr_v)
                        out_a2 = arnet2(
                            x=tf.constant(rr_v, dtype=tf.float32),
                            prec_windows=tf.constant(np.arange(nv, dtype=np.int32)),
                            glob_lab=tf.constant(np.ones(nv, dtype=np.float32)),
                            ids=tf.constant([f"{ds}_{rid}"] * nv, dtype=tf.string)
                        )
                        y_a2 = out_a2["pred"].numpy().ravel()
                        for k_i, orig_i in enumerate(np.flatnonzero(valid_a2)):
                            t0, t1 = float(q_w[orig_i * 60]) / fs, float(q_w[(orig_i + 1) * 60]) / fs
                            if t1 > t0:
                                rows.append(("ArNet2", t0, t1, True, int(y_a2[k_i])))

            rows[first_row:] = [(det, start + lo, start + hi, usable, pred)
                                for det, lo, hi, usable, pred in rows[first_row:]]
        pd.DataFrame(rows, columns=["detector", "start_sec", "end_sec", "usable", "pred"]).to_parquet(str(out_pq) + ".tmp", index=False)
        os.replace(str(out_pq) + ".tmp", out_pq)
        if (idx + 1) % 10 == 0 or idx + 1 == len(rec_list):
            print(f"[{idx+1}/{len(rec_list)}] {ds} {rid} done", flush=True)

def clip_to_known(usable, known):
    return merge_ivs([(max(a, c), min(b, d)) for a, b in usable for c, d in known
                      if max(a, c) < min(b, d)])


def main():
    rhy = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_rhythm_intervals.parquet")
    runs = pd.read_parquet("experiments/af_density_continuity_v5/manifests/canonical_af_runs.parquet")
    splits = pd.read_csv(RR_BASE / "patient_splits.csv")
    iridia_test_pids = set(splits[splits["split"] == "test"]["patient_id"].astype(str))

    rec_list = []
    # 1) All LTAFDB (84) & SHDB-AF (93 with >=6h known rhythm & signals) + IRIDIA-AF test split
    for ds in ["LTAFDB", "SHDB-AF", "IRIDIA-AF"]:
        sub = rhy[rhy["dataset"] == ds]
        for rid, grp in sub.groupby("record_id"):
            pid = str(grp["patient_id"].iloc[0])
            if ds == "IRIDIA-AF" and pid not in iridia_test_pids:
                continue
            # Check signal file exists
            if ds == "LTAFDB" and not (LTAF_DIR / f"{rid}.hea").exists(): continue
            if ds == "SHDB-AF" and not (SHDB_DIR / f"{rid}.hea").exists(): continue
            if ds == "IRIDIA-AF" and not (IRIDIA_H5 / rid / f"{rid}_ecg_00.h5").exists(): continue
            rec_list.append((ds, str(rid), pid, "independent_eval"))

    print(f"Total independent Holter records for Stage 2: {len(rec_list)}", flush=True)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adapter = get_model_adapter("ECGFOUNDER", "experiments/af_density_prediction_v7p/checkpoints/1_lead_ECGFounder.pth", dev)
    sc_z, clf_z, thr_z, _ = fit_ecgfounder_head(adapter, True, dev)
    arnet_ecg = tf.saved_model.load("/data/mithunmanivannan/datasets/AFtoolkit/detection/ArNetECG_exported_model").signatures["predict_fixed"]
    arnet2 = tf.saved_model.load("/data/mithunmanivannan/datasets/AFtoolkit/detection/exported_model").signatures["predict_fixed"]
    rr_model = joblib.load(RR_BASE / "model.joblib")
    models = (dev, adapter, sc_z, clf_z, thr_z, arnet_ecg, arnet2, rr_model)

    run_detectors_on_records(rec_list, models)

    # Evaluate across 6h, 12h, 24h horizons
    rec_rows = []
    ep_rows = []
    for ds, rid, pid, split_tag in rec_list:
        pq_path = CACHE_DIR / f"{ds}_{rid}.parquet"
        if not pq_path.exists(): continue
        pq = pd.read_parquet(pq_path)
        sub_af = runs[(runs["dataset"] == ds) & (runs["record_id"].astype(str) == rid)]
        ref_af_all = merge_ivs(list(zip(sub_af["start_time_s"], sub_af["end_time_s"])))
        sub_k = rhy[(rhy["dataset"] == ds) & (rhy["record_id"].astype(str) == rid) & rhy["rhythm_known"].astype(bool)]
        ref_k_all = merge_ivs(list(zip(sub_k["start_time_s"], sub_k["end_time_s"])))

        for det, d_sub in pq.groupby("detector"):
            end = float(d_sub["end_sec"].max())
            raw, usable = decode_ivs(d_sub, "raw", 0.0, end)
            decoded_by_strategy = {"raw": raw}
            common = clip_to_known(usable, ref_k_all)
            for h_name, h_sec in [("6h", 21600.0), ("12h", 43200.0), ("24h", 86400.0)]:
                start = next((a for a, b in common if a + h_sec <= b), None)
                if start is None:
                    continue
                stop = start + h_sec
                ref_af = [(a - start, h_sec if b == stop else b - start)
                          for a, b in clip_ivs(ref_af_all, start, stop)]
                ref_bur = sum(b - a for a, b in ref_af) / h_sec
                ref_D = charitos_density(ref_af, h_sec)
                ref_state = "ZERO_AF" if not ref_af else ("ALL_AF" if ref_af == [(0.0, h_sec)] else "MIXED")
                ref_n = len(ref_af)
                ref_max_h = max((b - a for a, b in ref_af), default=0.0) / 3600.0

                for strat in STRATEGIES:
                    if strat not in decoded_by_strategy:
                        decoded_by_strategy[strat], _ = decode_ivs(d_sub, strat, 0.0, end)
                    decoded = decoded_by_strategy[strat]
                    p_ivs = [(a - start, h_sec if b == stop else b - start)
                             for a, b in clip_ivs(decoded, start, stop)]
                    p_bur = sum(b - a for a, b in p_ivs) / h_sec
                    p_D = charitos_density(p_ivs, h_sec)
                    p_state = "ZERO_AF" if p_bur == 0 else ("ALL_AF" if p_ivs == [(0.0, h_sec)] else "MIXED")
                    p_n = len(p_ivs)
                    p_max_h = max((b - a for a, b in p_ivs), default=0.0) / 3600.0
                    rec_rows.append({
                        "dataset": ds, "record_id": rid, "patient_id": pid, "horizon": h_name,
                        "detector": det, "strategy": strat, "window_start_s": start, "usable_frac": 1.0,
                        "ref_state": ref_state, "pred_state": p_state,
                        "ref_burden": ref_bur, "pred_burden": p_bur, "burden_err": p_bur - ref_bur,
                        "ref_density": ref_D, "pred_density": p_D,
                        "density_err": (p_D - ref_D) if (p_D is not None and ref_D is not None) else np.nan,
                        "ref_n_ep": ref_n, "pred_n_ep": p_n, "ep_err": p_n - ref_n,
                        "ref_max_h": ref_max_h, "pred_max_h": p_max_h, "max_h_err": p_max_h - ref_max_h
                    })
                    if h_name == "24h" and strat in ("raw", "bridge60s_min60s"):
                        for a, b in p_ivs:
                            if 0.0 < a and b < h_sec:
                                ep_rows.append({"dataset": ds, "record_id": rid, "detector": det, "strategy": strat, "dur_s": b - a})

    df_res = pd.DataFrame(rec_rows)
    df_res.to_csv(TAB / "stage2_holter_density_records.csv", index=False)

    # Summary by detector x strategy x horizon
    sum_rows = []
    for (h, det, st), g in df_res.groupby(["horizon", "detector", "strategy"]):
        both = g.dropna(subset=["ref_density", "pred_density"])
        rho = spearmanr(both["ref_density"], both["pred_density"]).statistic if len(both) >= 3 else np.nan
        sum_rows.append({
            "horizon": h, "detector": det, "strategy": st, "n_records": len(g),
            "n_both_defined_D": len(both),
            "state_acc": float((g["ref_state"] == g["pred_state"]).mean()),
            "burden_mae": float(g["burden_err"].abs().mean()),
            "density_mae": float(both["density_err"].abs().mean()) if len(both) else np.nan,
            "density_bias": float(both["density_err"].mean()) if len(both) else np.nan,
            "density_spearman": float(rho),
            "ep_count_mae": float(g["ep_err"].abs().mean()),
            "longest_h_mae": float(g["max_h_err"].abs().mean()),
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(TAB / "stage2_holter_density_summary.csv", index=False)
    print("\n=== STAGE 2 HOLTER DENSITY VALIDATION (6h & 24h) ===")
    print(sdf[sdf["horizon"].isin(["6h", "24h"]) & sdf["strategy"].isin(["raw", "bridge60s_min60s", "bridge120s_min60s", "bridge300s_min60s"])].to_string(index=False))

    # Termination Weibull shape recovery on 24h completed episodes
    ep_df = pd.DataFrame(ep_rows)
    w_rows = []
    for (det, st), g in ep_df.groupby(["detector", "strategy"]):
        durs = g["dur_s"].to_numpy()
        if len(durs) >= 10:
            shape, _, scale = weibull_min.fit(durs, floc=0)
            w_rows.append({"detector": det, "strategy": st, "n_completed_ep": len(durs), "weibull_shape_k": float(shape), "scale_s": float(scale)})
    wdf = pd.DataFrame(w_rows)
    wdf.to_csv(TAB / "stage2_holter_weibull_recovery.csv", index=False)
    print("\n=== STAGE 2 WEIBULL SHAPE RECOVERY (24h completed episodes) ===")
    print(wdf.to_string(index=False))

if __name__ == "__main__":
    main()
