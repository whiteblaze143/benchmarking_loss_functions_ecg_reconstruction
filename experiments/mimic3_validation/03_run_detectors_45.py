from waveform_blocks import continuous_ecg
import os, sys, json, time, glob, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import wfdb
import joblib
import torch
import tensorflow as tf
import neurokit2 as nk
from scipy.signal import resample

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_matched"
PRED_DIR = f"{BASE}/predictions"
os.makedirs(PRED_DIR, exist_ok=True)

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from rr_features import features as rr_features, layout as rr_layout
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_prediction_v7p/src")
from foundation_adapters import get_model_adapter
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_v8/src")
from v8_m3_ecgfounder_matched_eval import fit_ecgfounder_head, gpu_resample_and_optionally_znorm

ECG_LEADS_PREF = ["II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"]

def build_provenance_registry():
    rows = [
        {"detector": "ECGFounder_ZNorm_10s", "status": "ACTIVE", "checkpoint": "experiments/af_density_prediction_v7p/checkpoints/1_lead_ECGFounder.pth", "input_fs_hz": 500, "window_spec": "10s (5000 samples), per-window Z-norm + IRIDIA-AF frozen linear probe", "lead_req": "1-lead ECG (Lead II preferred)"},
        {"detector": "ArNetECG", "status": "ACTIVE", "checkpoint": "/data/mithunmanivannan/datasets/AFtoolkit/detection/ArNetECG_exported_model", "input_fs_hz": 200, "window_spec": "30s (6000 samples), raw ECG (mV), TF SavedModel predict_fixed", "lead_req": "1-lead ECG (Lead II preferred)"},
        {"detector": "ArNet2", "status": "ACTIVE", "checkpoint": "/data/mithunmanivannan/datasets/AFtoolkit/detection/exported_model", "input_fs_hz": 125, "window_spec": "60-beat RR windows (s) + GRU full sequence, TF SavedModel predict_fixed", "lead_req": "R-peaks from ECG (NeuroKit2 QRS)"},
        {"detector": "RR_GBDT_AutoQRS", "status": "ACTIVE", "checkpoint": "/data/mithunmanivannan/codex_artifacts/af_density_20261120/rr_baseline_v1/model.joblib", "input_fs_hz": 125, "window_spec": "60-beat RR windows (ms), GBDT thr=0.48", "lead_req": "R-peaks from ECG (NeuroKit2 QRS)"},
        {"detector": "SE-ResNet-34", "status": "UNAVAILABLE", "checkpoint": "NONE_FOUND", "input_fs_hz": None, "window_spec": "Authentic published checkpoint not present locally", "lead_req": "Single-lead ECG"},
    ]
    pd.DataFrame(rows).to_csv(f"{BASE}/tables/detector_provenance_registry.csv", index=False)

def load_all_models():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adapter = get_model_adapter("ECGFOUNDER", "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_prediction_v7p/checkpoints/1_lead_ECGFounder.pth", dev)
    sc_z, clf_z, thr_z, info_z = fit_ecgfounder_head(adapter, True, dev)
    print("ECGFounder loaded:", info_z, flush=True)

    arnet_ecg = tf.saved_model.load("/data/mithunmanivannan/datasets/AFtoolkit/detection/ArNetECG_exported_model").signatures["predict_fixed"]
    arnet2 = tf.saved_model.load("/data/mithunmanivannan/datasets/AFtoolkit/detection/exported_model").signatures["predict_fixed"]
    rr_model = joblib.load("/data/mithunmanivannan/codex_artifacts/af_density_20261120/rr_baseline_v1/model.joblib")
    print("ArNetECG, ArNet2, RR_GBDT loaded.", flush=True)
    return dev, adapter, sc_z, clf_z, thr_z, arnet_ecg, arnet2, rr_model

def pick_ecg_channel(sig_names):
    for ch in ECG_LEADS_PREF:
        if ch in sig_names:
            return sig_names.index(ch), ch
    return None, None

def run_record(rec_row, seg_df, models):
    dev, adapter, sc_z, clf_z, thr_z, arnet_ecg, arnet2, rr_model = models
    wf = rec_row.wf_filename
    wf_pdir = rec_row.wf_pdir
    rel_dir = f"{wf_pdir[:3]}/{wf_pdir}"
    out_pq = f"{PRED_DIR}/{wf}.parquet"
    if (os.path.exists(out_pq) and os.path.getmtime(out_pq) >
                max(os.path.getmtime(__file__), os.path.getmtime(continuous_ecg.__code__.co_filename))):
        return "cached"

    # Verify all non-null, non-layout segments exist locally on disk before processing
    sub_segs = seg_df[seg_df["wf_filename"] == wf].sort_values("seg_idx")
    for s in sub_segs.itertuples(index=False):
        if not s.is_null and not str(s.seg_name).endswith("_layout"):
            if not os.path.exists(f"{DATA_ROOT}/{rel_dir}/{s.seg_name}.dat"):
                return "incomplete_download"

    # Build contiguous ECG-available blocks (never concatenate across ~ null or missing ECG)
    blocks = []
    cur_block = []
    for s in sub_segs.itertuples(index=False):
        if s.is_null or str(s.seg_name).endswith("_layout") or not s.has_ecg:
            if cur_block:
                blocks.append(cur_block)
                cur_block = []
        else:
            cur_block.append(s)
    if cur_block:
        blocks.append(cur_block)

    def segments():
        for blk in blocks:
            for s in blk:
                r = wfdb.rdrecord(f"{DATA_ROOT}/{rel_dir}/{s.seg_name}")
                c_idx, channel = pick_ecg_channel(r.sig_name)
                if c_idx is None:
                    raise ValueError(f"Missing ECG in {wf}/{s.seg_name}")
                yield s.start_sec, s.end_sec, channel, r.p_signal[:, c_idx].astype(np.float32), r.fs

    all_preds = []
    fs = rec_row.fs
    for b_idx, (b_start_sec, lead_str, sig) in enumerate(continuous_ecg(segments(), fs)):
        n_samp = len(sig)

        # 1) ECGFounder 10s grid (10s * 125Hz = 1250 samples)
        win10 = int(round(10.0 * fs))
        n10 = n_samp // win10
        if n10 > 0:
            w10 = sig[:n10 * win10].reshape(n10, win10)
            nan_frac = np.isnan(w10).mean(axis=1)
            w10_clean = np.nan_to_num(w10, nan=0.0)
            usable = (nan_frac <= 0.2) & (np.std(w10_clean, axis=1) > 1e-6)
            probs10 = np.full(n10, np.nan, dtype=np.float32)
            if usable.any():
                u_arr = w10_clean[usable]
                embs = []
                with torch.no_grad():
                    for i in range(0, len(u_arr), 1024):
                        x500 = gpu_resample_and_optionally_znorm(u_arr[i:i+1024], fs, True, dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            embs.append(adapter(x500).float().cpu().numpy())
                emb = np.vstack(embs)
                probs10[usable] = clf_z.predict_proba(sc_z.transform(emb))[:, 1].astype(np.float32)
            t0s = b_start_sec + np.arange(n10) * 10.0
            for j in range(n10):
                all_preds.append({
                    "wf_filename": wf, "subject_id": rec_row.subject_id, "block_idx": b_idx,
                    "detector": "ECGFounder_ZNorm_10s", "lead": lead_str,
                    "start_sec": float(t0s[j]), "end_sec": float(t0s[j] + 10.0),
                    "usable": bool(usable[j]), "proba": float(probs10[j]) if usable[j] else np.nan,
                    "pred": int(probs10[j] >= thr_z) if usable[j] else -1
                })

        # 2) ArNetECG 30s grid (30s * 125Hz = 3750 samples -> resampled to 6000 @ 200Hz)
        win30 = int(round(30.0 * fs))
        n30 = n_samp // win30
        if n30 > 0:
            w30 = sig[:n30 * win30].reshape(n30, win30)
            nan_frac30 = np.isnan(w30).mean(axis=1)
            w30_clean = np.nan_to_num(w30, nan=0.0)
            usable30 = (nan_frac30 <= 0.2) & (np.std(w30_clean, axis=1) > 1e-6)
            probs30 = np.full(n30, np.nan, dtype=np.float32)
            preds30 = np.full(n30, -1, dtype=np.int32)
            if usable30.any():
                u30 = w30_clean[usable30]
                # Resample (N, 3750) -> (N, 6000)
                u30_200 = resample(u30, 6000, axis=1).astype(np.float32)
                nu = len(u30_200)
                # Run in chunks to avoid OOM; preserve sequence order
                p_list, y_list = [], []
                for i in range(0, nu, 512):
                    chunk = u30_200[i:i+512]
                    nc = len(chunk)
                    out = arnet_ecg(
                        x=tf.constant(chunk, dtype=tf.float32),
                        prec_windows=tf.constant(np.arange(i, i+nc, dtype=np.int32)),
                        succ_windows=tf.constant(np.arange(nu - i - 1, nu - i - nc - 1, -1, dtype=np.int32)),
                        glob_lab=tf.constant(np.ones(nc, dtype=np.float32)),
                        ids=tf.constant([wf] * nc, dtype=tf.string)
                    )
                    p_list.append(out["probs"].numpy().ravel())
                    y_list.append(out["pred"].numpy().ravel())
                probs30[usable30] = np.concatenate(p_list)
                preds30[usable30] = np.concatenate(y_list).astype(np.int32)
            t0s30 = b_start_sec + np.arange(n30) * 30.0
            for j in range(n30):
                all_preds.append({
                    "wf_filename": wf, "subject_id": rec_row.subject_id, "block_idx": b_idx,
                    "detector": "ArNetECG", "lead": lead_str,
                    "start_sec": float(t0s30[j]), "end_sec": float(t0s30[j] + 30.0),
                    "usable": bool(usable30[j]), "proba": float(probs30[j]) if usable30[j] else np.nan,
                    "pred": int(preds30[j]) if usable30[j] else -1
                })

        # 3 & 4) QRS detection -> RR_GBDT_AutoQRS & ArNet2
        sig_qrs = np.nan_to_num(sig, nan=0.0)
        if np.std(sig_qrs) > 1e-6 and n_samp >= int(round(10 * fs)):
            try:
                _, info = nk.ecg_peaks(sig_qrs, sampling_rate=int(round(fs)), method="neurokit")
                q = np.sort(np.asarray(info["ECG_R_Peaks"], dtype=np.int64))
                q = q[np.r_[True, np.diff(q) > 0]]
            except Exception:
                q = np.array([], dtype=np.int64)
            if len(q) >= 62:
                rr_sec = np.diff(q).astype(float) / fs
                rr_ms = rr_sec * 1000.0
                # RR-GBDT
                starts, assigned, ends = rr_layout(len(rr_ms), 0)
                if len(starts) > 0:
                    X_rr, valid_rr = rr_features(rr_ms[starts[:, None] + np.arange(60)])
                    scores_rr = np.full(len(starts), np.nan)
                    if valid_rr.any():
                        scores_rr[valid_rr] = rr_model.predict_proba(X_rr[valid_rr].astype(np.float32))[:, 1]
                    for i, (lo, hi) in enumerate(zip(assigned, ends)):
                        t0 = b_start_sec + float(q[lo]) / fs
                        t1 = b_start_sec + float(q[hi]) / fs
                        if t1 > t0:
                            all_preds.append({
                                "wf_filename": wf, "subject_id": rec_row.subject_id, "block_idx": b_idx,
                                "detector": "RR_GBDT_AutoQRS", "lead": lead_str,
                                "start_sec": t0, "end_sec": t1,
                                "usable": bool(valid_rr[i]),
                                "proba": float(scores_rr[i]) if valid_rr[i] else np.nan,
                                "pred": int(scores_rr[i] >= 0.48) if valid_rr[i] else -1
                            })
                # ArNet2 (60-beat non-overlapping windows)
                nw_a2 = len(rr_sec) // 60
                if nw_a2 > 0:
                    rr_w = rr_sec[:nw_a2 * 60].reshape(nw_a2, 60).astype(np.float32)
                    q_w = q[:nw_a2 * 60 + 1]
                    # Filter invalid RR windows (>100s or <=0s)
                    valid_a2 = (rr_w > 0.05).all(axis=1) & (rr_w < 10.0).all(axis=1)
                    if valid_a2.any():
                        rr_v = rr_w[valid_a2]
                        nv = len(rr_v)
                        out_a2 = arnet2(
                            x=tf.constant(rr_v, dtype=tf.float32),
                            prec_windows=tf.constant(np.arange(nv, dtype=np.int32)),
                            glob_lab=tf.constant(np.ones(nv, dtype=np.float32)),
                            ids=tf.constant([wf] * nv, dtype=tf.string)
                        )
                        p_a2 = out_a2["probs"].numpy().ravel()
                        y_a2 = out_a2["pred"].numpy().ravel()
                        v_idxs = np.flatnonzero(valid_a2)
                        for k_i, orig_i in enumerate(v_idxs):
                            t0 = b_start_sec + float(q_w[orig_i * 60]) / fs
                            t1 = b_start_sec + float(q_w[(orig_i + 1) * 60]) / fs
                            if t1 > t0:
                                all_preds.append({
                                    "wf_filename": wf, "subject_id": rec_row.subject_id, "block_idx": b_idx,
                                    "detector": "ArNet2", "lead": lead_str,
                                    "start_sec": t0, "end_sec": t1,
                                    "usable": True, "proba": float(p_a2[k_i]),
                                    "pred": int(y_a2[k_i])
                                })

    if all_preds:
        pd.DataFrame(all_preds).to_parquet(str(out_pq) + ".tmp", index=False)
    else:
        pd.DataFrame(columns=["wf_filename","subject_id","block_idx","detector","lead","start_sec","end_sec","usable","proba","pred"]).to_parquet(str(out_pq) + ".tmp", index=False)
    os.replace(str(out_pq) + ".tmp", out_pq)
    return f"ok:{len(all_preds)}"

if __name__ == "__main__":
    build_provenance_registry()
    rdf = pd.read_csv(f"{BASE}/tables/bashar_45_records_reconciled.csv")
    sdf = pd.read_csv(f"{BASE}/tables/bashar_45_segments_reconciled.csv")
    models = load_all_models()
    done, skip = 0, 0
    for r in rdf[rdf["found"]].itertuples(index=False):
        st = run_record(r, sdf, models)
        if st == "incomplete_download":
            skip += 1
        else:
            done += 1
        if (done + skip) % 5 == 0 or st.startswith("ok"):
            print(f"[{done+skip}/{len(rdf)}] {r.wf_filename}: {st}", flush=True)
    print(f"Summary: processed/cached={done}, incomplete_download={skip}", flush=True)
