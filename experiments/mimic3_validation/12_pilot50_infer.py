from waveform_blocks import continuous_ecg, verify_signal_lengths
"""Stage 5: Frozen detector inference on Pilot-50 (ArNet2 primary; ArNetECG, ECGFounder, RR_GBDT sensitivity)."""
import os, sys, time, warnings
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

sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density")
from rr_features import features as rr_features, layout as rr_layout
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_prediction_v7p/src")
from foundation_adapters import get_model_adapter
sys.path.insert(0, "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/af_density_v8/src")
from v8_m3_ecgfounder_matched_eval import fit_ecgfounder_head, gpu_resample_and_optionally_znorm

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DEST = "/data/mithunmanivannan/datasets/mimic3wdb_pilot50"
PRED_DIR = f"{BASE}/predictions_pilot50"
os.makedirs(PRED_DIR, exist_ok=True)
ECG_LEADS_PREF = ["II", "V", "I", "III", "AVR", "AVL", "AVF", "MCL1", "ECG"]

def pick_ecg(sig_names):
    for ch in ECG_LEADS_PREF:
        if ch in sig_names:
            return sig_names.index(ch), ch
    return None, None

def parse_master_segments(rel_dir, wf):
    m_hea = f"{DEST}/{rel_dir}/{wf}.hea"
    if not os.path.exists(m_hea):
        return None, None, "no_master_hea"
    with open(m_hea, "r", encoding="utf-8", errors="ignore") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    hdr0 = lines[0].split()
    fs = float(hdr0[2])
    is_multi = "/" in hdr0[0]
    segs = []
    cur_samp = 0
    if is_multi:
        for idx, l in enumerate(lines[1:]):
            sp = l.split()
            sn = sp[0]
            ns = int(sp[1]) if len(sp) > 1 else 0
            if sn == "~":
                segs.append((idx, "~", True, cur_samp / fs, (cur_samp + ns) / fs))
                cur_samp += ns
                continue
            if sn.endswith("_layout"):
                continue
            if not os.path.exists(f"{DEST}/{rel_dir}/{sn}.dat") or not os.path.exists(f"{DEST}/{rel_dir}/{sn}.hea"):
                return None, None, "incomplete_download"
            segs.append((idx, sn, False, cur_samp / fs, (cur_samp + ns) / fs))
            cur_samp += ns
    else:
        if not os.path.exists(f"{DEST}/{rel_dir}/{wf}.dat"):
            return None, None, "incomplete_download"
        ns = int(hdr0[3])
        segs.append((0, wf, False, 0.0, ns / fs))
    return fs, segs, "ok"

def main():
    pilot = pd.read_csv(f"{BASE}/tables/pilot50_selected_cohort.csv")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adapter = get_model_adapter("ECGFOUNDER", "experiments/af_density_prediction_v7p/checkpoints/1_lead_ECGFounder.pth", dev)
    sc_z, clf_z, thr_z, _ = fit_ecgfounder_head(adapter, True, dev)
    arnet_ecg = tf.saved_model.load("/data/mithunmanivannan/datasets/AFtoolkit/detection/ArNetECG_exported_model").signatures["predict_fixed"]
    arnet2 = tf.saved_model.load("/data/mithunmanivannan/datasets/AFtoolkit/detection/exported_model").signatures["predict_fixed"]
    rr_model = joblib.load("/data/mithunmanivannan/codex_artifacts/af_density_20261120/rr_baseline_v1/model.joblib")

    done, skip = 0, 0
    for r in pilot.itertuples(index=False):
        sid = int(r.subject_id)
        wf = r.wf_filename
        out_pq = f"{PRED_DIR}/{wf}.parquet"
        if (os.path.exists(out_pq) and os.path.getmtime(out_pq) >
                max(os.path.getmtime(__file__), os.path.getmtime(continuous_ecg.__code__.co_filename))):
            done += 1
            continue
        p_dir = f"p{sid:06d}"
        rel_dir = f"{p_dir[:3]}/{p_dir}"
        fs, segs, st = parse_master_segments(rel_dir, wf)
        if st != "ok":
            skip += 1
            continue

        # Group contiguous non-null ECG segments into blocks
        blocks = []
        cur = []
        for idx, sn, is_null, s0, s1 in segs:
            if is_null:
                if cur: blocks.append(cur); cur = []
                continue
            hdr = wfdb.rdheader(f"{DEST}/{rel_dir}/{sn}")
            if hdr.fs != fs or hdr.sig_len != round(s1 * fs) - round(s0 * fs):
                raise ValueError(f"Segment clock disagrees with master: {wf}/{sn}")
            verify_signal_lengths(hdr, f"{DEST}/{rel_dir}")
            ci, ch = pick_ecg(hdr.sig_name)
            if ci is None:
                if cur: blocks.append(cur); cur = []
                continue
            cur.append((sn, s0, s1, ci, ch))
        if cur: blocks.append(cur)

        def segments():
            for blk in blocks:
                for sn, s0, s1, ci, ch in blk:
                    rec = wfdb.rdrecord(f"{DEST}/{rel_dir}/{sn}", channels=[ci])
                    yield s0, s1, ch, rec.p_signal[:, 0].astype(np.float32), rec.fs

        all_preds = []
        for b_idx, (b_start, lead_str, sig) in enumerate(continuous_ecg(segments(), fs)):
            n_samp = len(sig)

            # 1) ECGFounder 10s
            win10 = int(round(10.0 * fs))
            n10 = n_samp // win10
            if n10 > 0:
                w10 = sig[:n10 * win10].reshape(n10, win10)
                nan_f = np.isnan(w10).mean(axis=1)
                w10c = np.nan_to_num(w10, nan=0.0)
                u10 = (nan_f <= 0.2) & (np.std(w10c, axis=1) > 1e-6)
                p10 = np.full(n10, np.nan, dtype=np.float32)
                if u10.any():
                    ua = w10c[u10]
                    embs = []
                    with torch.no_grad():
                        for i in range(0, len(ua), 1024):
                            x500 = gpu_resample_and_optionally_znorm(ua[i:i+1024], fs, True, dev)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                embs.append(adapter(x500).float().cpu().numpy())
                    p10[u10] = clf_z.predict_proba(sc_z.transform(np.vstack(embs)))[:, 1].astype(np.float32)
                for j in range(n10):
                    t0 = b_start + j * 10.0
                    all_preds.append((wf, sid, b_idx, "ECGFounder_ZNorm_10s", lead_str, t0, t0 + 10.0, bool(u10[j]), float(p10[j]) if u10[j] else np.nan, int(p10[j] >= thr_z) if u10[j] else -1))

            # 2) ArNetECG 30s
            win30 = int(round(30.0 * fs))
            n30 = n_samp // win30
            if n30 > 0:
                w30 = sig[:n30 * win30].reshape(n30, win30)
                nan_f30 = np.isnan(w30).mean(axis=1)
                w30c = np.nan_to_num(w30, nan=0.0)
                u30 = (nan_f30 <= 0.2) & (np.std(w30c, axis=1) > 1e-6)
                p30 = np.full(n30, np.nan, dtype=np.float32)
                y30 = np.full(n30, -1, dtype=np.int32)
                if u30.any():
                    ua30 = resample(w30c[u30], 6000, axis=1).astype(np.float32)
                    nu = len(ua30)
                    pl, yl = [], []
                    for i in range(0, nu, 512):
                        ch = ua30[i:i+512]
                        nc = len(ch)
                        out = arnet_ecg(
                            x=tf.constant(ch, dtype=tf.float32),
                            prec_windows=tf.constant(np.arange(i, i+nc, dtype=np.int32)),
                            succ_windows=tf.constant(np.arange(nu - i - 1, nu - i - nc - 1, -1, dtype=np.int32)),
                            glob_lab=tf.constant(np.ones(nc, dtype=np.float32)),
                            ids=tf.constant([wf] * nc, dtype=tf.string)
                        )
                        pl.append(out["probs"].numpy().ravel())
                        yl.append(out["pred"].numpy().ravel())
                    p30[u30] = np.concatenate(pl)
                    y30[u30] = np.concatenate(yl).astype(np.int32)
                for j in range(n30):
                    t0 = b_start + j * 30.0
                    all_preds.append((wf, sid, b_idx, "ArNetECG", lead_str, t0, t0 + 30.0, bool(u30[j]), float(p30[j]) if u30[j] else np.nan, int(y30[j]) if u30[j] else -1))

            # 3 & 4) QRS -> ArNet2 & RR_GBDT
            sig_q = np.nan_to_num(sig, nan=0.0)
            if np.std(sig_q) > 1e-6 and n_samp >= int(round(10 * fs)):
                try:
                    _, info = nk.ecg_peaks(sig_q, sampling_rate=int(round(fs)), method="neurokit")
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
                            t0, t1 = b_start + float(q[lo]) / fs, b_start + float(q[hi]) / fs
                            if t1 > t0:
                                all_preds.append((wf, sid, b_idx, "RR_GBDT_AutoQRS", lead_str, t0, t1, bool(valid_rr[i]), float(sc[i]) if valid_rr[i] else np.nan, int(sc[i] >= 0.48) if valid_rr[i] else -1))
                    nw = len(rr_sec) // 60
                    if nw > 0:
                        rr_w = rr_sec[:nw * 60].reshape(nw, 60).astype(np.float32)
                        q_w = q[:nw * 60 + 1]
                        va2 = (rr_w > 0.05).all(axis=1) & (rr_w < 10.0).all(axis=1)
                        if va2.any():
                            rv = rr_w[va2]
                            nv = len(rv)
                            out_a2 = arnet2(
                                x=tf.constant(rv, dtype=tf.float32),
                                prec_windows=tf.constant(np.arange(nv, dtype=np.int32)),
                                glob_lab=tf.constant(np.ones(nv, dtype=np.float32)),
                                ids=tf.constant([wf] * nv, dtype=tf.string)
                            )
                            pa2 = out_a2["probs"].numpy().ravel()
                            ya2 = out_a2["pred"].numpy().ravel()
                            for k_i, oi in enumerate(np.flatnonzero(va2)):
                                t0, t1 = b_start + float(q_w[oi * 60]) / fs, b_start + float(q_w[(oi + 1) * 60]) / fs
                                if t1 > t0:
                                    all_preds.append((wf, sid, b_idx, "ArNet2", lead_str, t0, t1, True, float(pa2[k_i]), int(ya2[k_i])))

        pd.DataFrame(all_preds, columns=["wf_filename","subject_id","block_idx","detector","lead","start_sec","end_sec","usable","proba","pred"]).to_parquet(str(out_pq) + ".tmp", index=False)
        os.replace(str(out_pq) + ".tmp", out_pq)
        done += 1
        print(f"[done={done}/50 skip={skip}] {wf}: {len(all_preds)} rows", flush=True)

    print(f"Summary: done={done}, incomplete_download={skip}", flush=True)

if __name__ == "__main__":
    main()
