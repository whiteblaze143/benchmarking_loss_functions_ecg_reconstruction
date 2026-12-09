"""Part 4 (Final Research Lock): Strictly blinded ~100-event clinical review set on locked Pilot-50,
including ArNetECG-only offsets, intermediate 60-120s category, 30s + 2min ECG strips, and separate reviewer/analytical sheets."""
import os, glob
import numpy as np
import pandas as pd
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_validation"
DATA_ROOT = "/data/mithunmanivannan/datasets/mimic3wdb_pilot50"
PRED_DIR = f"{BASE}/predictions_pilot50"
OUT = f"{BASE}/validity"
STRIP_DIR = f"{OUT}/blinded_review_strips"
os.makedirs(STRIP_DIR, exist_ok=True)

def merge_ivs(ivs, gap_tol=0.0):
    if not ivs: return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for s, e in ivs[1:]:
        if s <= out[-1][1] + gap_tol: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return [(float(a), float(b)) for a, b in out]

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
    auth = pd.read_csv(f"{OUT}/pilot50_authoritative_manifest.csv")
    locked_wfs = set(auth["wf_filename"].astype(str))
    pqs = sorted(glob.glob(f"{PRED_DIR}/*.parquet"))
    assert len(pqs) == 50, f"Expected 50 locked files, got {len(pqs)}"

    rng = np.random.RandomState(20261208)
    pool = []
    n_a2_has_off = 0
    n_a2_complete = 0

    for p in pqs:
        pq = pd.read_parquet(p)
        wf = str(pq["wf_filename"].iloc[0])
        assert wf in locked_wfs
        sid = int(pq["subject_id"].iloc[0])
        a2_af, a2_u = decode_within_usable(pq[pq["detector"] == "ArNet2"])
        ae_af, ae_u = decode_within_usable(pq[pq["detector"] == "ArNetECG"])

        for a, b in a2_af:
            blk = next(((u0, u1) for u0, u1 in a2_u if u0 - 1e-6 <= b and b <= u1 + 1e-6), None)
            if blk is None or b >= blk[1] - 2.0: continue
            n_a2_has_off += 1
            if a > blk[0] + 2.0:
                n_a2_complete += 1
            d_ae = min([abs(eb - b) for _, eb in ae_af], default=1e9)
            if d_ae <= 60.0:
                stratum = "concordant_offset_sustained" if (b - a) >= 360.0 else "concordant_offset_short"
            elif d_ae <= 120.0:
                stratum = "intermediate_offset_60_120s"
            else:
                stratum = "discordant_offset_sustained" if (b - a) >= 360.0 else "discordant_offset_short"
            pool.append({"subject_id": sid, "wf_filename": wf, "t_center_s": b, "dur_s": b - a, "stratum": stratum, "detector_src": "ArNet2", "dist_other_s": d_ae})

        # ArNetECG-only offsets (missed/discordant >120s by ArNet2)
        for a, b in ae_af:
            blk = next(((u0, u1) for u0, u1 in ae_u if u0 - 1e-6 <= b and b <= u1 + 1e-6), None)
            if blk is None or b >= blk[1] - 2.0: continue
            d_a2 = min([abs(ab - b) for _, ab in a2_af], default=1e9)
            if d_a2 > 120.0:
                pool.append({"subject_id": sid, "wf_filename": wf, "t_center_s": b, "dur_s": b - a, "stratum": "arnetecg_only_offset_gt120s", "detector_src": "ArNetECG", "dist_other_s": d_a2})

        # Sustained AF & non-AF interior controls
        for a, b in a2_af:
            if (b - a) >= 1800.0:
                tc = float(rng.uniform(a + 300.0, b - 300.0))
                pool.append({"subject_id": sid, "wf_filename": wf, "t_center_s": tc, "dur_s": b - a, "stratum": "sustained_af_interior", "detector_src": "ArNet2", "dist_other_s": np.nan})
        for u0, u1 in a2_u:
            in_u = sorted([(max(a, u0), min(b, u1)) for a, b in a2_af if b > u0 and a < u1])
            cur = u0
            for a, b in in_u:
                if a - cur >= 1800.0:
                    tc = float(rng.uniform(cur + 300.0, a - 300.0))
                    pool.append({"subject_id": sid, "wf_filename": wf, "t_center_s": tc, "dur_s": a - cur, "stratum": "non_af_interior", "detector_src": "ArNet2", "dist_other_s": np.nan})
                cur = max(cur, b)
            if u1 - cur >= 1800.0:
                tc = float(rng.uniform(cur + 300.0, u1 - 300.0))
                pool.append({"subject_id": sid, "wf_filename": wf, "t_center_s": tc, "dur_s": u1 - cur, "stratum": "non_af_interior", "detector_src": "ArNet2", "dist_other_s": np.nan})

    pdf = pd.DataFrame(pool)
    print(f"Locked Pilot-50 ArNet2_decoded offsets: total_has_off={n_a2_has_off}, complete_onset_and_offset={n_a2_complete}")

    targets = {
        "concordant_offset_sustained": 15,
        "concordant_offset_short": 14,
        "intermediate_offset_60_120s": 10,
        "discordant_offset_sustained": 15,
        "discordant_offset_short": 12,
        "arnetecg_only_offset_gt120s": 12,
        "sustained_af_interior": 12,
        "non_af_interior": 12,
    }
    sampled = []
    for st, k_take in targets.items():
        sub = pdf[pdf["stratum"] == st].copy()
        n_tot = len(sub)
        if n_tot == 0: continue
        k = min(k_take, n_tot)
        prob = k / n_tot
        chosen = sub.sample(n=k, random_state=20261208).copy()
        chosen["stratum_total"] = n_tot
        chosen["sample_prob"] = prob
        chosen["sample_weight"] = 1.0 / prob
        sampled.append(chosen)

    rev = pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    rev["blinded_id"] = [f"BLIND_{i+1:03d}" for i in range(len(rev))]

    # Clean old strips first
    for old_f in glob.glob(f"{STRIP_DIR}/*.png"):
        os.remove(old_f)

    # Render BOTH +/-15s (30s) AND +/-60s (2-min) strictly blinded ECG strips
    leads_used = []
    for r in rev.itertuples(index=False):
        pdir = f"p{int(r.subject_id):06d}"
        rec_path = f"{DATA_ROOT}/{pdir[:3]}/{pdir}/{r.wf_filename}"
        lead_str = "NA"
        try:
            hdr = wfdb.rdheader(rec_path)
            fs = float(hdr.fs)
            # 2-min context (+/- 60s)
            s0_2m = max(0, int((r.t_center_s - 60.0) * fs))
            s1_2m = min(int(hdr.sig_len), int((r.t_center_s + 60.0) * fs))
            rec = wfdb.rdrecord(rec_path, sampfrom=s0_2m, sampto=s1_2m)
            ci = rec.sig_name.index("II") if "II" in (rec.sig_name or []) else 0
            lead_str = rec.sig_name[ci]
            sig = rec.p_signal[:, ci]
            t2m = (np.arange(len(sig)) + s0_2m) / fs - r.t_center_s

            fig, axes = plt.subplots(2, 1, figsize=(11, 4.4))
            # Top: +/- 15s (30s detailed strip)
            m30 = (t2m >= -15.0) & (t2m <= 15.0)
            axes[0].plot(t2m[m30], sig[m30], lw=0.8, color="#111827")
            axes[0].axvline(0.0, color="#6B7280", ls="--", lw=1.0)
            axes[0].set_xlim(-15, 15)
            axes[0].set_ylabel("mV", fontsize=8)
            axes[0].set_title(f"{r.blinded_id} — Blinded Lead {lead_str} ECG: ±15 s Detail (Top) & ±60 s Context (Bottom)", loc="left", fontsize=9)

            # Bottom: +/- 60s (2-min context)
            axes[1].plot(t2m, sig, lw=0.65, color="#1D4E89")
            axes[1].axvline(0.0, color="#6B7280", ls="--", lw=1.0)
            axes[1].axvspan(-15, 15, color="#F3F4F6", alpha=0.7, zorder=0)
            axes[1].set_xlim(-60, 60)
            axes[1].set_ylabel("mV", fontsize=8)
            axes[1].set_xlabel("Seconds relative to index time (0 s)", fontsize=8)
            plt.tight_layout()
            plt.savefig(f"{STRIP_DIR}/{r.blinded_id}.png", dpi=130)
            plt.close()
        except Exception:
            pass
        leads_used.append(lead_str)

    rev["ecg_lead"] = leads_used
    rev["strip_file"] = rev["blinded_id"].map(lambda b: f"blinded_review_strips/{b}.png")
    rev.to_csv(f"{OUT}/blinded_clinical_review_manifest.csv", index=False)

    # Separate strictly blinded reviewer-facing sheet (ZERO detector info or subject IDs!)
    reviewer_df = rev[["blinded_id", "ecg_lead", "strip_file"]].copy()
    reviewer_df["adjudication_category"] = ""
    reviewer_df["reviewer_notes"] = ""
    reviewer_df.to_csv(f"{OUT}/blinded_reviewer_sheet.csv", index=False)

    print(f"Sampled {len(rev)} blinded events across {rev['subject_id'].nunique()} locked patients.")
    print(rev.groupby("stratum")[["stratum_total", "sample_prob"]].first().to_string())

if __name__ == "__main__":
    main()
