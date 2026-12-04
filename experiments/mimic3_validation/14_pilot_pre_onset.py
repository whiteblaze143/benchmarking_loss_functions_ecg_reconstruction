"""Recompute pre-onset ArNet2 density from ECG prefixes and fit exploratory Cox models."""
from collections import Counter
from importlib import import_module
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

infer = import_module("12_pilot50_infer")
analysis = import_module("13_pilot50_density_and_e01_e06")
HORIZON = 6 * 3600


def prefix_predictions(signal, fs, start, onset, wf, model):
    # Exclude the sample at onset even when floating-point seconds round up.
    stop = int(np.ceil((onset - start) * fs))
    while stop > 0 and start + (stop - 1) / fs >= onset:
        stop -= 1
    if stop < HORIZON * fs:
        return None
    _, info = infer.nk.ecg_peaks(signal[:stop], sampling_rate=round(fs), method="neurokit")
    q = np.unique(info["ECG_R_Peaks"])
    if len(q) < 62:
        return None
    rr = np.diff(q) / fs
    groups = rr[:len(rr) // 60 * 60].reshape(-1, 60).astype(np.float32)
    valid = ((groups > 0.05) & (groups < 10.0)).all(axis=1)
    positions = np.flatnonzero(valid) * 60
    if not len(positions):
        return None
    tf = infer.tf
    n = len(positions)
    output = model(x=tf.constant(groups[valid]), prec_windows=tf.constant(np.arange(n, dtype=np.int32)),
                   glob_lab=tf.ones(n), ids=tf.constant([wf] * n))
    ends = start + q[positions + 60] / fs
    if np.any(ends >= onset):
        raise ValueError(f"Prefix inference returned a window ending at or after onset for {wf}")
    return pd.DataFrame({"block_idx": 0, "start_sec": start + q[positions] / fs,
                         "end_sec": ends, "usable": True, "pred": output["pred"].numpy().ravel()})


def features(predictions, onset, strategy):
    if predictions is None:
        return {}
    af, usable = analysis.decode_within_usable(predictions, strategy)
    # The final RR window usually stops before onset. Record that lag explicitly.
    if not usable or usable[-1][0] + HORIZON > usable[-1][1]:
        return {}
    end = usable[-1][1]
    start = end - HORIZON
    runs = analysis.intersect_ivs(af, [(start, end)])
    durations = [b - a for a, b in runs]
    total = sum(durations)
    density = analysis.charitos_density(
        [(0.0 if a == start else a - start, HORIZON if b == end else b - start) for a, b in runs],
        HORIZON,
    )
    return {"window_start_s": start, "window_end_s": end, "lag_s": onset - end,
            "density": density, "burden": total / HORIZON, "run_count": len(runs),
            "recency_s": onset - runs[-1][1] if runs else np.nan,
            "longest_share": max(durations) / total if total else np.nan}


def replay_record(wf, targets, model):
    rows = []
    patient = wf.split("-")[0]
    rel = f"{patient[:3]}/{patient}"
    fs, segments, status = infer.parse_master_segments(rel, wf)
    if status != "ok":
        raise RuntimeError(f"{wf}: {status}")

    def signals():
        for _, name, null, start, end in segments:
            if null:
                continue
            path = f"{infer.DEST}/{rel}/{name}"
            header = infer.wfdb.rdheader(path)
            channel, lead = infer.pick_ecg(header.sig_name)
            if channel is not None:
                record = infer.wfdb.rdrecord(path, channels=[channel])
                yield start, end, lead, record.p_signal[:, 0].astype(np.float32), record.fs

    pending = set(targets.start_s)
    for start, _, signal in infer.continuous_ecg(signals(), fs):
        stop = start + len(signal) / fs
        for onset in sorted(value for value in pending if start <= value < stop):
            pending.remove(onset)
            pred = prefix_predictions(signal, fs, start, onset, wf, model)
            for row in targets[targets.start_s.eq(onset)].to_dict("records"):
                strategy = "raw" if row["estimator"] == "ArNet2_raw" else "bridge60s_min60s"
                rows.append({**row, **features(pred, onset, strategy)})
    if pending:
        raise ValueError(f"{wf}: {len(pending)} onsets outside available ECG blocks")
    print(f"{wf}: replayed {targets.start_s.nunique()} prefixes", flush=True)
    return rows


def pilot_queue_alive():
    return subprocess.run(["tmux", "has-session", "-t", "=mimic3_pilot_queue"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main():
    base = Path(infer.BASE)
    cohort = pd.read_csv(base / "tables/pilot50_selected_cohort.csv")
    model = infer.tf.saved_model.load(
        "/data/mithunmanivannan/datasets/AFtoolkit/detection/exported_model"
    ).signatures["predict_fixed"]
    pending = dict(zip(cohort.wf_filename, cohort.subject_id, strict=True))
    rows = []
    while pending:
        for wf, sid in list(pending.items()):
            path = Path(infer.PRED_DIR) / f"{wf}.parquet"
            cutoff = max(Path(infer.__file__).stat().st_mtime,
                         Path(infer.continuous_ecg.__code__.co_filename).stat().st_mtime)
            if not path.is_file() or path.stat().st_mtime <= cutoff:
                continue
            prediction = pd.read_parquet(path)
            prediction = prediction[prediction.detector.eq("ArNet2")]
            targets = []
            for strategy, label in (("raw", "ArNet2_raw"), ("bridge60s_min60s", "ArNet2_decoded")):
                af, usable = analysis.decode_within_usable(prediction, strategy, 0.0, float(prediction.end_sec.max()))
                targets.extend(row for row in analysis.episode_rows(wf, sid, label, af, usable)
                               if row["has_ons"])
            if targets:
                rows.extend(replay_record(wf, pd.DataFrame(targets), model))
            del pending[wf]
            print(f"Pre-onset replay processed {len(cohort)-len(pending)}/{len(cohort)} recordings", flush=True)
        if pending:
            if not pilot_queue_alive():
                raise RuntimeError(f"Revised inference exited with {len(pending)} replay inputs missing")
            time.sleep(15)

    while pilot_queue_alive():
        time.sleep(15)
    queue_log = (base / "work/queue_pilot.log").read_text()
    if "finished 13_pilot50_density_and_e01_e06.py" not in queue_log:
        raise RuntimeError("Revised pilot analysis did not finish successfully.")
    episodes = pd.read_csv(base / "tables/pilot50_episodes.csv")
    expected = episodes[episodes.has_ons & episodes.estimator.isin(["ArNet2_raw", "ArNet2_decoded"])]
    keys = ["wf_filename", "estimator", "start_s", "end_s", "has_off"]
    observed_keys = Counter((r["wf_filename"], r["estimator"], round(r["start_s"], 6),
                             round(r["end_s"], 6), r["has_off"]) for r in rows)
    expected_keys = Counter((wf, estimator, round(start, 6), round(end, 6), event)
                            for wf, estimator, start, end, event in
                            expected[keys].itertuples(index=False, name=None))
    if observed_keys != expected_keys:
        raise RuntimeError("Replay episodes disagree with the verified pilot ledger.")
    table = pd.DataFrame(rows).reindex(columns=[*episodes.columns, "window_start_s", "window_end_s",
                                               "lag_s", "density", "burden", "run_count",
                                               "recency_s", "longest_share"])
    table.to_csv(base / "tables/pilot50_pre_onset_features.csv", index=False)
    results = []
    for estimator, group in table.groupby("estimator"):
        data = group.dropna(subset=["density", "burden", "run_count", "recency_s", "longest_share"])
        events = int(data.has_off.sum())
        patients = data.subject_id.nunique()
        print(f"{estimator}: {len(data)}/{len(group)} eligible episodes, {patients} patients, {events} offsets")
        if events <= 5 or patients <= 5:
            continue
        covariates = pd.DataFrame({"density_per_0_10": data.density * 10, "burden": data.burden,
                                   "log_count": np.log1p(data.run_count),
                                   "log_recency": np.log1p(data.recency_s),
                                   "longest_share": data.longest_share})
        if np.linalg.matrix_rank(covariates - covariates.mean()) < covariates.shape[1]:
            print(f"{estimator}: adjusted Cox fit unidentified", flush=True)
            continue
        fit = PHReg(data.dur_s, covariates, status=data.has_off.astype(int),
                    ties="efron").fit(groups=data.subject_id)
        low, high = np.exp(fit.conf_int()[0])
        results.append((estimator, len(data), patients, events, np.exp(fit.params[0]), low, high))
    pd.DataFrame(results, columns=["estimator", "episodes", "patients", "events", "hr_per_0_10",
                                   "ci_low", "ci_high"]).to_csv(
        base / "tables/pilot50_pre_onset_termination.csv", index=False)


if __name__ == "__main__":
    main()
