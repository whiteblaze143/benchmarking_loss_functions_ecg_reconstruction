"""Test prior completed AF episode duration on the frozen one-hour endpoint."""
import numpy as np
import pandas as pd

from ambulatory_history_ablation import compare, score_models, tables
from run_all import FROZEN, TOL

RECORD = ["cohort", "record"]
RUN = RECORD + ["run"]
WINDOW = 6 * 3600
BASE = ["burden", "log_runs", "log_recency"]
A = BASE + ["prior_available"]
B = A + ["log_last_duration"]
COUNT = A + ["log_prior_count"]
SPECS = {
    "history": BASE,
    "history_density": BASE + ["density"],
    "availability": A,
    "last_duration": B,
    "last_duration_density": B + ["density"],
    "completed_count": COUNT,
    "prior_persistence": COUNT + ["prior_persistence"],
}
CONTRASTS = [
    ("history", "history_density"),
    ("availability", "last_duration"),
    ("last_duration", "last_duration_density"),
    ("completed_count", "prior_persistence"),
]


def prior_features(onset, runs):
    prior = runs.loc[runs.completed & (runs.onset_sec >= onset - WINDOW)
                     & (runs.offset_sec <= onset - TOL)]
    count = len(prior)
    if not count:
        return 0, 0., 0.
    last_duration = prior.loc[prior.offset_sec.idxmax(), "dur_sec"]
    return count, last_duration, float(prior.dur_sec.gt(3600).mean())


def prepare():
    ledger = pd.read_parquet(FROZEN / "stage2/runs_g0.parquet").rename(columns={"run_id": "run"})
    ledger["observed_offset"] = ~ledger.boundary_censored_end & ledger.next_rhythm_class.ne("UNKNOWN")
    ledger["completed"] = ~ledger.boundary_censored_start & ledger.observed_offset
    onset = pd.read_parquet(tables / "onset.parquet").query("hours == 6").copy()
    indices = onset.merge(ledger[RUN + ["onset_sec", "offset_sec", "dur_sec", "observed_offset",
                                         "boundary_censored_start", "patient"]].rename(
        columns={"patient": "ledger_patient"}), on=RUN, validate="one_to_one", how="left", indicator=True)
    assert indices._merge.eq("both").all() and not indices.boundary_censored_start.any()
    assert indices.patient.eq(indices.cohort + ":" + indices.ledger_patient.astype(str)).all()
    assert np.allclose(indices.end, indices.onset_sec, atol=TOL, rtol=0)
    assert np.allclose(indices.duration, indices.dur_sec, atol=TOL, rtol=0)
    assert np.allclose(indices.end + indices.duration, indices.offset_sec, atol=TOL, rtol=0)
    assert indices.terminated.eq(indices.observed_offset).all()

    frame = indices[indices.status.eq("defined")].copy()
    assert len(frame) == 3055 and frame.patient.nunique() == 134
    by_record = dict(tuple(ledger.groupby(RECORD)))
    values = []
    for row in frame.itertuples():
        runs = by_record[row.cohort, row.record]
        full = prior_features(row.end, runs)
        past_only = runs[runs.offset_sec <= row.end - TOL]
        assert row.run not in set(past_only.run)
        assert full == prior_features(row.end, past_only)
        values.append(full)
    frame[["prior_count", "prior_last_sec", "prior_persistence"]] = values
    frame["prior_available"] = frame.prior_count.gt(0).astype(int)
    frame["log_last_duration"] = np.log1p(frame.prior_last_sec)
    frame["log_prior_count"] = np.log1p(frame.prior_count)
    frame["log_runs"] = np.log1p(frame.runs)
    frame["log_recency"] = np.log1p(frame.recency_sec)
    return frame


def verify_original(frame):
    old = pd.read_csv(tables / "leave_one_cohort_out_ipcw.csv").set_index(["cohort", "model"])
    controls = {name: SPECS[name] for name in ("history", "history_density")}
    for cohort, test in frame.groupby("cohort"):
        metrics = score_models(frame[frame.cohort.ne(cohort)], test, controls, calibration=True)
        for model, value in metrics.items():
            expected = old.loc[(cohort, model), ["auc_ipcw", "brier_ipcw", "observed_risk_ipcw",
                                                 "mean_predicted_risk_ipcw"]].to_numpy(dtype=float)
            assert np.allclose(value, expected, atol=1e-10, rtol=0)


if __name__ == "__main__":
    frame = prepare()
    verify_original(frame)
    print("Source ledger and original holdout metrics verified", flush=True)
    extended = []
    rows = compare(frame, "prior_episode", SPECS, CONTRASTS, calibration=True, extended_rows=extended)
    pd.DataFrame(rows).to_csv(tables / "ambulatory_prior_episode_ablation.csv", index=False)
    frame["prior_at_least_two"] = frame.prior_count.ge(2)
    coverage = frame.groupby("cohort").agg(episodes=("run", "size"), patients=("patient", "nunique"),
                                           prior_available=("prior_available", "sum"),
                                           prior_at_least_two=("prior_at_least_two", "sum"))
    coverage.to_csv(tables / "ambulatory_prior_episode_coverage.csv")

    pd.DataFrame(extended).to_csv(tables / "ambulatory_prior_episode_extended_metrics.csv", index=False)
