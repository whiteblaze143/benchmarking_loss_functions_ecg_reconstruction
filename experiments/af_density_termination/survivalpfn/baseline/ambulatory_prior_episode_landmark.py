"""Evaluate a 30-minute update on episodes with matched pre-onset history."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ambulatory_history_ablation import compare, tables
from ambulatory_prior_episode_ablation import RUN, SPECS, TOL, prepare

MINUTES = 30


def landmark_frame():
    onset = prepare()
    landmarks = pd.read_parquet(tables / "landmark.parquet").query(
        "minutes == @MINUTES and exposure == 'pre_onset'")
    landmarks = landmarks[landmarks.status.eq("defined")]
    match = landmarks[RUN + ["remaining", "end", "terminated"]].merge(
        onset, on=RUN, how="left", validate="one_to_one", suffixes=("_landmark", ""), indicator="landmark_join")
    assert match.landmark_join.eq("both").all()
    assert np.allclose(match.end, match.end_landmark, rtol=0, atol=TOL)
    assert match.terminated.eq(match.terminated_landmark).all()
    assert np.allclose(match.duration - MINUTES * 60, match.remaining, rtol=0, atol=TOL)
    assert match.remaining.gt(0).all()
    assert set(map(tuple, match[RUN].to_numpy())) == set(
        map(tuple, onset.loc[onset.duration.gt(MINUTES * 60), RUN].to_numpy()))
    return match.assign(duration=match.remaining)


def plot_calibration(result):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), layout="constrained", sharey=True)
    labels = ["Clock only", "History", "+ Last duration", "+ Density"]
    for ax, (cohort, group) in zip(axes, result.groupby("cohort")):
        values = np.r_[group.base_predicted_risk.iloc[0], group.model_predicted_risk]
        observed = 1 - group.observed_risk.iloc[0]
        ax.axhline(observed, color="#64748b", linestyle="--", label="Observed")
        ax.plot(range(len(labels)), 1 - values, "o", color="#075985", label="Predicted")
        ax.set(title=cohort, ylim=(0, 1), xticks=range(len(labels)), xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=35)
    axes[0].set_ylabel("Probability of another hour in AF")
    axes[0].legend(frameon=False, loc="lower left")
    folder = tables.parent / "figures"
    fig.savefig(folder / "ambulatory_prior_episode_landmark_calibration.png", dpi=300)


if __name__ == "__main__":
    primary = pd.read_csv(tables / "ambulatory_prior_episode_ablation.csv").query(
        "baseline == 'availability' and model == 'last_duration'")
    if not (primary.delta_brier.lt(0).sum() >= 2
            and primary.delta_brier.le(-0.005).any()
            and primary.delta_brier.le(0.005).all()
            and primary.brier_hi.lt(0).any()):
        raise RuntimeError("The same-endpoint results did not clear the landmark gate")
    frame = landmark_frame()
    specs = {"clock": [], **{name: SPECS[name] for name in
                             ("availability", "last_duration", "last_duration_density")}}
    contrasts = list(zip(specs, list(specs)[1:]))
    extended = []
    rows = compare(frame, "prior_episode_landmark", specs, contrasts, calibration=True, extended_rows=extended)
    result = pd.DataFrame(rows)
    result.to_csv(tables / "ambulatory_prior_episode_landmark.csv", index=False)
    pd.DataFrame(extended).to_csv(tables / "ambulatory_prior_episode_landmark_extended_metrics.csv", index=False)
    plot_calibration(result)
