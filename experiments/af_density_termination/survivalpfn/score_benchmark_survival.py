"""Score event-time ranking and integrated Brier on the common saved horizon grid."""
import argparse
from pathlib import Path

from lifelines.utils import concordance_index
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sksurv.metrics import CensoringDistributionEstimator

from assemble_benchmark import STAGES
from run_matched import prepare, splits


GRID = np.array([360, 900, 1800, 3600, 7200])
TAU = 3600
CLASSIFIERS = {"Logistic", "RidgeLogistic", "RandomForestClassifier", "CatBoostClassifier", "XGBoostClassifier"}


def uno_concordance(duration, event, risk, censoring):
    cases = np.flatnonzero(event & (duration < TAU))
    if not len(cases):
        return np.nan
    survival = censoring.predict_proba(duration[cases])
    if (survival <= 0).any():
        return np.nan
    pair_weight = survival**-2
    comparable = duration[cases, None] < duration
    tied_censoring = (duration[cases, None] == duration) & ~event
    comparable |= tied_censoring
    difference = risk[cases, None] - risk
    concordance = (difference > 1e-8) + .5 * (np.abs(difference) <= 1e-8)
    denominator = pair_weight @ comparable.sum(axis=1)
    return pair_weight @ (concordance * comparable).sum(axis=1) / denominator if denominator else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    root = parser.parse_args().artifact
    cohort = prepare()
    masks = {(protocol, split): mask for protocol, split, mask in splits(cohort)}
    censoring = {}
    for key, mask in masks.items():
        for population in ("all", "complete_previous"):
            train = cohort[~mask]
            if population == "complete_previous":
                train = train[train.prior_available.eq(1)]
            outcomes = train[["terminated", "duration"]].to_records(index=False)
            censoring[(*key, population)] = CensoringDistributionEstimator().fit(outcomes)
    results = []
    labels = ["protocol", "split", "model", "spec", "population"]
    for stage in STAGES:
        predictions = pd.read_parquet(root / stage / "held_out_predictions.parquet")
        predictions = predictions[~predictions.model.isin(CLASSIFIERS)]
        predictions["split"] = predictions.split.astype(str)
        for key, part in predictions.groupby(labels):
            protocol, split, model, spec, population = key
            duration = part.duration.to_numpy()
            event = part.terminated.to_numpy(dtype=bool)
            risk = part.risk_3600.to_numpy()
            harrell = concordance_index(duration, -risk, event) if event.any() else np.nan
            uno = uno_concordance(duration, event, risk, censoring[(protocol, split, population)])
            results.append(dict(zip(labels, key)) | dict(stage=stage, episodes=len(part),
                                patients=part.patient.nunique(), harrell_c_one_hour_risk=harrell,
                                uno_c_one_hour_risk_truncated_at_3600=uno))
        print(stage, flush=True)
    folder = root / "combined"
    pd.DataFrame(results).to_csv(folder / "survival_concordance_by_split.csv", index=False)
    write_integrated_brier(folder)


def write_integrated_brier(folder):
    scores = pd.read_csv(folder / "benchmark_survival.csv", keep_default_na=False, na_values=[""])
    scores = scores[scores.horizon.isin(GRID)]
    ibs_keys = ["protocol", "model", "spec", "population", "cohort", "stage"]
    rows = []
    for key, group in scores.groupby(ibs_keys):
        group = group.sort_values("horizon")
        assert np.array_equal(group.horizon, GRID)
        brier = group.brier.to_numpy()
        estimate = trapezoid(brier, GRID) / (GRID[-1] - GRID[0]) if np.isfinite(brier).all() else np.nan
        rows.append(dict(zip(ibs_keys, key)) | dict(episodes=group.episodes.iloc[0],
                         patients=group.patients.iloc[0], ibs_5_point_360_to_7200=estimate))
    pd.DataFrame(rows).to_csv(folder / "survival_integrated_brier_saved_grid.csv", index=False)


if __name__ == "__main__":
    main()
