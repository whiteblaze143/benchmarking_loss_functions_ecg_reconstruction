"""Cohort-stratified patient bootstrap with paired LOCO model refitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from replay_loco_uncertainty import parent

ARMS = {
    "short": ["burden_full_6h", "w6h_zero", "density_strict100_6h"],
    "long": ["burden_full_24h", "density_strict100_24h"],
}


def sample_patients(data, rng):
    """Sample complete patient clusters independently within each cohort."""
    pieces = []
    for _, group in data.groupby("cohort", sort=True):
        patients = [frame for _, frame in group.groupby("patient_id", sort=True)]
        chosen = rng.integers(len(patients), size=len(patients))
        for draw, index in enumerate(chosen):
            cluster = patients[index].copy()
            cluster["patient_id"] = f"{cluster.cohort.iloc[0]}:bootstrap:{draw}"
            pieces.append(cluster)
    return pd.concat(pieces, ignore_index=True)


def paired_score(data):
    cohort_scores = []
    for cohort in sorted(data.cohort.unique()):
        train = data[data.cohort != cohort].reset_index(drop=True)
        test = data[data.cohort == cohort].reset_index(drop=True)
        if set(train.patient_id) & set(test.patient_id):
            raise ValueError("Training and evaluation patients overlap")
        _, outcome, weight = parent.corrected_ipcw_B_numpy(
            test["remaining_sec"].clip(lower=1e-3).to_numpy(), test["terminated"].to_numpy(int), parent.HORIZON)
        if len(np.unique(outcome[weight > 0])) < 2:
            return np.nan, "undefined_test_auc"
        scores = []
        for columns in ARMS.values():
            state = parent.fit_model_state("M03_RegDiscreteLogit", train, columns,
                                           seed=2026, device="cpu", horizon=parent.HORIZON)
            predicted, _ = parent.predict_model_state(state, test)
            auc = parent.fast_weighted_auroc_and_briers(outcome, weight, predicted)[0]
            scores.append(auc)
        if not np.isfinite(scores).all():
            return np.nan, "nonfinite_prediction_or_auc"
        cohort_scores.append(scores[1] - scores[0])
    return float(np.mean(cohort_scores)), "valid"


def run(data, repetitions, seed=2026):
    point, status = paired_score(data)
    if status != "valid":
        raise ValueError(f"Original LOCO evaluation failed: {status}")
    rng = np.random.default_rng(seed)
    draws, failures = [], {}
    for index in range(repetitions):
        try:
            delta, status = paired_score(sample_patients(data, rng))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            delta, status = np.nan, type(error).__name__
        if status == "valid" and np.isfinite(delta):
            draws.append(delta)
        else:
            failures[status] = failures.get(status, 0) + 1
        if (index + 1) % 100 == 0:
            print(f"Completed {index + 1}/{repetitions} paired refits", flush=True)
    valid = len(draws)
    lower, upper = (np.quantile(draws, [0.025, 0.975])
                    if valid >= 0.9 * repetitions else (np.nan, np.nan))
    return dict(point=point, lower=lower, upper=upper, repetitions=repetitions,
                valid=valid, invalid=repetitions - valid,
                failure_counts="|".join(f"{key}={value}" for key, value in sorted(failures.items())),
                direction_proportion=float(np.mean(np.asarray(draws) > 0)) if valid else np.nan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=2200)
    args = parser.parse_args()
    data = pd.read_parquet(parent.MULTI_LOCAL / "multiday_multiscale_manifest.parquet")
    data = data.dropna(subset=["density_strict100_6h", "density_strict100_24h"]).reset_index(drop=True)
    result = run(data, args.repetitions)
    result.update(model="M03_RegDiscreteLogit", reference="A_Short6h_BurdenDensity",
                  comparison="B_LongW_BurdenDensity", aggregation="cohort_macro",
                  uncertainty="patient_bootstrap_refit_loco", episodes=len(data),
                  patients=data.patient_id.nunique(), cohorts=data.cohort.nunique())
    output = Path(__file__).resolve().parents[1] / "results/loco_refit_uncertainty.csv"
    pd.DataFrame([result]).to_csv(output, index=False)


if __name__ == "__main__":
    main()
