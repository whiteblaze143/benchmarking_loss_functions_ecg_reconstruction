"""Pair one-hour predictions and bootstrap patients within each cohort."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_matched import KEY, OUTCOME, weight_outcomes

SPECS = ["history", "history_density"]
MODELS = ["Cox", "SurvivalPFN"]


def bootstrap_auc(risk, event, weights):
    order = np.argsort(risk)
    unique = np.r_[0, np.flatnonzero(np.diff(risk[order])) + 1]
    ordered = weights[:, order]
    cases = np.add.reduceat(ordered * event[order], unique, axis=1)
    controls = np.add.reduceat(ordered * (1 - event[order]), unique, axis=1)
    pairs = cases.sum(axis=1) * controls.sum(axis=1)
    concordant = (cases * (np.cumsum(controls, axis=1) - controls / 2)).sum(axis=1)
    return np.divide(concordant, pairs, out=np.full(len(pairs), np.nan), where=pairs > 0)


def bootstrap(frame):
    rng = np.random.default_rng(921)
    counts = np.ones((1001, len(frame)), dtype=int)
    for _, cohort in frame.groupby("cohort"):
        patients, codes = np.unique(cohort.patient, return_inverse=True)
        draws = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=1000)
        counts[1:, cohort.index] = draws[:, codes]
    return counts


def score(predictions):
    rows = []
    for protocol, group in predictions.groupby("protocol"):
        wide = group.pivot(index=KEY + OUTCOME, columns=["model", "spec"], values="risk_3600")
        assert wide.notna().all().all()
        frame = weight_outcomes(wide.index.to_frame(index=False), 3600)
        counts = bootstrap(frame)
        weights = counts * frame.weight.to_numpy()
        event = frame.event.to_numpy()
        auc, brier = {}, {}
        for model in MODELS:
            baseline, augmented = [wide[(model, spec)].to_numpy() for spec in SPECS]
            auc[model] = bootstrap_auc(augmented, event, weights) - bootstrap_auc(baseline, event, weights)
            brier[model] = weights @ ((baseline - event)**2 - (augmented - event)**2) / counts.sum(axis=1)
        for metric, values in [("delta_auc", auc), ("brier_improvement", brier)]:
            values["SurvivalPFN minus Cox"] = values["SurvivalPFN"] - values["Cox"]
            for model, draws in values.items():
                low, high = np.nanquantile(draws[1:], [0.025, 0.975])
                rows.append(dict(protocol=protocol, metric=metric, model=model, estimate=draws[0],
                                 ci_low=low, ci_high=high, valid_draws=np.isfinite(draws[1:]).sum(),
                                 episodes=len(frame), patients=frame.patient.nunique()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    frame = pd.read_parquet(out / "held_out_predictions.parquet")
    frame = frame[frame.population.eq("all") & frame.model.isin(MODELS) & frame.spec.isin(SPECS)]
    score(frame).to_csv(out / "pooled_stratified_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
