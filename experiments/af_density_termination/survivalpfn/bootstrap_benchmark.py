"""Compute paired one-hour patient-bootstrap intervals for each benchmark family."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from assemble_benchmark import PAIRINGS, STAGES
from run_matched import KEY, OUTCOME, weight_outcomes
from score_pooled import bootstrap, bootstrap_auc


def comparisons(group, pairings):
    for base, augmented, label in pairings:
        if not {base, augmented} <= set(group.spec):
            continue
        pair = group[group.spec.isin([base, augmented])].pivot(
            index=KEY + OUTCOME, columns="spec", values="risk_3600").reset_index()
        assert pair[[base, augmented]].notna().all().all()
        for cohort, subset in [("Pooled", pair), *pair.groupby("cohort")]:
            data = weight_outcomes(subset.reset_index(drop=True), 3600)
            counts = bootstrap(data)
            weights = counts * data.weight.to_numpy()
            event = data.event.to_numpy()
            left, right = data[base].to_numpy(), data[augmented].to_numpy()
            auc = bootstrap_auc(right, event, weights) - bootstrap_auc(left, event, weights)
            brier = weights @ ((left - event)**2 - (right - event)**2) / counts.sum(axis=1)
            for metric, draws in [("delta_auc", auc), ("brier_improvement", brier)]:
                valid = draws[1:][np.isfinite(draws[1:])]
                low, high = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                yield dict(comparison=label, cohort=cohort, metric=metric, estimate=draws[0],
                           ci_low=low, ci_high=high, valid_draws=len(valid), episodes=len(data),
                           patients=data.patient.nunique())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stages", nargs="+", default=STAGES)
    parser.add_argument("--comparison", choices=[label for _, _, label in PAIRINGS])
    args = parser.parse_args()
    pairings = [pair for pair in PAIRINGS if not args.comparison or pair[2] == args.comparison]
    out = args.root / "combined"
    out.mkdir(exist_ok=True)
    fields = ["protocol", "model", "population"]
    output = []
    for stage in args.stages:
        file = args.root / stage / "held_out_predictions.parquet"
        if not file.is_file():
            raise FileNotFoundError(file)
        frame = pd.read_parquet(file)
        for values, group in frame.groupby(fields):
            labels = dict(zip(fields, values))
            output.extend(dict(stage=stage, **labels, **row) for row in comparisons(group, pairings))
    target = out / (f"paired_bootstrap_{args.comparison}.csv" if args.comparison
                    else "paired_bootstrap_results.csv")
    pd.DataFrame(output).to_csv(target, index=False)


if __name__ == "__main__":
    main()
