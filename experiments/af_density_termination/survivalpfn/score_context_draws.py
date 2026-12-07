"""Reproduce saved context ensembles and quantify variation across the five draws."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_matched import HISTORY, KEY, SurvivalEstimator, evaluate, prepare, splits

STAGES = [f"context_{n}{suffix}" for n in (512, 1024, 2048)
          for suffix in ("", "_patient_balanced")]


def evaluate_stage(root, stage, estimator, frame):
    path = root / stage
    context = pd.read_parquet(path / "context_manifest.parquet")
    predictions = pd.read_parquet(path / "held_out_predictions.parquet")
    expected = predictions[predictions.model.eq("SurvivalPFN")].copy()
    expected.split = expected.split.astype(str)
    index = frame.set_index(KEY, verify_integrity=True)
    outputs = []
    for protocol, split, mask in splits(frame):
        test = expected[(expected.protocol == protocol) & (expected.split == split)]
        selected = context[(context.protocol == protocol) & (context.split.astype(str) == split)]
        draws = []
        for _, group in selected.groupby("draw"):
            keys = pd.MultiIndex.from_frame(group.sort_values("row")[KEY])
            training = index.loc[keys]
            assert set(training.index.get_level_values("patient")).isdisjoint(frame.loc[mask, "patient"])
            draws.append(training)
        assert len(draws) in (1, 5)
        for spec, columns in [("history", HISTORY), ("history_density", HISTORY + ["density"])]:
            rows = test[test.spec.eq(spec)].copy()
            x = index.loc[pd.MultiIndex.from_frame(rows[KEY]), columns].to_numpy(dtype=np.float32)
            values = []
            for training in draws:
                estimator.fit(X=training[columns].to_numpy(dtype=np.float32),
                              T=training.duration.to_numpy(dtype=np.float32),
                              delta=training.terminated.to_numpy(dtype=np.float32))
                values.append(1 - estimator.S(x, np.array([3600], dtype=np.float32))[:, 0])
            np.testing.assert_allclose(np.mean(values, axis=0), rows.risk_3600,
                                       atol=2e-5, rtol=2e-5)
            for draw in range(5):
                outputs.append(rows.assign(draw=draw, risk_3600=values[draw % len(values)]))
        print(stage, protocol, split, "five paired draw positions verified", flush=True)
    predicted = pd.concat(outputs, ignore_index=True)
    records = []
    for draw, group in predicted.groupby("draw"):
        scores = evaluate(group).query("horizon == 3600")
        x = scores.pivot(index=["protocol", "cohort"], columns="spec", values=["auc", "brier"])
        result = pd.DataFrame({"delta_auc": x.auc.history_density - x.auc.history,
                               "brier_improvement": x.brier.history - x.brier.history_density})
        records.append(result.reset_index().assign(draw=draw, stage=stage))
    return pd.concat(records, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    estimator = SurvivalEstimator(device="cuda:0", model_path=args.checkpoint, calibrate=False)
    frame = prepare()
    results = []
    for stage in STAGES:
        results.append(evaluate_stage(args.artifact, stage, estimator, frame))
        scores = pd.concat(results, ignore_index=True)
        scores.to_csv(args.artifact / "context_draw_scores.csv", index=False)
        summary = scores.groupby(["stage", "protocol", "cohort"])[["delta_auc", "brier_improvement"]].agg(
            ["mean", "std", "min", "max"])
        summary.columns = ["_".join(col) for col in summary.columns]
        summary.to_csv(args.artifact / "context_draw_variability.csv")


if __name__ == "__main__":
    main()
