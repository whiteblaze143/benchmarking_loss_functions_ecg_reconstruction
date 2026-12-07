"""Combine benchmark scores and build model-matched one-hour comparisons."""
import argparse
from pathlib import Path

import pandas as pd

from verify_benchmark_predictions import audit

STAGES = ("cpu_matched", "tree_baselines", "neural_baselines", "duration_heuristics", "piecewise_cox")
PAIRINGS = [
    ("density", "burden_density", "add_burden_to_density"),
    ("burden", "burden_density", "add_density_to_burden"),
    ("history", "history_density", "add_density_to_history"),
    ("longest", "longest_density", "add_density_to_longest"),
    ("previous_history", "previous_history_density", "add_density_to_previous_history"),
    ("full", "full_density", "add_density_to_full"),
    ("history", "previous_history", "add_previous_duration"),
    ("longest", "full", "add_previous_duration_to_longest"),
    ("history_density", "previous_history", "previous_duration_vs_density"),
]
KEYS = ["protocol", "cohort", "model", "population", "horizon"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    out = args.artifact / "combined"
    out.mkdir(exist_ok=True)
    missing = [stage for stage in STAGES if not (args.artifact / stage / "benchmark_survival.csv").exists()]
    if missing and args.require_all:
        raise RuntimeError(f"Missing benchmark outputs for {missing}")
    sources = tuple(stage for stage in STAGES if stage not in missing)
    if "cpu_matched" not in sources:
        sources = ("core", *sources)
    audit(args.artifact, sources).to_csv(out / "prediction_audit.csv", index=False)
    frames = []
    for metric in ("benchmark_survival", "benchmark_classification"):
        parts = []
        for stage in sources:
            path = args.artifact / stage / f"{metric}.csv"
            if path.is_file():
                part = pd.read_csv(path, keep_default_na=False, na_values=[""])
                if not part.empty:
                    parts.append(part.assign(stage=stage))
        if parts:
            frame = pd.concat(parts, ignore_index=True)
            assert not frame.duplicated(KEYS + ["spec"]).any()
            frame.to_csv(out / f"{metric}.csv", index=False)
            frames.append(frame)
    for table in ("patient_balanced_results", "calibration_and_precision_recall"):
        parts = [pd.read_csv(args.artifact / stage / f"{table}.csv", keep_default_na=False, na_values=[""]).assign(stage=stage)
                 for stage in sources if (args.artifact / stage / f"{table}.csv").is_file()]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / f"{table}.csv", index=False)
    scores = pd.concat(frames, ignore_index=True)
    index = KEYS + ["stage"]
    pairs = []
    for baseline, augmented, name in PAIRINGS:
        comparison = scores[scores.spec.eq(baseline)].merge(
            scores[scores.spec.eq(augmented)], on=index, suffixes=("_base", "_augmented"),
            validate="one_to_one")
        assert comparison.episodes_base.equals(comparison.episodes_augmented)
        assert comparison.patients_base.equals(comparison.patients_augmented)
        comparison["comparison"] = name
        comparison["delta_auc"] = comparison.auc_augmented - comparison.auc_base
        comparison["brier_improvement"] = comparison.brier_base - comparison.brier_augmented
        pairs.append(comparison)
    changes = pd.concat(pairs, ignore_index=True)
    changes[changes.comparison.str.startswith("add_density")].to_csv(
        out / "density_incremental_value.csv", index=False)
    changes[changes.comparison.str.contains("previous_duration")].to_csv(
        out / "previous_duration_incremental_value.csv", index=False)
    scores[scores.protocol.eq("cohort_holdout")].to_csv(
        out / "leave_one_cohort_out_results.csv", index=False)
    scores[["model", "spec", "population", "stage"]].drop_duplicates().to_csv(
        out / "prediction_model_registry.csv", index=False)
    primary = changes.query("comparison == 'add_density_to_history' and protocol == 'legacy_grouped' "
                            "and cohort == 'Pooled' and horizon == 3600 and population == 'all'")
    lines = ["# Ambulatory termination prediction benchmark", "",
             "Changes compare the same model on the same held-out episodes.",
             "Positive Brier improvement favors adding density.", "",
             "| Model | Episodes | Patients | Δ AUROC | Brier improvement |",
             "|---|---:|---:|---:|---:|"]
    for row in primary.itertuples():
        lines.append(f"| {row.model} | {row.episodes_base} | {row.patients_base} | "
                     f"{row.delta_auc:+.4f} | {row.brier_improvement:+.5f} |")
    if missing:
        lines.extend(["", "Pending benchmark stages", *(f"- {stage}" for stage in missing)])
    (out / "PREDICTION_BASELINE_BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
