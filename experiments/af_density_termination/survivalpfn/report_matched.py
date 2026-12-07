"""Write the ambulatory benchmark summary and core comparison figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    scores = pd.read_csv(out / "benchmark_survival.csv")
    inc = pd.read_csv(out / "density_incremental_value.csv")
    paired = pd.read_csv(out / "paired_bootstrap_results.csv")
    primary = inc.query(
        "protocol == 'legacy_grouped' and population == 'all' and "
        "spec_base == 'history' and horizon == 3600 and cohort == 'Pooled'"
    )
    lines = [
        "# Ambulatory AF termination prediction benchmark", "",
        "The primary comparison adds six-hour AF density to conventional AF history.",
        "Positive increments favor adding density. Results use annotation-defined offsets.",
        "", "| Model | Episodes | Patients | AUROC change | Brier improvement |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples():
        lines.append(f"| {row.model} | {row.episodes_base} | {row.patients_base} | "
                     f"{row.delta_auc:+.4f} | {row.brier_improvement:+.5f} |")
    lines.extend([
        "", "Patient-cluster intervals by cohort are in paired_bootstrap_results.csv.",
        "Those intervals condition on fitted predictions and censoring weights.",
    ])
    (out / "PREDICTION_BASELINE_BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n")
    one_hour = scores.query(
        "protocol == 'legacy_grouped' and population == 'all' and "
        "spec == 'history_density' and horizon == 3600 and cohort == 'Pooled'"
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, frame, metric, xlabel in (
        (axes[0], one_hour, "auc", "One-hour AUROC"),
        (axes[1], primary, "delta_auc", "AUROC change from density"),
        (axes[2], primary, "brier_improvement", "Brier improvement from density"),
    ):
        ax.barh(frame.model, frame[metric], color="#25668a")
        ax.set_xlabel(xlabel)
        ax.axvline(0, color="0.4", linewidth=0.7)
    fig.savefig(out / "one_hour_model_comparisons.pdf")
    plt.close(fig)

    subset = paired.query(
        "protocol == 'cohort_holdout' and population == 'all' and model in ['Cox', 'SurvivalPFN']"
    ).dropna(subset=["auc_low", "auc_high"])
    if len(subset):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for i, row in enumerate(subset.itertuples()):
            ax.hlines(i, row.auc_low, row.auc_high, color="#25668a")
            ax.plot(row.delta_auc, i, "o", color="#25668a")
        ax.set_yticks(range(len(subset)), subset.cohort + " / " + subset.model)
        ax.axvline(0, color="0.4", linewidth=0.7)
        ax.set_xlabel("One-hour AUROC change from adding density")
        fig.savefig(out / "cohort_holdout_density.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
