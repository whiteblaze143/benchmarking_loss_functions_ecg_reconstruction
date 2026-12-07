"""Plot one-hour density increments across available SurvivalPFN contexts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from score_pooled import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    root = parser.parse_args().artifact
    runs = [("core", "Full training fold")]
    for size in (512, 1024, 2048):
        runs.extend([
            (f"context_{size}", f"{size:,} episodes"),
            (f"context_{size}_patient_balanced", f"{size:,} patient-balanced"),
        ])
    results = []
    for name, label in runs:
        directory = root / name
        if not (directory / "paired_bootstrap_results.csv").is_file():
            continue
        saved = directory / "pooled_stratified_bootstrap.csv"
        if saved.is_file():
            intervals = pd.read_csv(saved)
        else:
            predictions = pd.read_parquet(directory / "held_out_predictions.parquet")
            intervals = score(predictions[predictions.model.isin(["Cox", "SurvivalPFN"])
                                          & predictions.spec.isin(["history", "history_density"])])
            intervals.to_csv(saved, index=False)
        results.append(intervals.query("model == 'SurvivalPFN'").assign(context=label))
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(root / "context_sensitivity_intervals.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, (metric, label) in zip(axes, [
        ("delta_auc", "One-hour AUROC change"), ("brier_improvement", "One-hour Brier improvement")
    ]):
        for protocol, offset, color, legend in [
            ("legacy_grouped", -0.13, "#25668a", "Patient-grouped folds"),
            ("cohort_holdout", 0.13, "#95632c", "Cohort holdouts pooled"),
        ]:
            subset = combined[(combined.protocol.eq(protocol)) & combined.metric.eq(metric)]
            for i, row in enumerate(subset.itertuples()):
                y = i + offset
                ax.hlines(y, row.ci_low, row.ci_high, color=color, linewidth=1.2)
                ax.plot(row.estimate, y, "o", color=color, markersize=4,
                        label=legend if i == 0 else None)
        ax.axvline(0, color="0.4", linewidth=0.8)
        ax.set_xlabel(label)
    labels = combined.context.drop_duplicates().tolist()
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    axes[1].legend(loc="best", frameon=False)
    fig.savefig(root / "context_sensitivity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
