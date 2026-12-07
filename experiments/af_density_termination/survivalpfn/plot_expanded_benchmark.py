"""Plot matched one-hour results from the completed benchmark."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    root = parser.parse_args().artifact
    folder = root / "combined"
    intervals = pd.read_csv(folder / "paired_bootstrap_results.csv")
    primary = intervals.query("protocol == 'legacy_grouped' and cohort == 'Pooled' "
                              "and population == 'all' and comparison == 'add_density_to_history'")
    scores = pd.concat([pd.read_csv(folder / f"benchmark_{task}.csv")
                        for task in ("survival", "classification")])
    one_hour = scores.query("protocol == 'legacy_grouped' and cohort == 'Pooled' "
                            "and population == 'all' and horizon == 3600 and spec == 'history_density'")
    ordering = one_hour.sort_values("auc").model.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(12, 8), sharey=True, layout="constrained")
    axes[0].scatter(one_hour.set_index("model").loc[ordering, "auc"], ordering, color="#25668a")
    axes[0].set_xlabel("One-hour AUROC with density")
    for ax, metric, label in zip(axes[1:], ["delta_auc", "brier_improvement"],
                                  ["AUROC change", "Brier improvement"]):
        table = primary[primary.metric.eq(metric)].set_index("model").loc[ordering]
        ax.hlines(ordering, table.ci_low, table.ci_high, color="#25668a")
        ax.plot(table.estimate, ordering, "o", color="#25668a", markersize=4)
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.set_xlabel(label)
    fig.suptitle("One-hour termination on patient-grouped folds · 3,055 episodes, 134 patients")
    fig.savefig(folder / "one_hour_expanded_baselines.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True, layout="constrained")
    for ax, cohort_panel in zip(axes, [False, True]):
        if cohort_panel:
            part = intervals.query("protocol == 'cohort_holdout' and cohort != 'Pooled' "
                                   "and population == 'all' and comparison == 'add_density_to_history' "
                                   "and metric == 'delta_auc'")
            colors = {"IRIDIA": "#25668a", "LTAFDB": "#a85f32", "SHDB": "#4a7a58"}
        else:
            part = intervals.query("protocol == 'legacy_grouped' and cohort == 'Pooled' "
                                   "and population == 'complete_previous' and metric == 'delta_auc' "
                                   "and comparison in ['add_density_to_longest', 'add_previous_duration_to_longest', "
                                   "'add_density_to_full']")
            part = part.assign(cohort=part.comparison)
            colors = {"add_density_to_longest": "#25668a",
                      "add_previous_duration_to_longest": "#a85f32", "add_density_to_full": "#4a7a58"}
        for offset, (name, color) in zip((-.20, 0, .20), colors.items()):
            series = part[part.cohort.eq(name)].set_index("model").reindex(ordering)
            y = [i + offset for i in range(len(ordering))]
            ax.hlines(y, series.ci_low, series.ci_high, color=color, linewidth=1)
            ax.plot(series.estimate, y, "o", color=color, markersize=3, label=name.replace("_", " "))
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.set_yticks(range(len(ordering)), ordering)
        ax.set_xlabel("Change in one-hour AUROC")
        ax.set_title("Cohort holdouts" if cohort_panel else "Complete prior episode · 3,022 episodes")
        ax.legend(frameon=False, fontsize=7)
    fig.savefig(folder / "prior_duration_and_cohort_holdouts.pdf")
    plt.close(fig)

    calibration = pd.read_csv(folder / "calibration_and_precision_recall.csv").query(
        "protocol == 'legacy_grouped' and cohort == 'Pooled' and population == 'all' "
        "and horizon == 3600 and spec in ['history', 'history_density']")
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True, layout="constrained")
    for i, spec in enumerate(("history", "history_density")):
        part = calibration[calibration.spec.eq(spec)].set_index("model").loc[ordering]
        y = [index + (i - .5) * .25 for index in range(len(ordering))]
        label = "History" if i == 0 else "History + density"
        color = "#25668a" if i == 0 else "#a85f32"
        axes[0].plot(part.mean_predicted - part.observed, y, "o", color=color, label=label)
        axes[1].plot(part.calibration_slope, y, "o", color=color, label=label)
    axes[0].axvline(0, color="0.5", linewidth=0.8)
    axes[0].set_xlabel("Mean predicted minus observed one-hour risk")
    axes[0].legend(frameon=False)
    axes[1].axvline(1, color="0.5", linewidth=0.8)
    axes[1].set_xlabel("One-hour calibration slope")
    axes[0].set_yticks(range(len(ordering)), ordering)
    fig.suptitle("Censoring-weighted calibration on patient-grouped folds")
    fig.savefig(folder / "expanded_calibration.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
