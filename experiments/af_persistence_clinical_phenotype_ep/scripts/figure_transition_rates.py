"""Plot observed cohort-specific rhythm transition rates."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/recurrent_transition_summary.csv").set_index(["cohort", "state"])
    cohorts = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, layout="constrained")
    for ax, state, label in [(axes[0], "nonAF", "AF entries / observed non-AF hour"),
                             (axes[1], "AF", "AF exits / observed AF hour")]:
        for y, cohort in enumerate(cohorts):
            row = data.loc[(cohort, state)]
            ax.errorbar(row.transitions_per_observed_hour, 3-y,
                        xerr=[[row.transitions_per_observed_hour-row.bootstrap_lower],
                              [row.bootstrap_upper-row.transitions_per_observed_hour]],
                        fmt="o", color="#225c80", capsize=3, markersize=4, linewidth=1.1)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks([3, 2, 1, 0], ["IRIDIA", "LTAFDB", "SHDB", "Zenodo"])
    fig.savefig(ROOT / "figures/recurrent_transition_rates.pdf")
    fig.savefig(ROOT / "figures/recurrent_transition_rates.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
