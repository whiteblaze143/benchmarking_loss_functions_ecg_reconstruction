"""Plot calibration in supported probability bins."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/calibration_bins_48h.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), sharex=True, sharey=True, layout="constrained")
    for ax, arm, label in zip(axes, ["B03", "B14", "B16"],
                              ["Fixed burden + density", "Fixed history + density", "Rolling burden + density"]):
        ax.plot([0, 1], [0, 1], "--", color="0.65", linewidth=.8)
        for row in data[(data.arm == arm) & (data.status == "exploratory")].itertuples():
            ax.plot([row.mean_pred, row.mean_pred], [row.lower, row.upper], color="#225c80", linewidth=1)
            ax.plot(row.mean_pred, row.mean_obs, "o", color="#225c80", markersize=4)
            ax.annotate(str(row.patients), (row.mean_pred, row.mean_obs), xytext=(4, 4),
                        textcoords="offset points", fontsize=7)
        ax.set_xlim(-.04, 1.04)
        ax.set_ylim(-.04, 1.04)
        ax.set_xticks([0, .5, 1])
        ax.set_yticks([0, .5, 1])
        ax.set_xlabel("Predicted probability")
        ax.text(.5, 1.04, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Observed probability")
    fig.savefig(ROOT / "figures/calibration_48h.pdf")
    fig.savefig(ROOT / "figures/calibration_48h.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
