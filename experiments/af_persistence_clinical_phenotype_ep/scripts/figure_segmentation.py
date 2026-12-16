"""Plot reconstructed AF period counts and occupancy across gap thresholds."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

def main():
    data = pd.read_csv(ROOT / "results/af_segmentation_periods.csv")
    grouped = data.groupby("threshold_sec")[["periods", "measured_af_sec", "interruption_sec"]].sum()
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    positions = range(len(grouped))
    axes[0].plot(positions, grouped.periods, color="#225c80", marker="o", markersize=4)
    axes[0].set_ylabel("Observed AF periods")
    axes[1].plot(positions, grouped.measured_af_sec / 3600, color="#225c80",
                 marker="o", markersize=4, label="Measured AF")
    axes[1].plot(positions, (grouped.measured_af_sec + grouped.interruption_sec) / 3600,
                 color="#a25727", marker="s", markersize=4, linestyle="--", label="Merged period time")
    axes[1].set_ylabel("Total time (hours)")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    for axis in axes:
        axis.set_xlabel("Interruption threshold (seconds)")
        axis.set_xticks(list(positions), grouped.index)
        axis.tick_params(axis="both", labelsize=8)
    figure.savefig(ROOT / "figures/af_segmentation_occupancy.pdf")
    figure.savefig(ROOT / "figures/af_segmentation_occupancy.png", dpi=300)
    plt.close(figure)

if __name__ == "__main__":
    main()
