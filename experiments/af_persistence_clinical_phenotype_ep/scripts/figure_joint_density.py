"""Plot jointly adjusted density coefficients and the paired 48-hour contrast."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/joint_density_clustered.csv")
    contrast = pd.read_csv(ROOT / "results/joint_density_difference.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
    for i, hours in enumerate((12, 24, 48, 72)):
        group = data[data.long_window_hours == hours]
        for window, offset, color in [(6, .12, "#225c80"), (hours, -.12, "#b87440")]:
            row = group[group.density_window_hours == window].iloc[0]
            y = 3-i+offset
            axes[0].plot([row.lower, row.upper], [y, y], color=color)
            axes[0].plot(row.hazard_ratio, y, "o", color=color, markersize=4)
        row = group.iloc[0]
        axes[0].text(1.22, 3-i, f"{int(row.episodes)}/{int(row.patients)}", va="center", fontsize=8)
    axes[0].axvline(1, color=".6", linestyle="--", linewidth=.8)
    axes[0].set_yticks(range(3, -1, -1), ["12 h", "24 h", "48 h", "72 h"])
    axes[0].set_xlabel("Joint-model hazard ratio")
    axes[0].plot([], [], "o", color="#225c80", label="6 h density")
    axes[0].plot([], [], "o", color="#b87440", label="Long-window density")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.01))
    axes[1].axvline(0, color=".6", linestyle="--", linewidth=.8)
    axes[1].plot([contrast.bootstrap_lower, contrast.bootstrap_upper], [0, 0], color="#225c80")
    axes[1].plot(contrast.difference, 0, "o", color="#225c80", markersize=4)
    axes[1].set_yticks([0], ["48 h − 6 h"])
    axes[1].set_ylim(-1, 1)
    axes[1].set_xlabel("Paired log-HR difference")
    fig.savefig(ROOT / "figures/joint_density_associations.pdf")
    fig.savefig(ROOT / "figures/joint_density_associations.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
