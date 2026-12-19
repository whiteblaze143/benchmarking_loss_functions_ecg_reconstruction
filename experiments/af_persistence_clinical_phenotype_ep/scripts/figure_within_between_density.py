"""Plot corrected density coefficients and their within-between contrast."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    d = pd.read_csv(ROOT / "results/clustered_mundlak_replay.csv")
    d = d[(d.matched_window_hours == 48) & (d.unknown_fraction_limit == .05) &
          (d.penalty == .0001)].set_index("evaluated_window_hours")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for i, hours in enumerate((6, 48)):
        row = d.loc[hours]
        y = 1-i
        for field, offset, color in [("within", .1, "#225c80"), ("between", -.1, "#b87440")]:
            point = row[f"{field}_coefficient"]
            radius = 1.96*np.sqrt(row[f"clustered_var_{field}"])
            axes[0].plot([point-radius, point+radius], [y+offset]*2, color=color)
            axes[0].plot(point, y+offset, "o", color=color, markersize=4)
        axes[1].plot([row.bootstrap_lower, row.bootstrap_upper], [y]*2, color="#225c80")
        axes[1].plot(row.difference, y, "o", color="#225c80", markersize=4)
    for ax in axes:
        ax.axvline(0, color=".6", linestyle="--", linewidth=.8)
    axes[0].set_yticks([1, 0], ["6 h density", "48 h density"])
    axes[0].set_xlabel("Log hazard coefficient")
    axes[1].set_xlabel("Within − between coefficient")
    axes[0].plot([], [], "o", color="#225c80", label="Within patient")
    axes[0].plot([], [], "o", color="#b87440", label="Between patients")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(ROOT / "figures/within_between_density.pdf")
    fig.savefig(ROOT / "figures/within_between_density.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
