"""Plot exploratory associations by documented rhythm-control listing."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    d = pd.read_csv(ROOT / "results/medication_sensitivity_cox.csv")
    d = d[(d.cohort == "ZENODO") & (d.window_hours == 48)].set_index(["analysis", "subgroup"])
    groups = [("all", "All"), ("rhythm_listed", "Rhythm-control listed"),
              ("rhythm_not_documented", "No listing documented")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, layout="constrained")
    for ax, analysis in zip(axes, ["rolling", "fixed"]):
        ax.axvline(1, color="0.6", linestyle="--", linewidth=.8)
        for i, (group, _) in enumerate(groups):
            row = d.loc[(analysis, group)]
            y = 2-i
            if row.status == "exploratory":
                point = np.exp(row.log_hr)
                lo, hi = np.exp([row.log_hr-1.96*row.clustered_se, row.log_hr+1.96*row.clustered_se])
                ax.plot([lo, hi], [y, y], color="#225c80", linewidth=1)
                ax.plot(point, y, "o", color="#225c80", markersize=4)
            else:
                ax.text(.54, y, "not estimated", va="center", fontsize=8, color="0.4")
            ax.text(1.13, y, f"{row.episodes}/{row.patients}", va="center", fontsize=8)
        ax.set_xlim(.52, 1.37)
        ax.set_xlabel(f"{analysis.capitalize()}: hazard ratio")
    axes[0].set_yticks([2, 1, 0], [g[1] for g in groups])
    fig.savefig(ROOT / "figures/medication_stratified_associations.pdf")
    fig.savefig(ROOT / "figures/medication_stratified_associations.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
