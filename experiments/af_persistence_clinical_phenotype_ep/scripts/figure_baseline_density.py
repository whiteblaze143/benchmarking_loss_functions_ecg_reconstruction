"""Plot matched fixed-baseline density increments."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

def main():
    data = pd.read_csv(ROOT / "results/fixed_baseline_contrasts.csv")
    labels = [(24, "internal_patient_grouped_cv", "24 h  •  internal CV"),
              (48, "internal_patient_grouped_cv", "48 h  •  internal CV"),
              (48, "LOCO", "48 h  •  held-out cohorts"),
              (72, "internal_patient_grouped_cv", "72 h  •  internal CV")]
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, layout="constrained")
    for ax, metric, xlabel in zip(axes, ("auroc", "brier"),
                                  ("Change in AUROC", "Change in Brier score")):
        ax.axvline(0, color="0.6", linewidth=0.8, linestyle="--")
        for y, (hours, validation, _) in enumerate(labels):
            row = data[(data.baseline_hours == hours) & (data.validation == validation)
                       & (data.comparison == "B14") & (data.metric == metric)].iloc[0]
            ax.errorbar(row.delta, 3-y, xerr=[[row.delta-row.lower], [row.upper-row.delta]],
                        fmt="s" if validation == "LOCO" else "o", color="#a25727",
                        capsize=3, markersize=4, linewidth=1.1)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="both", labelsize=8)
    axes[0].set_yticks([3, 2, 1, 0], [row[2] for row in labels])
    figure.savefig(ROOT / "figures/fixed_baseline_density_increment.pdf")
    figure.savefig(ROOT / "figures/fixed_baseline_density_increment.png", dpi=300)
    plt.close(figure)

if __name__ == "__main__":
    main()
