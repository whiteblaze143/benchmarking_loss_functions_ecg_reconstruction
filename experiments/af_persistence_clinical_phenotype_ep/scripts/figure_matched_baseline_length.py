"""Plot paired baseline-length comparisons on the common target population."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/matched_baseline_length_contrasts.csv")
    data = data[data.validation == "internal_patient_grouped_cv"].set_index(
        ["reference_hours", "comparison_hours", "arm", "metric"])
    pairs = [(24, 48), (24, 72), (48, 72)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True, layout="constrained")
    for ax, metric, xlabel in [(axes[0], "auroc", "Δ AUROC"), (axes[1], "brier", "Δ Brier score")]:
        ax.axvline(0, color="0.6", linestyle="--", linewidth=.8)
        for i, (ref, comp) in enumerate(pairs):
            for arm, offset, color in [("B13", .13, "#b87440"), ("B14", -.13, "#225c80")]:
                row = data.loc[(ref, comp, arm, metric)]
                y = 2-i+offset
                ax.plot([row.lower, row.upper], [y, y], color=color, linewidth=1)
                ax.plot([row.lower, row.upper], [y, y], "|", color=color, markersize=6)
                ax.plot(row.delta, y, "o", color=color, markersize=4)
        ax.set_xlabel(xlabel + " (longer − shorter)")
        ax.tick_params(labelsize=8)
    axes[0].set_yticks([2, 1, 0], [f"{b} h − {a} h" for a, b in pairs])
    axes[0].plot([], [], "o", color="#b87440", label="Without density")
    axes[0].plot([], [], "o", color="#225c80", label="With density")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2,
               frameon=False, fontsize=8)
    fig.savefig(ROOT / "figures/matched_baseline_length.pdf")
    fig.savefig(ROOT / "figures/matched_baseline_length.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
