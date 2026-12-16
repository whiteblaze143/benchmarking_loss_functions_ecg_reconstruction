"""Compare fixed and rolling history models on the same target episodes."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/matched_baseline_rolling_contrasts.csv")
    data = data[(data.comparison_population == "fixed_vs_rolling") &
                (data.reference == "B03") & (data.comparison == "B16")]
    data = data.set_index(["baseline_hours", "validation", "metric"])
    choices = [(24, "internal_patient_grouped_cv", "24 h, internal  (150 / 24)"),
               (48, "internal_patient_grouped_cv", "48 h, internal  (124 / 25)"),
               (48, "LOCO", "48 h, held-out cohort  (124 / 25)"),
               (72, "internal_patient_grouped_cv", "72 h, internal  (90 / 20)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True, layout="constrained")
    for ax, metric, title in [(axes[0], "auroc", "Δ AUROC"), (axes[1], "brier", "Δ Brier score")]:
        ax.axvline(0, color="0.6", linestyle="--", linewidth=.8)
        for i, (hours, validation, _) in enumerate(choices):
            row = data.loc[(hours, validation, metric)]
            y = len(choices) - i - 1
            ax.plot([row.lower, row.upper], [y, y], color="#225c80", linewidth=1.2)
            ax.plot([row.lower, row.upper], [y, y], "|", color="#225c80", markersize=6)
            ax.plot(row.delta, y, "o", color="#225c80", markersize=4)
        ax.set_xlabel(title + " (rolling − fixed)")
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(range(3, -1, -1), [c[2] for c in choices])
    fig.savefig(ROOT / "figures/matched_baseline_rolling.pdf")
    fig.savefig(ROOT / "figures/matched_baseline_rolling.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
