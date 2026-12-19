"""Plot paired rolling versus fixed performance by elapsed time."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    support = pd.read_csv(ROOT / "results/baseline_event_time_sensitivity.csv").set_index(["baseline_hours", "band"])
    contrasts = pd.read_csv(ROOT / "results/baseline_event_time_contrasts.csv")
    contrasts = contrasts[contrasts.comparison == "B16"].set_index(["baseline_hours", "band", "metric"])
    bands = [("first_6h", "First 6 h"), ("first_12h", "First 12 h"),
             ("first_24h", "First 24 h"), ("24_to_48h", "24–48 h"),
             ("beyond_48h", ">48 h")]
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 6.2), sharex="col", layout="constrained")
    for i, hours in enumerate((24, 48, 72)):
        labels = []
        for band, label in bands:
            row = support.loc[(hours, band)]
            labels.append(f"{label}  ({int(row.episodes)}/{int(row.patients)})")
        for j, metric in enumerate(("auroc", "brier")):
            ax = axes[i, j]
            ax.axvline(0, color="0.6", linestyle="--", linewidth=.8)
            for k, (band, _) in enumerate(bands):
                y = 4-k
                if support.loc[(hours, band), "status"] != "exploratory":
                    ax.text(0.02, y, "insufficient support", transform=ax.get_yaxis_transform(),
                            va="center", color="0.4", fontsize=7)
                    continue
                row = contrasts.loc[(hours, band, metric)]
                ax.plot([row.lower, row.upper], [y, y], color="#225c80", linewidth=1)
                ax.plot([row.lower, row.upper], [y, y], "|", color="#225c80", markersize=5)
                ax.plot(row.delta, y, "o", color="#225c80", markersize=3.5)
            ax.set_yticks(range(4, -1, -1), labels if j == 0 else [""]*5)
            ax.set_ylim(-.55, 4.55)
            ax.tick_params(labelsize=7)
        axes[i, 0].set_ylabel(f"{hours} h baseline", fontsize=8)
    axes[-1, 0].set_xlabel("Δ AUROC (rolling − fixed)")
    axes[-1, 1].set_xlabel("Δ Brier score (rolling − fixed)")
    fig.savefig(ROOT / "figures/baseline_event_time.pdf")
    fig.savefig(ROOT / "figures/baseline_event_time.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
