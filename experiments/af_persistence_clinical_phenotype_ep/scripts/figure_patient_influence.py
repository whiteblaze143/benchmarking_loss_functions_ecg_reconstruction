"""Display aggregate sensitivity to patient weighting and contribution."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/patient_influence_prediction.csv")
    data = data[data.arm == "A5_plus_long_density"].set_index(["window", "exclusion", "aggregation"])
    choices = [("all", "episode_pooled", "Pooled episodes"),
               ("all", "patient_balanced", "Patient-balanced"),
               ("top_3", "episode_pooled", "Pooled, top 3 removed")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True, layout="constrained")
    for ax, window, xlabel in zip(axes, ["24h_100pct", "48h_95pct"],
                                   ["24 h strict coverage: Δ AUROC", "48 h ≥95% coverage: Δ AUROC"]):
        ax.axvline(0, color="0.6", linestyle="--", linewidth=.8)
        for i, (excluded, aggregation, _) in enumerate(choices):
            row = data.loc[(window, excluded, aggregation)]
            y = 2 - i
            ax.plot(row.delta_vs_locked_A5, y, "o", color="#225c80", markersize=5)
            ax.annotate(f"{int(row.episodes)}/{int(row.patients)}", (row.delta_vs_locked_A5, y),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_xlim(-.18, .17)
        ax.set_xlabel(xlabel)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks([2, 1, 0], [c[2] for c in choices])
    fig.savefig(ROOT / "figures/patient_influence_prediction.pdf")
    fig.savefig(ROOT / "figures/patient_influence_prediction.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
