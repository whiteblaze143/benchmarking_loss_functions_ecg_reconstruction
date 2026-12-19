"""Plot density saturation and concentration by strict-coverage window."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/density_saturation_support.csv").dropna(subset=["density_equal_1"])
    x = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), sharex=True, sharey=True, layout="constrained")
    axes[0].plot(x, 100*data.density_at_least_095, "o", color="#225c80", label="Density ≥0.95")
    axes[0].plot(x, 100*data.density_equal_1, "s", color="#b87440", label="Density = 1")
    axes[1].plot(x, 100*data.top_one_episode_share, "o", color="#225c80", label="Top patient")
    axes[1].plot(x, 100*data.top_three_episode_share, "s", color="#b87440", label="Top 3 patients")
    for ax in axes:
        ax.set_xticks(x, [f"{int(r.window_hours)}\n{int(r.episodes)}/{int(r.patients)}" for r in data.itertuples()])
        ax.set_ylim(0, 75)
        ax.set_xlabel("Window (hours)\nEpisodes / patients")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Share of episodes (%)")
    fig.savefig(ROOT / "figures/density_saturation_support.pdf")
    fig.savefig(ROOT / "figures/density_saturation_support.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
