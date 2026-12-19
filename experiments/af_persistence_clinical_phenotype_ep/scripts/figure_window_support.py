"""Plot fixed-baseline episode and patient support by window length."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/fixed_baseline_eligibility.csv")
    data = data[(data.cohort == "ALL") & (data.coverage == "95pct")
                & (data.post_baseline_rule == "followup_600")].sort_values("baseline_hours")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    x = range(len(data))
    for axis, column, label, color in [(axes[0], "landmark_episodes", "Eligible episodes", "#225c80"),
                                       (axes[1], "landmark_patients", "Patients", "#a25727")]:
        axis.plot(list(x), data[column], marker="o", markersize=3.5, color=color)
        axis.set_xticks(list(x), data.baseline_hours, rotation=45)
        axis.set_xlabel("Baseline window (hours)")
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
        axis.tick_params(labelsize=8)
    fig.savefig(ROOT / "figures/fixed_baseline_window_support.pdf")
    fig.savefig(ROOT / "figures/fixed_baseline_window_support.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
