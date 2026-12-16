"""Plot Zenodo density associations with matched medication adjustments."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/clinical_adjustment_cox.csv")
    rows = data[(data.cohort == "ZENODO") & (data.window_hours == 48) &
                (data.penalty == 0.05)].set_index(["analysis", "arm"])
    choices = [("rolling", "C7", "Rolling, all listings"),
               ("rolling", "C7_conservative", "Rolling, conservative"),
               ("fixed", "C7", "Fixed baseline, all listings"),
               ("fixed", "C7_conservative", "Fixed baseline, conservative")]
    fig, ax = plt.subplots(figsize=(7.1, 3.0), layout="constrained")
    for i, (analysis, arm, label) in enumerate(choices):
        row = rows.loc[(analysis, arm)]
        y = len(choices) - i - 1
        estimate = np.exp(row.log_hr)
        lower, upper = np.exp([row.log_hr - 1.96 * row.clustered_se,
                               row.log_hr + 1.96 * row.clustered_se])
        ax.errorbar(estimate, y - .12, xerr=[[estimate - lower], [upper - estimate]],
                    fmt="o", color="#225c80", capsize=3, markersize=4, linewidth=1)
        ax.plot(np.exp(row.matched_reference_log_hr), y + .12, "D", color="#ba7540", markersize=4)
        ax.text(1.055, y, f"{int(row.episodes)} / {int(row.patients)}", va="center", fontsize=8)
    ax.axvline(1, color="0.6", linewidth=.8, linestyle="--")
    ax.set_yticks(range(3, -1, -1), [choice[2] for choice in choices])
    ax.set_xlabel("Termination hazard ratio per 0.1 higher AF density")
    ax.set_xlim(.63, 1.26)
    ax.text(1.055, 3.65, "Episodes / patients", fontsize=8)
    ax.plot([], [], "o", color="#225c80", label="Adjusted, diagnostic 95% interval")
    ax.plot([], [], "D", color="#ba7540", label="Matched density + burden reference")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=1, frameon=False, fontsize=8)
    fig.savefig(ROOT / "figures/clinical_adjustment_zenodo.pdf")
    fig.savefig(ROOT / "figures/clinical_adjustment_zenodo.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
