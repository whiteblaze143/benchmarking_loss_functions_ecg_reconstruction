"""Plot recording-level fixed-baseline eligibility cascades."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/fixed_baseline_eligibility.csv")
    data = data[(data.cohort == "ALL") & (data.coverage == "95pct")
                & (data.post_baseline_rule == "followup_600")].set_index("baseline_hours")
    fields = ["all_recordings", "elapsed_recordings", "coverage_recordings",
              "density_available_recordings", "post_baseline_recordings", "known_onset_recordings",
              "landmark_recordings", "resolved_outcome_recordings"]
    labels = ["All recordings", "Elapsed baseline", "≥95% rhythm coverage", "Density defined",
              "Follow-up >10 min", "Later known onset", "Later six-minute landmark", "Resolved later outcome"]
    fig, ax = plt.subplots(figsize=(7.1, 3.3), layout="constrained")
    positions = np.arange(len(fields))
    for offset, hours, color in [(-0.23, 24, "#225c80"), (0, 48, "#a25727"), (0.23, 72, "#658348")]:
        ax.barh(positions + offset, data.loc[hours, fields].astype(float), height=0.21, label=f"{hours} h", color=color)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Recordings")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.tick_params(labelsize=8)
    fig.savefig(ROOT / "figures/fixed_baseline_eligibility_cascade.pdf")
    fig.savefig(ROOT / "figures/fixed_baseline_eligibility_cascade.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
