"""Summarize synthetic atrial-frequency detection and large errors."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/atrial_frequency_simulation.csv")
    data["absent"] = data.scenario.str.startswith("absent_")
    totals = data.groupby(["method", "absent"])[["trials", "accepted", "accepted_bad"]].sum()
    methods = [("median_template", "Median QRST"), ("adaptive_template", "Adaptive QRST"),
               ("tq_lomb", "T–Q Lomb–Scargle")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True, layout="constrained")
    for y, (method, label) in enumerate(methods[::-1]):
        present, absent = totals.loc[(method, False)], totals.loc[(method, True)]
        good = present.accepted - present.accepted_bad
        axes[0].barh(y, 100 * good / present.trials, color="#225c80")
        axes[0].barh(y, 100 * present.accepted_bad / present.trials,
                     left=100 * good / present.trials, color="#c77c45")
        axes[0].text(100 * present.accepted / present.trials + 1, y,
                     f"{int(present.accepted)}/{int(present.trials)}", va="center", fontsize=8)
        axes[1].barh(y, 100 * absent.accepted / absent.trials, color="#a75450")
        axes[1].text(100 * absent.accepted / absent.trials + 1, y,
                     f"{int(absent.accepted)}/{int(absent.trials)}", va="center", fontsize=8)
    axes[0].set_yticks(range(3), [label for _, label in methods[::-1]])
    axes[0].set_xlabel("Accepted with atrial signal (%)")
    axes[1].set_xlabel("Accepted without atrial signal (%)")
    axes[0].set_xlim(0, 95)
    axes[1].set_xlim(0, 35)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#225c80", label="Error ≤0.5 Hz"),
                        Patch(color="#c77c45", label="Error >0.5 Hz")],
               loc="outside upper center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(ROOT / "figures/atrial_frequency_synthetic_reliability.pdf")
    fig.savefig(ROOT / "figures/atrial_frequency_synthetic_reliability.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
