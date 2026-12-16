"""Plot documented medication classes in Zenodo analysis populations."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT / "results/medication_listing_support.csv")
    data = data[data.cohort == "ZENODO"].set_index(["population", "feature"])
    classes = [("class_i_iii", "Class I/III antiarrhythmic"), ("beta_blocker", "Beta-blocker"),
               ("non_dhp_ccb", "Non-DHP calcium blocker"), ("anticoagulant", "Anticoagulant")]
    populations = [("all_source", "Full cohort", "#225c80"),
                   ("rolling_48h", "Rolling 48 h", "#a25727"),
                   ("fixed_48h", "Fixed 48 h", "#658348")]
    fig, ax = plt.subplots(figsize=(7.1, 3.0), layout="constrained")
    x = np.arange(len(classes))
    for offset, (population, label, color) in zip((-0.23, 0, 0.23), populations):
        counts = [data.loc[(population, feature), "listed_patients"] for feature, _ in classes]
        denominator = data.loc[(population, classes[0][0]), "patients"]
        ax.barh(x + offset, counts, height=0.21, label=f"{label} (n={denominator})", color=color)
    ax.set_yticks(x, [label for _, label in classes])
    ax.invert_yaxis()
    ax.set_xlabel("Patients with documented listing")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    ax.tick_params(labelsize=8)
    fig.savefig(ROOT / "figures/zenodo_medication_listings.pdf")
    fig.savefig(ROOT / "figures/zenodo_medication_listings.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
