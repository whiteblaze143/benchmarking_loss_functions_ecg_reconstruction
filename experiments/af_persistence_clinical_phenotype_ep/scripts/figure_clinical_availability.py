"""Show patient-level clinical field availability in landmark cohorts."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})


def main():
    data = pd.read_csv(ROOT / "results/clinical_eligibility_cascade.csv")
    data = data[data.stage == "six_minute_landmark"].set_index("cohort")
    cohorts = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]
    fields = ["age_available", "sex_available", "bmi_available", "hf_available"]
    counts = data.loc[cohorts, fields].to_numpy(dtype=int)
    patients = data.loc[cohorts, "patients"].to_numpy(dtype=int)
    assert np.all((counts >= 0) & (counts <= patients[:, None]))
    fig, ax = plt.subplots(figsize=(7.1, 3.0), layout="constrained")
    im = ax.imshow(counts / patients[:, None], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(cohorts)):
        for j in range(len(fields)):
            ax.text(j, i, f"{counts[i, j]}/{patients[i]}", ha="center", va="center",
                    color="white" if counts[i, j] / patients[i] > .58 else "black", fontsize=9)
    ax.set_yticks(range(4), ["IRIDIA", "LTAFDB", "SHDB", "Zenodo"])
    ax.set_xticks(range(4), ["Age", "Sex", "BMI", "Heart failure"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, label="Fraction with recorded field", ticks=[0, .25, .5, .75, 1])
    fig.savefig(ROOT / "figures/clinical_metadata_availability.pdf")
    fig.savefig(ROOT / "figures/clinical_metadata_availability.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
