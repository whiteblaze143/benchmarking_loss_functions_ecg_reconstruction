"""Plot descriptive landmark-specific observed and fitted termination."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    d = pd.read_csv(ROOT / "results/landmark_frailty_sensitivity.csv")
    d = d[(d.cohort == "ALL") & (d['mode'] == "selected_entry")].sort_values("landmark_minutes")
    uncertainty = pd.read_csv(ROOT / "results/landmark_km_patient_bootstrap.csv").sort_values("landmark_minutes")
    np.testing.assert_allclose(d.observed_km_termination_1h, uncertainty.observed, atol=1e-12)
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.1, 3.1), layout="constrained")
    ax.errorbar(x-.09, uncertainty.observed, yerr=[uncertainty.observed-uncertainty.lower,
                uncertainty.upper-uncertainty.observed], fmt="o", capsize=2, color="#225c80",
                label="Observed Kaplan–Meier")
    ax.plot(x+.09, d.single_entry_marginal_termination_1h, "s", color="#b87440", label="Selected-entry frailty fit")
    ax.set_xticks(x, [f"{int(r.landmark_minutes)}\n{int(r.episodes)}/{int(r.patients)}" for r in d.itertuples()])
    ax.set_xlabel("Episode duration at landmark (minutes)\nEpisodes / patients")
    ax.set_ylabel("Termination in next hour")
    ax.set_ylim(0, .8)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig(ROOT / "figures/duration_dependence_landmarks.pdf")
    fig.savefig(ROOT / "figures/duration_dependence_landmarks.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
