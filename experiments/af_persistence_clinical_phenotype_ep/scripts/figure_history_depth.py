"""Plot the comparison of prior outcomes against history-depth controls."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

def main():
    data = pd.read_csv(ROOT / "results/history_depth_contrasts.csv")
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, layout="constrained")
    rows = [("M03_RegDiscreteLogit", "LOCO", "M03  •  held-out cohorts"),
            ("M17_LogisticHazard", "LOCO", "M17  •  held-out cohorts"),
            ("M03_RegDiscreteLogit", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL", "M03  •  internal CV"),
            ("M17_LogisticHazard", "INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL", "M17  •  internal CV")]
    for ax, metric, xlabel in zip(axes, ("auroc", "brier"),
                                  ("Change in AUROC", "Change in Brier score")):
        ax.axvline(0, color="0.6", linewidth=0.8, linestyle="--")
        for y, (model, validation, _) in enumerate(rows):
            row = data[(data.model == model) & (data.validation == validation) & (data.metric == metric)].iloc[0]
            ax.errorbar(row.delta, 3-y, xerr=[[row.delta-row.lower], [row.upper-row.delta]],
                        fmt="o" if model.startswith("M03") else "s", color="#225c80",
                        capsize=3, markersize=4, linewidth=1.1)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="both", labelsize=8)
    refit = pd.read_csv(ROOT / "results/history_depth_refit_bootstrap.csv").iloc[0]
    axes[0].plot([refit.lower, refit.upper], [3.18, 3.18], color="#b87440", linewidth=1.3)
    axes[0].plot(refit.difference, 3.18, "o", color="#b87440", markersize=4)
    refit_m17 = pd.read_csv(ROOT / "results/history_depth_refit_bootstrap_m17.csv").iloc[0]
    axes[0].plot([refit_m17.lower, refit_m17.upper], [2.18, 2.18], color="#b87440", linewidth=1.3)
    axes[0].plot(refit_m17.difference, 2.18, "s", color="#b87440", markersize=4)
    axes[0].plot([], [], "o-", color="#225c80", label="Fixed predictions")
    axes[0].plot([], [], "o-", color="#b87440", label="Patient refit (AUROC)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2,
                  frameon=False, fontsize=8)
    axes[0].set_yticks([3, 2, 1, 0], [row[2] for row in rows])
    figure.savefig(ROOT / "figures/history_depth_contrast.pdf")
    figure.savefig(ROOT / "figures/history_depth_contrast.png", dpi=300)
    plt.close(figure)

if __name__ == "__main__":
    main()
