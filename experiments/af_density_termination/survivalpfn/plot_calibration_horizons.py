"""Plot held-out calibration and horizon-specific discrimination for the core models."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_matched import weight_outcomes

MODELS = {"Cox": "#25668a", "SurvivalPFN": "#a85f32"}
SPECS = {"history": ("History", "--"), "history_density": ("History + density", "-")}
PROTOCOLS = {"legacy_grouped": "Patient-grouped folds", "cohort_holdout": "Pooled cohort holdouts"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    predictions = pd.read_parquet(out / "held_out_predictions.parquet").query(
        "population == 'all' and model in @MODELS and spec in @SPECS"
    )
    scores = pd.read_csv(out / "benchmark_survival.csv").query(
        "cohort == 'Pooled' and population == 'all' and model in @MODELS and spec in @SPECS"
    )
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey="row", layout="constrained")
    for j, (protocol, title) in enumerate(PROTOCOLS.items()):
        calibration, horizon_ax = axes[:, j]
        calibration.plot([0, 1], [0, 1], color="0.6", linewidth=0.8)
        calibration.set(title=title, xlabel="Predicted one-hour termination",
                        ylabel="Observed one-hour termination (IPCW)", xlim=(0, 1), ylim=(0, 1))
        horizon_ax.set(xlabel="Minutes since AF onset", ylabel="Termination AUROC (IPCW)", xscale="log")
        for model, color in MODELS.items():
            for spec, (label, style) in SPECS.items():
                data = predictions[(predictions.protocol == protocol) & (predictions.model == model)
                                   & (predictions.spec == spec)]
                weighted = weight_outcomes(data, 3600).query("weight > 0").copy()
                weighted["bin"] = np.minimum((weighted.risk_3600 * 10).astype(int), 9)
                points = []
                for index, block in weighted.groupby("bin"):
                    point = dict(protocol=protocol, model=model, spec=spec, bin=index,
                                 episodes=len(block), patients=block.patient.nunique(),
                                 predicted=np.average(block.risk_3600, weights=block.weight),
                                 observed=np.average(block.event, weights=block.weight))
                    points.append(point)
                    rows.append(point)
                if points:
                    table = pd.DataFrame(points)
                    calibration.plot(table.predicted, table.observed, linestyle=style,
                                     color=color, label=f"{model}, {label}")
                    calibration.scatter(table.predicted, table.observed,
                                        s=8 + 1.3 * np.sqrt(table.episodes), color=color)
                series = scores[(scores.protocol == protocol) & (scores.model == model)
                                & (scores.spec == spec)].sort_values("horizon")
                horizon_ax.plot(series.horizon / 60, series.auc, linestyle=style, marker="o",
                                markersize=3, color=color)
        horizon_ax.set_xticks([6, 15, 30, 60, 120, 360], ["6", "15", "30", "60", "120", "360"])
    axes[0, 0].legend(frameon=False, fontsize=8)
    pd.DataFrame(rows).to_csv(out / "calibration_bins.csv", index=False)
    fig.savefig(out / "calibration_and_horizon_auc.pdf")
    fig.savefig(out / "calibration_and_horizon_auc.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
