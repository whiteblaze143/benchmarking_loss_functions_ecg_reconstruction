"""Plot persistence over observed histories and paired landmark sensitivity results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_matched import KEY, prepare
from score_pooled import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    root = parser.parse_args().artifact
    out = root / "combined"
    curve_dir = root / "core_curves"
    grid = pd.read_csv(curve_dir / "survival_curve_grid.csv").seconds.to_numpy()
    curves = pd.read_parquet(curve_dir / "survival_curves.parquet").query(
        "protocol == 'legacy_grouped' and spec == 'history_density'"
    ).merge(prepare()[KEY + ["density", "burden"]], on=KEY, validate="many_to_one")
    curves["burden_group"] = pd.cut(curves.burden, [0, .1, .3, 1], include_lowest=True)
    curves["density_group"] = np.where(curves.density < .75, "Density < 0.75", "Density ≥ 0.75")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), sharey=True, layout="constrained")
    for ax, (burden, panel) in zip(axes, curves.groupby("burden_group", observed=True)):
        for (model, density), group in panel.groupby(["model", "density_group"]):
            patients = group.patient.nunique()
            if patients < 5:
                continue
            color = "#25668a" if model == "Cox" else "#a85f32"
            style = "-" if density == "Density < 0.75" else "--"
            risk = np.stack(group.survival.tolist()).mean(axis=0)
            use = (grid >= 60) & (grid <= 7200)
            ax.plot(grid[use] / 60, risk[use], color=color, linestyle=style, linewidth=1.3,
                    label=f"{model}, {density}\n{len(group):,} episodes · {patients} patients")
        ax.set(title=f"Burden {burden}", xlabel="Minutes since AF onset", xscale="log", ylim=(0, 1))
        ax.legend(frameon=False, fontsize=6.5)
    axes[0].set_ylabel("Mean predicted AF persistence")
    fig.savefig(out / "predicted_persistence_by_burden_and_density.pdf")
    plt.close(fig)
    completed = [("core", "All episodes at onset"), ("landmark_360", "Still ongoing at 6 min"),
                 ("landmark_1800", "Still ongoing at 30 min"),
                 ("exclude-high-contributors", "Exclude 9 high contributors"),
                 ("one-episode-per-patient", "One episode per patient"),
                 ("multi-run", "Multiple prior episodes")]
    results = []
    for stage, display in completed:
        directory = root / stage
        saved = directory / "pooled_stratified_bootstrap.csv"
        if not saved.is_file():
            predicted = pd.read_parquet(directory / "held_out_predictions.parquet")
            eligible = predicted.model.isin(["Cox", "SurvivalPFN"])
            score(predicted[eligible]).to_csv(saved, index=False)
        frame = pd.read_csv(saved).query("model in ['Cox', 'SurvivalPFN'] and protocol == 'legacy_grouped'")
        results.append(frame.assign(analysis=display, stage=stage))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(out / "sensitivity_intervals.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    for ax, (metric, xlabel) in zip(axes, [("delta_auc", "AUROC change"), ("brier_improvement", "Brier improvement")]):
        for model, color, offset in [("Cox", "#25668a", -.12), ("SurvivalPFN", "#a85f32", .12)]:
            part = table[(table.model == model) & (table.metric == metric)]
            y = np.arange(len(part)) + offset
            ax.hlines(y, part.ci_low, part.ci_high, color=color)
            ax.plot(part.estimate, y, "o", color=color, label=model)
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.set_xlabel(xlabel)
    counts = table.drop_duplicates("analysis")
    axes[0].set_yticks(range(len(counts)), [
        f"{r.analysis} ({r.episodes:,} episodes, {r.patients} patients)" for r in counts.itertuples()])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.savefig(out / "sustained_af_and_clustering_sensitivities.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
