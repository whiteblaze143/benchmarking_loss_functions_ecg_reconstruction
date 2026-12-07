"""Describe held-out predictions over observed AF burden and density support."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_matched import KEY, prepare, weight_outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    prediction = pd.read_parquet(out / "held_out_predictions.parquet")
    prediction = prediction.query("protocol == 'legacy_grouped' and population == 'all' "
                                  "and model in ['Cox', 'SurvivalPFN']")
    features = prepare()[KEY + ["burden", "density"]]
    wide = prediction.pivot(index=KEY + ["duration", "terminated"],
                            columns=["model", "spec"], values="risk_3600")
    wide.columns = ["_".join(column) for column in wide.columns]
    scored = weight_outcomes(wide.reset_index().merge(features, on=KEY, validate="one_to_one"), 3600)
    scored["burden_bin"] = pd.cut(scored.burden, [0, .1, .3, .6, 1], include_lowest=True)
    scored["density_bin"] = pd.cut(scored.density, [0, .25, .5, .75, .95, 1], include_lowest=True)
    rows = []
    for (burden, density), point in scored.groupby(["burden_bin", "density_bin"], observed=True):
        evaluable = point[point.weight.gt(0)]
        if evaluable.empty:
            continue
        for model in ("Cox", "SurvivalPFN"):
            base = evaluable[f"{model}_history"]
            with_density = evaluable[f"{model}_history_density"]
            rows.append(dict(model=model, burden_bin=str(burden), density_bin=str(density),
                             median_density=point.density.median(), episodes=len(point),
                             patients=point.patient.nunique(), evaluable=len(evaluable),
                             observed=np.average(evaluable.event, weights=evaluable.weight),
                             history=np.average(base, weights=evaluable.weight),
                             history_density=np.average(with_density, weights=evaluable.weight)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "density_burden_observed_support.csv", index=False)
    panels = frame.burden_bin.unique()
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 3.4), sharey=True, layout="constrained")
    for i, (ax, burden) in enumerate(zip(axes, panels)):
        panel = frame[(frame.burden_bin == burden) & frame.patients.ge(5)]
        for model, color in [("Cox", "#25668a"), ("SurvivalPFN", "#a85f32")]:
            part = panel[panel.model.eq(model)].sort_values("median_density")
            ax.plot(part.median_density, part.history_density - part.history, "o-", color=color, label=model)
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.set(title=f"Burden {burden}", xlabel="AF density")
        if i == 0:
            ax.set_ylabel("Change in predicted one-hour probability")
            ax.legend(frameon=False)
    fig.savefig(out / "density_burden_observed_support.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
