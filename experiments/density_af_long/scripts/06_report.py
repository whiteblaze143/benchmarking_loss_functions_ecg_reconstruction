"""Summarise synthetic calibration against SAP section 11E warning rules. Synthetic data only."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    sim = pd.read_csv(ROOT / "synthetic_simulation_reconciled.csv")
    wild = pd.read_csv(ROOT / "synthetic_wild_calibration_results.csv")
    sim["lt500_valid"] = sim["valid"] < 500
    informative = sim[~sim["lt500_valid"]]
    null = informative[informative["true_effect"] == 0]
    lines = [
        f"HC3 cells: {len(sim)}; attempted datasets: {int(sim['attempted'].sum())}; gate disagreements: {int(sim['gate_disagreements'].sum())}",
        f"cells below 500 gate-passing datasets (uninformative): {int(sim['lt500_valid'].sum())} -> "
        + ", ".join(f"n={r.n}/eff={r.true_effect}/set={r.setting}({r.valid})" for r in sim[sim['lt500_valid']].itertuples()),
        f"informative null cells: {len(null)}; rejection outside [0.025,0.075]: {int(((null['rejection']<.025)|(null['rejection']>.075)).sum())}",
        f"informative cells with coverage outside [0.925,0.975]: {int(((informative['coverage']<.925)|(informative['coverage']>.975)).sum())}",
        "wild bootstrap null calibration:",
        wild.to_string(index=False),
    ]
    out = "\n".join(lines)
    (ROOT / "synthetic_calibration_summary.txt").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
