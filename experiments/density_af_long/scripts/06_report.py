"""Summarise synthetic calibration against SAP section 11E warning rules. Synthetic data only."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    sim = pd.read_csv(ROOT / "synthetic_simulation_reconciled.csv")
    collinear = pd.read_csv(ROOT / "SYNTHETIC_CALIBRATION_COLLINEAR_COMBINED.csv")
    wild = pd.read_csv(ROOT / "synthetic_wild_topup_results.csv")
    sim["lt500_valid"] = sim["valid"] < 500
    informative = sim[~sim["lt500_valid"]]
    null = informative[informative["true_effect"] == 0]
    under_supported = ", ".join(
        f"n={r.n}/eff={r.true_effect}/set={r.setting}({r.valid})"
        for r in sim[sim["lt500_valid"]].itertuples()) or "none"
    lines = [
        f"Prespecified HC3 run: {len(sim)} cells; {int(sim['attempted'].sum())} attempted datasets; gate disagreements: {int(sim['gate_disagreements'].sum())}",
        f"prespecified cells below 500 gate-passing datasets (uninformative): {int(sim['lt500_valid'].sum())} -> "
        + under_supported,
        f"informative null cells: {len(null)}; rejection outside [0.025,0.075]: {int(((null['rejection']<.025)|(null['rejection']>.075)).sum())}",
        f"informative cells with coverage outside [0.925,0.975]: {int(((informative['coverage']<.925)|(informative['coverage']>.975)).sum())}",
        "Supplementary HC3 top-up (not counted toward SAP 11E pending a dated amendment):",
        f"cells: {len(collinear)}; additional attempts: {int(collinear['topup_attempted'].sum())}; cells reaching 500 when added to the original: {int((collinear['combined_valid'] >= 500).sum())}; gate disagreements: {int(collinear['gate_disagreements'].sum())}",
        f"supplementary combined coverage range: {collinear['coverage'].min():.3f}–{collinear['coverage'].max():.3f}; null rejection range: {collinear.loc[collinear['true_effect']==0, 'rejection'].min():.3f}–{collinear.loc[collinear['true_effect']==0, 'rejection'].max():.3f}",
        "wild-bootstrap calibration (original, top-up and combined rows):",
        wild.to_string(index=False),
    ]
    out = "\n".join(lines)
    (ROOT / "synthetic_calibration_summary.txt").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
