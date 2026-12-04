"""Describe density by observed outcome at longer fixed episode durations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
landmarks = pd.read_parquet(root / "tables/landmark.parquet").query(
    "minutes == 30 and status == 'defined'")
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
support = []
for row, hours in enumerate((2, 6)):
    remaining = hours * 3600 - 1800
    for col, (exposure, group) in enumerate(landmarks.groupby("exposure")):
        ax = axes[row, col]
        ended = group.terminated & group.remaining.le(remaining)
        ongoing = group.remaining.gt(remaining)
        for label, selected, color, style in (
            ("Ended by cutoff", ended, "#9e452a", "-"),
            ("Ongoing beyond cutoff", ongoing, "#164767", "--"),
            ("Unknown at cutoff", ~(ended | ongoing), None, None),
        ):
            data = group[selected]
            support.append(dict(cutoff_hours_from_onset=hours, exposure=exposure, outcome=label,
                                episodes=len(data), patients=data.patient.nunique()))
            if color is None:
                continue
            x = np.r_[0, np.sort(data.density.clip(0, 1)), 1]
            y = np.r_[0, np.arange(1, len(data)+1) / len(data), 1]
            ax.step(x, y, where="post", color=color, ls=style, label=f"{label} (n={len(data)})")
        ax.set_title(f"{'Pre-onset' if col == 0 else 'Recent'} · {hours} h from onset")
        ax.legend(frameon=False, loc="upper left", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
fig.supxlabel("AF density")
fig.supylabel("Cumulative fraction")
fig.savefig(root / "figures/landmark_longer_horizons.png", dpi=300)
pd.DataFrame(support).to_csv(root / "tables/landmark_longer_horizons_support.csv", index=False)
