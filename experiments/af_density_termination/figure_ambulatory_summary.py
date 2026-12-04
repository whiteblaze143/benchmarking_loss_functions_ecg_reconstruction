"""Plot the change in one-hour prediction after adding AF density."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parent
patient_validation = pd.read_csv(root / "tables/patient_grouped_validation.csv")
pooled = patient_validation.query("cohort == 'Pooled' and model == 'history_density'")
cohort_validation = pd.read_csv(root / "tables/external_refit_bootstrap_one_hour.csv")
held_out = cohort_validation.query("metric == 'auc'").set_index("cohort")

columns = ["difference", "ci_lo", "ci_hi"]
pooled = pooled[["delta_auc", "delta_auc_lo", "delta_auc_hi"]].set_axis(columns, axis=1)
results = pd.concat([pooled, held_out.loc[["IRIDIA", "LTAFDB", "SHDB"], columns]])
estimate, low, high = results.to_numpy().T
labels = ["Held-out patients (pooled)", "IRIDIA-AF held out", "LTAFDB held out", "SHDB held out"]

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11})
fig, ax = plt.subplots(figsize=(7.0, 2.7), layout="constrained")
ax.axvline(0, color="#64748b", linestyle="--", linewidth=1)
ax.errorbar(estimate, range(len(labels)), xerr=[estimate - low, high - estimate],
            fmt="o", color="#075985", capsize=4)
ax.set(yticks=range(len(labels)), yticklabels=labels,
       xlabel="Change in one-hour AUC after adding AF density")
ax.invert_yaxis()
ax.margins(y=0.20)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.savefig(root / "figures/ambulatory_summary.pdf")
png = root / "figures/ambulatory_summary.png"
fig.savefig(png, dpi=300)
with Image.open(png) as raster:
    rgb = raster.convert("RGB")
rgb.save(png, dpi=(300, 300))
