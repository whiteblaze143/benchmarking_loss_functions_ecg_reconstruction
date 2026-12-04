"""Plot paired AF durations for windows with at least six hours of AF."""
from pathlib import Path

import matplotlib.pyplot as plt
import csv
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
with (root / "source_data/F08_window_level_exposure_vs_maxrun.csv").open() as source:
    windows = list(csv.DictReader(source))
daily = np.array([float(row["sum_af_sec"]) for row in windows]) / 3600
longest = np.array([float(row["max_run_sec"]) for row in windows]) / 3600
eligible = daily >= 6
discordant = eligible & (longest < 6)
assert (len(windows), eligible.sum(), discordant.sum()) == (383, 142, 25)

plt.rcParams.update({"font.family": "Clear Sans", "font.size": 10, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.4, 4.5))
fig.subplots_adjust(left=.13, bottom=.16, right=.96, top=.79)
fig.text(.13, .91, "Total AF time and longest episode", family="STIXGeneral",
         fontsize=21, fontweight="bold", color="#182d3a")
fig.text(.13, .845, "142 Holter windows with at least 6 hours of atrial fibrillation",
         fontsize=11, color="#405863")
ax.axhspan(0, 6, color="#f9eee6")
ax.plot([6, 24], [6, 24], color="#8e9ca2", lw=1, linestyle="--")
ax.axhline(6, color="#b5653a", lw=1)
concordant = eligible & ~discordant
ax.scatter(daily[concordant], longest[concordant], s=25, facecolors="none",
           edgecolors="#145b69", alpha=.65)
ax.scatter(daily[discordant], longest[discordant], s=28, color="#9e3c18",
           marker="D", alpha=.8)
ax.text(21.2, 22.2, "Total = longest", ha="right", color="#556a73")
ax.text(6.4, 21.5, "25 of 142 (17.6%)", ha="left", weight="bold", color="#87320f")
ax.text(6.4, 20, "Longest episode under 6 h", ha="left", color="#87320f")
ax.set(xlim=(5.7, 24.4), ylim=(0, 24.4), xticks=[6, 12, 18, 24],
       yticks=[0, 6, 12, 18, 24], xlabel="Total AF time in the window (h)",
       ylabel="Longest annotated AF episode (h)")
ax.spines[["top", "right"]].set_visible(False)
out = root / "hrs/HRS_2027_Six_Hour_Windows_Review"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"), dpi=300, pil_kwargs={"dpi": (300, 300)})
with Image.open(out.with_suffix(".png")) as png:
    rgb = png.convert("RGB")
rgb.save(out.with_suffix(".png"), dpi=(300, 300))
