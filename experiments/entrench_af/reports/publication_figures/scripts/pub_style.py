"""Shared publication styling, color palette, typography, and multi-format export for ENTRENCH-AF."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from PIL import Image

PUB_ROOT = Path(__file__).resolve().parents[1]
ENTRENCH_ROOT = PUB_ROOT.parents[1]
REPO_ROOT = ENTRENCH_ROOT.parents[1]
RUN_ID = "run_20261128T042010Z_cc84d8b0"
RUN_DIR = ENTRENCH_ROOT / "results" / RUN_ID
MAIN_SCRIPT_DIR = ENTRENCH_ROOT / "scripts"
SOURCE_DATA_DIR = PUB_ROOT / "source_data"
CAPTIONS_DIR = PUB_ROOT / "captions"
QC_DIR = PUB_ROOT / "quality_control"
SCRIPTS_DIR = PUB_ROOT / "scripts"
MPLSTYLE_PATH = PUB_ROOT / "publication_style.mplstyle"

MM_TO_INCH = 1.0 / 25.4

# Section 3 mandatory color system (strictly consistent across entire library)
COLOR_NATIVE = "#244B74"      # Harmonized annotation-defined episodes (dark blue)
COLOR_RECON = "#C84C32"       # Daily-burden reconstructions (vermilion)
COLOR_SPITALER = "#444444"    # Published Spitaler reference (charcoal, dashed)
COLOR_IRIDIA = "#0072B2"      # IRIDIA-AF (blue)
COLOR_SHDB = "#009E73"        # SHDB-AF (green)
COLOR_LTAFDB = "#D55E00"      # LTAFDB (orange)
COLOR_UNKNOWN = "#BDBDBD"     # Unknown rhythm (light gray)
COLOR_POOLED = "#1D242B"      # Pooled cohort (near-black charcoal)
COLOR_NSR = "#DCE8F2"         # Confirmed normal sinus / non-AF known rhythm fill
COLOR_OAT = "#8C6BB1"         # Organized atrial tachyarrhythmia (subtle muted purple)
COLOR_VENT = "#7F7F7F"        # Ventricular rhythm (neutral slate)
COLOR_ACCENT = "#333333"

COHORT_COLORS = {
    "IRIDIA": COLOR_IRIDIA,
    "IRIDIA-AF": COLOR_IRIDIA,
    "SHDB": COLOR_SHDB,
    "SHDB-AF": COLOR_SHDB,
    "SHDB_PAF": COLOR_SHDB,
    "LTAFDB": COLOR_LTAFDB,
    "POOLED": COLOR_POOLED,
    "SPITALER": COLOR_SPITALER,
}

COHORT_LABELS = {
    "IRIDIA": "IRIDIA-AF",
    "IRIDIA-AF": "IRIDIA-AF",
    "SHDB": "SHDB-AF",
    "SHDB-AF": "SHDB-AF",
    "LTAFDB": "LTAFDB",
    "POOLED": "Pooled Holter",
}

COHORT_LINESTYLES = {
    "IRIDIA": "-",
    "SHDB": "--",
    "LTAFDB": "-.",
    "POOLED": "-",
}

COHORT_MARKERS = {
    "IRIDIA": "o",
    "SHDB": "s",
    "LTAFDB": "^",
    "POOLED": "D",
}


def init_pub_style() -> None:
    """Register metric-compatible Liberation/Arial/Helvetica TTF/OTF fonts and apply publication style."""
    font_candidates = [
        "/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf",
        "/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf",
        "/usr/share/fonts/truetype/croscore/Arimo-Italic.ttf",
        "/usr/share/fonts/truetype/croscore/Arimo-BoldItalic.ttf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-Italic.otf",
        "/usr/share/fonts/opentype/urw-base35/NimbusSans-BoldItalic.otf",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                fm.fontManager.addfont(fp)
            except Exception:
                pass
    plt.style.use(str(MPLSTYLE_PATH))


def mm_size(width_mm: float, height_mm: float) -> Tuple[float, float]:
    return (float(width_mm) * MM_TO_INCH, float(height_mm) * MM_TO_INCH)


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x: float = -0.12,
    y: float = 1.06,
    fontsize: float = 12.0,
) -> None:
    """Place bold panel identifier cleanly outside the upper-left plotting area."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color="#111111",
        va="bottom",
        ha="left",
    )


def format_duration_tick(sec: float, _pos: Any = None) -> str:
    if sec <= 0:
        return "0"
    if sec < 60:
        if abs(sec - round(sec)) < 1e-6:
            return f"{int(round(sec))} s"
        return f"{sec:.0f} s"
    if sec < 3600:
        m = sec / 60.0
        if abs(m - round(m)) < 1e-6:
            return f"{int(round(m))} m"
        return f"{m:.1f} m"
    if sec < 86400 or abs(sec - 86400.0) < 1e-6:
        h = sec / 3600.0
        if abs(h - round(h)) < 1e-6:
            return f"{int(round(h))} h"
        return f"{h:.1f} h"
    d = sec / 86400.0
    if abs(d - round(d)) < 1e-6:
        return f"{int(round(d))} d"
    return f"{d:.1f} d"


def apply_log_duration_axis(
    ax: plt.Axes,
    ticks_sec: Sequence[float] = (30, 60, 300, 1800, 3600, 21600, 43200, 86400),
    xlim: Optional[Tuple[float, float]] = None,
) -> None:
    ax.set_xscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xticks(list(ticks_sec))
    ax.xaxis.set_major_formatter(FuncFormatter(format_duration_tick))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda _x, _p: ""))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def get_git_hash() -> str:
    ptr = RUN_DIR / "stage0" / "stage0_summary.json"
    if ptr.exists():
        import json
        d = json.loads(ptr.read_text(encoding="utf-8"))
        if "git_hash" in d:
            return str(d["git_hash"])
    return "cc84d8b0"


_MANIFEST_ROWS: List[Dict[str, Any]] = []


def clear_manifest_buffer() -> None:
    _MANIFEST_ROWS.clear()


def get_manifest_buffer() -> List[Dict[str, Any]]:
    return list(_MANIFEST_ROWS)


def save_pub_figure(
    fig: plt.Figure,
    category: str,
    stem: str,
    caption_text: str,
    source_data_paths: Sequence[Path],
    plotting_script: str,
    population: str,
    width_mm: float,
    height_mm: float,
    dpi: int = 600,
    tight_pad: float = 0.35,
) -> Dict[str, Any]:
    """
    Export figure to Vector PDF, Editable SVG, 600-DPI PNG, and 600-DPI TIFF,
    write standalone caption, and append manifest record.
    """
    out_dir = PUB_ROOT / category
    out_dir.mkdir(parents=True, exist_ok=True)
    CAPTIONS_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"
    tif_path = out_dir / f"{stem}.tiff"
    cap_path = CAPTIONS_DIR / f"{stem}_caption.md"

    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.04)

    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))

    plt.close(fig)

    cap_path.write_text(caption_text.strip() + "\n", encoding="utf-8")

    # Compute source checksums
    src_strs = []
    src_hashes = []
    for sp in source_data_paths:
        sp = Path(sp)
        try:
            rel = str(sp.relative_to(ENTRENCH_ROOT))
        except ValueError:
            rel = str(sp)
        src_strs.append(rel)
        if sp.exists() and sp.is_file():
            src_hashes.append(sha256_file(sp)[:16])
        else:
            src_hashes.append("missing")

    row = {
        "figure_id": stem,
        "category": category,
        "output_pdf": str(pdf_path.relative_to(PUB_ROOT)),
        "output_svg": str(svg_path.relative_to(PUB_ROOT)),
        "output_png": str(png_path.relative_to(PUB_ROOT)),
        "output_tiff": str(tif_path.relative_to(PUB_ROOT)),
        "source_data_paths": ";".join(src_strs),
        "source_data_sha256_prefix16": ";".join(src_hashes),
        "run_id": RUN_ID,
        "code_version": get_git_hash(),
        "plotting_script": plotting_script,
        "analytical_population": population,
        "dimensions_mm": f"{width_mm:.0f} x {height_mm:.0f}",
        "resolution_dpi": dpi,
        "caption_path": str(cap_path.relative_to(PUB_ROOT)),
    }
    _MANIFEST_ROWS.append(row)
    return row
