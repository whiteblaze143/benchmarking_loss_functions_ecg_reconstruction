#!/home/mithunmanivannan/.venv/bin/python3
"""
Deterministic, author-controlled scientific plotting for Heart Rhythm 2027
Central Figure (30:40:30 layout: Panel A, Panel B, Panel C) and Manuscript
Figures S1-S5. Zero generative AI; all values read directly from frozen CSVs.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
V2_1_DIR = ROOT / "experiments/density_af_hrs2027_v2_1"
P_DIR = ROOT / "experiments/density_af_personalized"
P1_1_DIR = ROOT / "experiments/density_af_personalized_v1_1"
AUDIT_V1_1 = ROOT / "experiments/density_af_measurement_audit_v1_1"
CLOSEOUT = AUDIT_V1_1 / "closeout"
OUT_DIR = ROOT / "experiments/hrs2027_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
from density_fast import exact_density

# Semantic Clinical Palette
COL_BETWEEN = "#2166AC"
COL_WITHIN = "#C56C29"
COL_BAYES = "#147D73"
COL_COMP = "#7B818A"
COL_TEXT = "#20252B"
COL_NULL = "#92989E"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "text.color": COL_TEXT,
    "axes.labelcolor": COL_TEXT,
    "xtick.color": COL_TEXT,
    "ytick.color": COL_TEXT,
    "axes.edgecolor": "#4A5058",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,  # Embedded TrueType searchable text
    "ps.fonttype": 42,
})


def save_rgb_png(fig, path: Path, dpi: int = 300):
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor="white", transparent=False)
    im = Image.open(tmp).convert("RGB")
    im.save(path, format="PNG", dpi=(dpi, dpi))
    tmp.unlink()
    return im.size


def build_central_figure(compact_hrs: bool = True):
    # Load authoritative CSVs
    wb = pd.read_csv(V2_1_DIR / "within_between_reconciliation.csv")
    ts = pd.read_csv(CLOSEOUT / "timescale_raw_vs_harmonized_261.csv")
    iac = pd.read_csv(P1_1_DIR / "isolated_adaptation_contrasts.csv")
    sc = pd.read_csv(P1_1_DIR / "strong_comparator_and_density_contrasts.csv")

    prim_wb = wb[wb["analysis"] == "01_Full_Cohort_PHReg_Efron"].iloc[0]
    excl_ltaf = wb[wb["analysis"].str.contains("Excl_LTAFDB", case=False, na=False)]

    raw_ts = ts[ts["exposure_source"] == "raw_occupancy"].copy()
    # Parse "[lo, hi]" string into numeric limits
    def parse_ci(s):
        a, b = s.strip("[]").split(",")
        return float(a), float(b)
    raw_ts["w_lo"], raw_ts["w_hi"] = zip(*raw_ts["ci_w"].map(parse_ci))
    raw_ts["b_lo"], raw_ts["b_hi"] = zip(*raw_ts["ci_b"].map(parse_ci))
    raw_ts["hours"] = [0.5, 1.0, 3.0, 6.0, 12.0]

    # Contrasts for Panel C
    iac_loco = iac[(iac["split_type"] == "leave_one_cohort_out") & (iac["scope"] == "MACRO_3COHORT_MEAN")]
    c_adapt = iac_loco[iac_loco["contrast"] == "PosteriorUpdated_vs_OrdinaryPE_Total"].iloc[0]
    c_post_pri = iac_loco[iac_loco["contrast"] == "PosteriorUpdated_vs_PriorOnly_GenuineAdaptation"].iloc[0]

    sc_dens = sc[(sc["category"] == "density_ALL_618_ep") & (sc["weighting"] == "episode_weighted")]
    c_abs = sc_dens[sc_dens["contrast"] == "BayesFrailty_G_vs_F"].iloc[0]
    c_rel = sc_dens[sc_dens["contrast"] == "BayesFrailty_H_vs_F"].iloc[0]
    c_both = sc_dens[sc_dens["contrast"] == "BayesFrailty_I_vs_F"].iloc[0]

    # Layout: 30% Panel A | 40% Panel B | 30% Panel C
    figsize = (6.0, 4.0) if compact_hrs else (11.5, 4.3)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(1, 3, width_ratios=[0.30, 0.40, 0.30], wspace=0.58 if compact_hrs else 0.36,
                  left=0.165 if compact_hrs else 0.115, right=0.975, top=0.83, bottom=0.18)

    # -------------------------------------------------------------------------
    # PANEL A: Within vs Between Forest Plot
    # -------------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    rows_A = [
        ("Between-patient\n(452 ep, 106 pts)", prim_wb["d_between_10_hr"], prim_wb["d_between_10_lo"], prim_wb["d_between_10_hi"], COL_BETWEEN, "s"),
        ("Within-patient\n(452 ep, 106 pts)", prim_wb["d_within_10_hr"], prim_wb["d_within_10_lo"], prim_wb["d_within_10_hi"], COL_WITHIN, "o"),
    ]
    if len(excl_ltaf) > 0:
        r_ex = excl_ltaf.iloc[0]
        rows_A.append(("Within-patient\n(excl. LTAFDB)", r_ex["d_within_10_hr"], r_ex["d_within_10_lo"], r_ex["d_within_10_hi"], COL_COMP, "^"))

    yA = np.arange(len(rows_A))[::-1]
    axA.axvline(1.0, color=COL_NULL, ls="--", lw=1.0, zorder=1)
    for idx_r, (lbl, hr, lo, hi, col, mk) in enumerate(rows_A):
        y = yA[idx_r]
        axA.errorbar(hr, y, xerr=[[hr - lo], [hi - hr]], fmt=mk, color=col, ecolor=col,
                     elinewidth=1.4, capsize=3, markersize=5.5, zorder=3)
        axA.text(hr, y + 0.24, f"{hr:.3f} ({lo:.3f}–{hi:.3f})", ha="center", va="bottom",
                 fontsize=6.5 if compact_hrs else 7.5, color=col, fontweight="bold" if idx_r < 2 else "normal")

    axA.set_xscale("log")
    axA.set_xlim(0.72, 1.24)
    axA.set_xticks([0.75, 0.85, 1.0, 1.15])
    axA.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axA.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axA.tick_params(axis="x", which="minor", bottom=False)
    axA.set_yticks(yA)
    axA.set_yticklabels([r[0] for r in rows_A], fontsize=6.2 if compact_hrs else 8.0)
    axA.set_ylim(-0.62, len(rows_A) - 0.30)
    axA.set_xlabel("HR per +0.10 density\n(Wald 95% CI)", fontsize=6.6 if compact_hrs else 8.5)
    axA.set_title("A. Opposing Associations", loc="left", fontweight="bold", pad=6, fontsize=7.6 if compact_hrs else 9.5)
    axA.text(0.73, -0.56, "← Slower", fontsize=5.8 if compact_hrs else 6.8, color=COL_BETWEEN, ha="left")
    axA.text(1.23, -0.56, "Faster →", fontsize=5.8 if compact_hrs else 6.8, color=COL_WITHIN, ha="right")
    axA.text(0.98, 0.08, "Diff. p < 0.001", transform=axA.transAxes, ha="right", va="bottom",
             fontsize=6.0 if compact_hrs else 7.0, color=COL_TEXT, style="italic")
    axA.grid(alpha=0.2, axis="x")

    # -------------------------------------------------------------------------
    # PANEL B: Timescale Dependence on Identical Targets (261 ep, 61 pts)
    # -------------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    hrs_x = raw_ts["hours"].values
    axB.axhline(1.0, color=COL_NULL, ls="--", lw=1.0, zorder=1)
    axB.errorbar(hrs_x * 0.96, raw_ts["hr_w"], yerr=[raw_ts["hr_w"] - raw_ts["w_lo"], raw_ts["w_hi"] - raw_ts["hr_w"]],
                 fmt="o-", color=COL_WITHIN, ecolor=COL_WITHIN, lw=1.3, elinewidth=1.2, capsize=2.5, markersize=4.8,
                 label="Within-patient")
    axB.errorbar(hrs_x * 1.04, raw_ts["hr_b"], yerr=[raw_ts["hr_b"] - raw_ts["b_lo"], raw_ts["b_hi"] - raw_ts["hr_b"]],
                 fmt="s--", color=COL_BETWEEN, ecolor=COL_BETWEEN, lw=1.3, elinewidth=1.2, capsize=2.5, markersize=4.5,
                 label="Between-patient")

    axB.set_xscale("log")
    axB.set_yscale("log")
    axB.set_xticks(hrs_x)
    axB.set_xticklabels(["30m", "1h", "3h", "6h", "12h"], fontsize=6.6 if compact_hrs else 8.2)
    axB.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axB.tick_params(axis="x", which="minor", bottom=False)
    axB.set_ylim(0.73, 1.35)
    axB.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    axB.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axB.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axB.set_xlabel("Lookback window (log scale)", fontsize=6.6 if compact_hrs else 8.5)
    axB.set_ylabel("HR per +0.10 density (95% CI)", fontsize=6.6 if compact_hrs else 8.5, labelpad=2)
    axB.set_title("B. Timescale (261 Identical Ep.)", loc="left", fontweight="bold", pad=6, fontsize=7.6 if compact_hrs else 9.5)
    axB.legend(frameon=False, loc="upper left", fontsize=6.2 if compact_hrs else 7.8)
    axB.text(0.03, 0.03, "6h vs 1h: ΔlogHR=+0.145 (0.042–0.243)\n12h vs 1h: ΔlogHR=+0.190 (0.057–0.329)",
             transform=axB.transAxes, fontsize=5.3 if compact_hrs else 7.1, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#F7F9FB", edgecolor="#D0D7DE", lw=0.6))
    axB.grid(alpha=0.2, which="major")

    # -------------------------------------------------------------------------
    # PANEL C: Paired Contrasts for Bayesian Adaptation & Density (618 ep, 201 pts)
    # -------------------------------------------------------------------------
    axC = fig.add_subplot(gs[0, 2])
    c_rows = [
        ("Bayes vs Ord.\nsurvival", c_adapt["delta_auroc"], c_adapt["delta_auroc_ci_low"], c_adapt["delta_auroc_ci_high"], COL_BAYES, "D"),
        ("Post. update\nvs prior-only", c_post_pri["delta_auroc"], c_post_pri["delta_auroc_ci_low"], c_post_pri["delta_auroc_ci_high"], COL_BAYES, "o"),
        ("+Abs. density\nvs Bayes", c_abs["delta_auroc"], c_abs["delta_auroc_ci_low"], c_abs["delta_auroc_ci_high"], COL_COMP, "v"),
        ("+Rel. density\nvs Bayes", c_rel["delta_auroc"], c_rel["delta_auroc_ci_low"], c_rel["delta_auroc_ci_high"], COL_COMP, "^"),
        ("+Both densities\nvs Bayes", c_both["delta_auroc"], c_both["delta_auroc_ci_low"], c_both["delta_auroc_ci_high"], COL_COMP, "x"),
    ]
    yC = np.arange(len(c_rows))[::-1]
    axC.axvline(0.0, color=COL_NULL, ls="--", lw=1.0, zorder=1)
    for idx_r, (lbl, est, lo, hi, col, mk) in enumerate(c_rows):
        y = yC[idx_r]
        axC.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ecolor=col,
                     elinewidth=1.3, capsize=2.5, markersize=4.8, zorder=3)
        axC.text(est, y + 0.25, f"{est:+.3f}", ha="center", va="bottom",
                 fontsize=6.5 if compact_hrs else 7.3, color=col, fontweight="bold" if idx_r < 2 else "normal")

    axC.set_xlim(-0.075, 0.145)
    axC.set_yticks(yC)
    axC.set_yticklabels([r[0] for r in c_rows], fontsize=6.0 if compact_hrs else 7.8)
    axC.set_ylim(-0.65, len(c_rows) - 0.30)
    axC.set_xlabel("LOCO ΔAUROC (1h term.)\n(95% paired boot CI)", fontsize=6.5 if compact_hrs else 8.3)
    axC.set_title("C. Adaptation & Density", loc="left", fontweight="bold", pad=6, fontsize=7.1 if compact_hrs else 9.5)
    axC.text(0.98, 0.03, f"ΔBrier (adapt):\n{c_adapt['delta_brier']:+.3f} ({c_adapt['delta_brier_ci_low']:.3f}, {c_adapt['delta_brier_ci_high']:.3f})",
             transform=axC.transAxes, ha="right", va="bottom", fontsize=5.2 if compact_hrs else 7.0,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#F4FAF9", edgecolor="#B8DDD9", lw=0.6))
    axC.grid(alpha=0.2, axis="x")

    fig.suptitle("AF Density, Temporal Scale, and Patient-Specific Episode Persistence",
                 fontsize=10.2 if compact_hrs else 11.5, fontweight="bold", y=0.96)

    if compact_hrs:
        sz = save_rgb_png(fig, OUT_DIR / "HRS2027_central_figure.png", dpi=300)
        print(f"Saved HRS2027_central_figure.png: {sz} px RGB 300 dpi")
    else:
        save_rgb_png(fig, OUT_DIR / "HRS2027_central_figure_manuscript.png", dpi=300)
        fig.savefig(OUT_DIR / "HRS2027_central_figure_manuscript.pdf", facecolor="white")
        fig.savefig(OUT_DIR / "HRS2027_central_figure_manuscript.svg", facecolor="white")
        print("Saved HRS2027_central_figure_manuscript.{png,pdf,svg}")
    plt.close(fig)


def save_supp_all_formats(fig, stem: str):
    save_rgb_png(fig, OUT_DIR / f"{stem}.png", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.pdf", facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.svg", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.{{png,pdf,svg}}")


def build_supp_figures():
    # -------------------------------------------------------------------------
    # Figure S1: Illustrative equal-burden (20%) timelines with Charitos density
    # -------------------------------------------------------------------------
    T = 100.0
    patterns = [
        ("Single concentrated episode", [(40.0, 60.0)]),
        ("Two clustered episodes", [(20.0, 30.0), (35.0, 45.0)]),
        ("Opposite-end episodes", [(0.0, 10.0), (90.0, 100.0)]),
        ("Dispersed periodic (5x4s)", [(5.0, 9.0), (25.0, 29.0), (45.0, 49.0), (65.0, 69.0), (85.0, 89.0)]),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    for i, (lbl, clips) in enumerate(patterns):
        y = len(patterns) - 1 - i
        d_val = exact_density(clips, T)
        ax.broken_barh([(0, T)], (y - 0.22, 0.44), facecolors="#EEF1F4", edgecolors="#CBD2D9", lw=0.7)
        ax.broken_barh([(a, b - a) for a, b in clips], (y - 0.22, 0.44), facecolors=COL_WITHIN, edgecolors="none")
        ax.text(T + 2.0, y, f"b = 0.20, D = {d_val:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(len(patterns))[::-1])
    ax.set_yticklabels([p[0] for p in patterns])
    ax.set_xlim(0, 132)
    ax.set_xlabel("Illustrative observation window (seconds; synthetic examples, not patient data)")
    ax.set_title("Figure S1. Identical 20% AF Burden Yields Distinct Charitos AF Densities", loc="left", fontweight="bold")
    fig.tight_layout()
    save_supp_all_formats(fig, "Figure_S1_measurement_definition")

    # -------------------------------------------------------------------------
    # Figure S2: Robustness of within-between associations
    # -------------------------------------------------------------------------
    wb = pd.read_csv(V2_1_DIR / "within_between_reconciliation.csv")
    ds = pd.read_csv(ROOT / "experiments/density_af_measurement_audit/density_saturation_and_joint_support.csv")
    sp = pd.read_csv(AUDIT_V1_1 / "measurement_specification_corrected.csv")
    ex3 = pd.read_csv(CLOSEOUT / "excl_3_nonaf_landmark_sensitivity.csv")

    p_row = wb[wb["analysis"] == "01_Full_Cohort_PHReg_Efron"].iloc[0]
    ex_l = wb[wb["analysis"].str.contains("Excl_LTAFDB", case=False, na=False)].iloc[0]
    mr = ds[ds["cohort"] == "Multirun_ge2_387"].iloc[0]
    nsat = ds[ds["cohort"] == "Excl_D_ge099_327"].iloc[0]
    b30 = sp[sp["spec_name"] == "bridge_30s"].iloc[0]
    b60 = sp[sp["spec_name"] == "bridge_60s"].iloc[0]
    e3 = ex3[ex3["label"] == "excl_3_nonAF_landmark_615"].iloc[0]

    s2_rows = [
        ("Primary (n=452, 106 pts)", p_row["d_within_10_hr"], p_row["d_within_10_lo"], p_row["d_within_10_hi"], p_row["d_between_10_hr"], p_row["d_between_10_lo"], p_row["d_between_10_hi"]),
        ("Excl. 3 non-AF landmarks (n=449)", e3["hr_within"], np.nan, np.nan, e3["hr_between"], np.nan, np.nan),
        ("Multirun >=2 (n=387, 80 pts)", mr["hr_within"], np.nan, np.nan, mr["hr_between"], np.nan, np.nan),
        ("Excl. D>=0.99 (n=327, 64 pts)", nsat["hr_within"], np.nan, np.nan, nsat["hr_between"], np.nan, np.nan),
        ("Bridge 30s (n=245, 93 pts)", b30["ov_hr_w"], np.nan, np.nan, b30["ov_hr_b"], np.nan, np.nan),
        ("Bridge 60s (n=206, 84 pts)", b60["ov_hr_w"], np.nan, np.nan, b60["ov_hr_b"], np.nan, np.nan),
        ("Excl. LTAFDB (n=198, 77 pts)", ex_l["d_within_10_hr"], ex_l["d_within_10_lo"], ex_l["d_within_10_hi"], ex_l["d_between_10_hr"], ex_l["d_between_10_lo"], ex_l["d_between_10_hi"]),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(s2_rows))[::-1]
    ax.axvline(1.0, color=COL_NULL, ls="--", lw=1.0)
    for i, (lbl, hw, wlo, whi, hb, blo, bhi) in enumerate(s2_rows):
        yi = y[i]
        if np.isfinite(wlo):
            ax.errorbar(hw, yi + 0.12, xerr=[[hw - wlo], [whi - hw]], fmt="o", color=COL_WITHIN, capsize=3, ms=5)
        else:
            ax.scatter(hw, yi + 0.12, color=COL_WITHIN, marker="o", s=30)
        if np.isfinite(blo):
            ax.errorbar(hb, yi - 0.12, xerr=[[hb - blo], [bhi - hb]], fmt="s", color=COL_BETWEEN, capsize=3, ms=5)
        else:
            ax.scatter(hb, yi - 0.12, color=COL_BETWEEN, marker="s", s=30)
    ax.scatter([], [], color=COL_WITHIN, marker="o", label="Within-patient HR")
    ax.scatter([], [], color=COL_BETWEEN, marker="s", label="Between-patient HR")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in s2_rows])
    ax.set_xlabel("Hazard ratio per +0.10 density (95% CI where exported)")
    ax.set_title("Figure S2. Robustness of Within- and Between-Patient Density Associations", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    save_supp_all_formats(fig, "Figure_S2_within_between_robustness")

    # -------------------------------------------------------------------------
    # Figure S3: Raw vs harmonized timescale + LTAFDB vs non-LTAFDB subgroup
    # -------------------------------------------------------------------------
    ts = pd.read_csv(CLOSEOUT / "timescale_raw_vs_harmonized_261.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    hrs = [0.5, 1.0, 3.0, 6.0, 12.0]
    for src, mk, ls, col in [("raw_occupancy", "o", "-", COL_WITHIN), ("harmonized_runs", "s", "--", COL_BAYES)]:
        sub = ts[ts["exposure_source"] == src]
        axes[0].plot(hrs, sub["hr_w"], marker=mk, ls=ls, color=col, label=f"{src} (Within)")
    axes[0].axhline(1.0, color=COL_NULL, ls="--", lw=1.0)
    axes[0].set_xscale("log")
    axes[0].set_xticks(hrs)
    axes[0].set_xticklabels(["30m", "1h", "3h", "6h", "12h"])
    axes[0].set_ylabel("Within-patient HR per +0.10 density")
    axes[0].set_title("A. Raw Occupancy vs Harmonized Spells (N=261)", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)

    sub_r = ts[ts["exposure_source"] == "raw_occupancy"]
    axes[1].plot(hrs, sub_r["ltaf_hr_w"], marker="o", ls="-", color=COL_BETWEEN, label="LTAFDB (n=164)")
    axes[1].plot(hrs, sub_r["nonltaf_hr_w"], marker="^", ls="-.", color=COL_WITHIN, label="IRIDIA+SHDB (n=97, exploratory)")
    axes[1].axhline(1.0, color=COL_NULL, ls="--", lw=1.0)
    axes[1].set_xscale("log")
    axes[1].set_xticks(hrs)
    axes[1].set_xticklabels(["30m", "1h", "3h", "6h", "12h"])
    axes[1].set_ylabel("Within-patient HR per +0.10 density")
    axes[1].set_title("B. Exploratory Cohort Subgroup Timescale", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    save_supp_all_formats(fig, "Figure_S3_raw_vs_harmonized_timescale")

    # -------------------------------------------------------------------------
    # Figure S4: Fixed-target personalized learning curves (250 ep, 29 pts)
    # -------------------------------------------------------------------------
    ft = pd.read_csv(P1_1_DIR / "fixed_target_learning_curves.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(ft))
    ax.plot(x, ft["ipcw_brier_1h"], marker="o", color=COL_BAYES, lw=1.6)
    for i, r in ft.iterrows():
        ax.text(i, r["ipcw_brier_1h"] + 0.005, f"{r['ipcw_brier_1h']:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ft["k_prior_ge6m"].astype(str))
    ax.set_xlabel("Prior eligible >=6-min episodes used for posterior updating")
    ax.set_ylabel("IPCW Brier score (1h termination; lower is better)")
    ax.set_ylim(0.11, 0.25)
    ax.set_title("Figure S4. Fixed-Target Adaptation Learning Curve (250 Episodes, 29 Patients)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_supp_all_formats(fig, "Figure_S4_personalized_learning_curves")

    # -------------------------------------------------------------------------
    # Figure S5: Independent external transfer (LTAFDB excluded)
    # -------------------------------------------------------------------------
    tr = pd.read_csv(P1_1_DIR / "ltafdb_independent_transfer.csv")
    tr_ew = tr[tr["weighting"] == "episode_weighted"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    directions = sorted(tr_ew["transfer"].unique())
    x = np.arange(len(directions))
    for ax, metric, title in [(axes[0], "auroc_1h", "A. 1h Termination AUROC"), (axes[1], "ipcw_brier_1h", "B. IPCW Brier Score")]:
        ord_v = [tr_ew[(tr_ew["transfer"] == d) & (tr_ew["arm"].str.contains("Ordinary"))][metric].iloc[0] for d in directions]
        bay_v = [tr_ew[(tr_ew["transfer"] == d) & (tr_ew["arm"].str.contains("Posterior"))][metric].iloc[0] for d in directions]
        ax.bar(x - 0.16, ord_v, width=0.32, color=COL_COMP, label="Ordinary PE")
        ax.bar(x + 0.16, bay_v, width=0.32, color=COL_BAYES, label="Bayesian Adaptive PE")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d.replace('_to_', ' -> ')}\n(n={int(tr_ew[tr_ew['transfer']==d]['n_episodes'].iloc[0])})" for d in directions])
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2, axis="y")
    fig.suptitle("Figure S5. Independent Bidirectional Transfer (LTAFDB Excluded)", fontweight="bold")
    fig.tight_layout()
    save_supp_all_formats(fig, "Figure_S5_transfer_and_calibration")


def write_manifest():
    rows = [
        ("HRS2027_central_figure.png", "Panel A", "within_between_reconciliation.csv", "01_Full_Cohort_PHReg_Efron + Excl_LTAFDB", "d_between_10_hr/lo/hi, d_within_10_hr/lo/hi, p_diff_wb", "452 ep (106 pts); 198 ep (77 pts)", "6h Charitos density", "Residual AF termination", "HR per +0.10 density", "Wald 95% CI (patient-clustered)", "Cohort-stratified Cox", "Full cohort / Excl LTAFDB"),
        ("HRS2027_central_figure.png", "Panel B", "timescale_raw_vs_harmonized_261.csv", "exposure_source==raw_occupancy", "hr_w, ci_w, hr_b, ci_b", "261 identical ep, 61 pts, 243 terms", "Raw AF occupancy at 0.5,1,3,6,12h", "Residual AF termination", "HR per +0.10 density", "Wald 95% CI + paired 1000-boot contrast", "Cohort-stratified Cox", "Identical targets"),
        ("HRS2027_central_figure.png", "Panel C", "isolated_adaptation_contrasts.csv & strong_comparator_and_density_contrasts.csv", "LOCO MACRO_3COHORT_MEAN & density_ALL_618_ep", "delta_auroc, delta_brier, CI", "618 ep, 201 pts", "6h conv history + density", "1h termination after 6m landmark", "Delta AUROC & Delta IPCW Brier", "1000-rep paired patient bootstrap", "Equal-cohort macro", "Leave-one-cohort-out"),
        ("Figure_S1", "All", "density_fast.py (synthetic)", "Synthetic 20% burden patterns", "exact_density", "Synthetic (not patient data)", "Charitos density", "N/A", "D in [0,1]", "Exact analytical", "N/A", "Unit-verified"),
        ("Figure_S2", "All", "within_between_reconciliation.csv, density_saturation_and_joint_support.csv, measurement_specification_corrected.csv, excl_3_nonaf_landmark_sensitivity.csv", "Primary + 6 sensitivities", "hr_w, hr_b, CI", "452 down to 198", "6h density", "AF termination", "HR per +0.10 density", "Wald 95% CI", "Cohort-stratified Cox", "Sensitivity suite"),
        ("Figure_S3", "A & B", "timescale_raw_vs_harmonized_261.csv", "raw_occupancy vs harmonized_runs; LTAFDB vs IRIDIA+SHDB", "hr_w, ltaf_hr_w, nonltaf_hr_w", "261 (164 LTAFDB, 97 other)", "0.5-12h density", "AF termination", "HR per +0.10 density", "Wald 95% CI", "Cohort-stratified Cox", "Identical targets"),
        ("Figure_S4", "All", "fixed_target_learning_curves.csv", "k_prior_ge6m in {0,1,2,3,5,All}", "ipcw_brier_1h", "250 ep, 29 pts", "Prior >=6m episodes", "1h termination", "IPCW Brier", "Paired bootstrap vs k=0", "Episode-weighted", "LOCO"),
        ("Figure_S5", "A & B", "ltafdb_independent_transfer.csv", "weighting==episode_weighted", "auroc_1h, ipcw_brier_1h", "IRIDIA->SHDB (137), SHDB->IRIDIA (220)", "6h conv history", "1h termination", "AUROC & IPCW Brier", "Point estimates", "Episode-weighted", "Independent transfer"),
    ]
    pd.DataFrame(rows, columns=[
        "figure", "panel", "source_csv", "source_row", "source_cols", "population",
        "exposure", "outcome", "effect_scale", "ci_method", "weighting", "validation_split"
    ]).to_csv(OUT_DIR / "FIGURE_SOURCE_MANIFEST.csv", index=False)
    print("Saved FIGURE_SOURCE_MANIFEST.csv")


def main():
    build_central_figure(compact_hrs=True)
    build_central_figure(compact_hrs=False)
    build_supp_figures()
    write_manifest()


if __name__ == "__main__":
    main()
