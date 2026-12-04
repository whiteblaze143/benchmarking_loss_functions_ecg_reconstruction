#!/usr/bin/env python3
"""
Stage 02 — Generate Main Manuscript Figures F01 through F10.

Follows publication typography (Arimo/Helvetica/Liberation Sans), restrained
colorblind-accessible palette, vector PDF + editable SVG + 600 DPI PNG/TIFF,
standalone captions, and exact frozen numbers from run_20261128T042010Z_cc84d8b0.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pub_style as ps  # noqa: E402


# ---------------------------------------------------------------------------
# F01 — Study Population and Analytical Eligibility Flow
# ---------------------------------------------------------------------------
def make_f01() -> None:
    counts = pd.read_csv(ps.SOURCE_DATA_DIR / "F01_study_population_counts.csv").set_index("node")

    w_mm, h_mm = 178.0, 146.0
    fig, ax = plt.subplots(figsize=ps.mm_size(w_mm, h_mm))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, bw, bh, title, lines, lw=0.85, fill="#FFFFFF", ec="#222222", fs=6.4):
        rect = mpatches.Rectangle((x, y), bw, bh, facecolor=fill, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        txt = title + ("\n" + "\n".join(lines) if lines else "")
        ax.text(
            x + bw / 2.0,
            y + bh / 2.0,
            txt,
            ha="center",
            va="center",
            fontsize=fs,
            color="#111111",
            linespacing=1.20,
        )

    def arrow(x0, y0, x1, y1):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color="#222222", lw=0.85, mutation_scale=8, shrinkA=0, shrinkB=0),
        )

    # Top row: Source inventory & exclusions
    inv_pool = counts.loc["inventory_POOLED"]
    inv_ir = counts.loc["inventory_IRIDIA-AF"]
    inv_sh = counts.loc["inventory_SHDB-AF"]
    inv_lt = counts.loc["inventory_LTAFDB"]

    box(18, 89, 64, 9.5,
        f"Source Holter Inventory (n = {int(inv_pool['n_recordings'])} recordings; {int(inv_pool['n_patients'])} patients)",
        [
            f"IRIDIA-AF: {int(inv_ir['n_recordings'])} ({int(inv_ir['n_patients'])} pts) | "
            f"SHDB-AF: {int(inv_sh['n_recordings'])} ({int(inv_sh['n_patients'])} pts) | "
            f"LTAFDB: {int(inv_lt['n_recordings'])} ({int(inv_lt['n_patients'])} pts)"
        ],
        fill="#F8FAFC")

    box(57.5, 74.5, 41.5, 10.0,
        f"Excluded Prior to Rhythm Analysis (n = 52 rec)",
        [
            f"Unannotated SHDB-AF: {int(inv_sh['n_unannotated'])} rec",
            f"Annotated with 0 AF runs: 22 rec (21 SHDB, 1 LTAFDB)",
        ])

    af_pool = counts.loc["annotated_vs_af_POOLED"]
    box(1.5, 74.5, 53, 10.0,
        f"Annotated Recordings With ≥1 AF Run ({int(af_pool['n_annotated'])}/{int(inv_pool['n_annotated'])} rec; {int(af_pool['n_patients'])} pts)",
        [
            f"IRIDIA-AF: 167 (152 pts) | SHDB-AF: 77 (72 pts) | LTAFDB: 83 (83 pts)",
        ])

    arrow(50, 89, 50, 86.2)
    arrow(50, 86.2, 28, 86.2)
    arrow(28, 86.2, 28, 84.5)
    arrow(50, 86.2, 78.25, 86.2)
    arrow(78.25, 86.2, 78.25, 84.5)

    # Harmonization step
    harm = counts.loc["harmonization_POOLED"]
    box(1.5, 59.5, 53, 10.0,
        f"Annotation Harmonization: {int(harm['n_annotated']):,} Intervals → {int(harm['n_runs']):,} AF Runs",
        [
            f"Merged short gaps (<5 non-AF beats): -{int(harm['n_unannotated']):,}",
            f"Dropped fragments (<5 AF beats): -{int(harm['n_patients']):,}",
        ])
    arrow(28, 74.5, 28, 69.5)

    # Known-onset filter
    ko = counts.loc["known_onset_POOLED"]
    box(57.5, 59.5, 41.5, 10.0,
        f"Excluded for Unknown Onset (n = {int(ko['n_annotated'])} runs)",
        [
            f"Ongoing AF at recording start",
            f"(IRIDIA-AF: 24, SHDB-AF: 22, LTAFDB: 42)",
        ])

    box(1.5, 44.5, 53, 10.0,
        f"Known-Onset Harmonized AF Episodes",
        [
            f"{int(ko['n_runs']):,} runs from {int(ko['n_patients'])} patients",
            f"{int(ko['n_events']):,} observed terminations; {int(ko['n_unannotated'])} right-censored",
        ],
        fill="#EEF3F8", ec=ps.COLOR_NATIVE, lw=1.0)

    arrow(28, 59.5, 28, 54.5)
    arrow(54.5, 64.5, 57.5, 64.5)

    # Horizontal distribution spine at y = 39.8 for 5 parallel branches (explicitly NOT sequential attrition)
    ax.plot([28, 28], [44.5, 39.8], color="#222222", lw=0.85)
    ax.plot([9.8, 90.2], [39.8, 39.8], color="#222222", lw=0.85)
    ax.text(50, 41.2, "Parallel Analytical Eligibility Branches (Shared Harmonized Source; Not Sequential Attrition)",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#222222")

    branches = [
        (0.5, 19.0, "1. Primary Survival\n& Frailty Models", [
            "4,337 known-onset runs",
            "268 patients",
            "4,266 terminations",
            "71 right-censored",
        ], "#FFFFFF", "#222222"),
        (20.5, 19.0, "2. Matched Daily\nAggregation", [
            "214 eligible windows",
            "173 patients",
            "2,195 runs (complete)",
            "210 recon episodes",
        ], "#F6F8FB", ps.COLOR_NATIVE),
        (40.5, 19.0, "3. Calendar-Day\nIRIDIA Sensitivity", [
            "72 ≥36-h windows",
            "45 patients",
            "101 native runs",
            "68 recon episodes",
        ], "#FFFFFF", "#222222"),
        (60.5, 19.0, "4. Duration-Threshold\nDiscordance", [
            "383 complete 24-h win",
            "267 patients",
            "142 windows ≥6 h",
            "25 discordant (<6 h)",
        ], "#FFFFFF", "#222222"),
        (80.5, 19.0, "5. Reinitiation &\nECG Markers", [
            "2,346 offsets (257 pts)",
            "867 full ≥300 s term",
            "449 post-AF SQI valid",
            "336 complete-case",
        ], "#FFFFFF", "#222222"),
    ]
    for bx, bw, btitle, blines, bfill, bec in branches:
        cx = bx + bw / 2.0
        arrow(cx, 39.8, cx, 35.5)
        box(bx, 11.5, bw, 24.0, btitle, blines, fill=bfill, ec=bec, lw=0.9, fs=6.1)

    ax.text(
        2.0, 4.5,
        "Note: Cohort sums reconcile without patient overlap across IRIDIA-AF, SHDB-AF, and LTAFDB. "
        "Branch 2 excludes boundary-censored runs/episodes to match physical observation support.",
        fontsize=7.0, color="#444444", ha="left", va="bottom",
    )

    cap = (
        "Figure 1. Study population and parallel analytical eligibility flow across IRIDIA-AF, SHDB-AF, and LTAFDB. "
        "From 379 inventory recordings (358 patients), 349 were annotated and 327 recordings (307 patients) contributed "
        "at least one harmonized atrial fibrillation (AF) run. Merging short interruptions (<5 non-AF beats; n = 3,044 intervals) "
        "and excluding sub-threshold fragments (<5 AF beats; n = 1,071) yielded 4,425 harmonized AF runs from 8,540 canonical AF intervals. "
        "Excluding 88 runs ongoing at recording start left 4,337 known-onset AF runs from 268 patients (4,266 complete terminations; "
        "71 right-censored at recording end). Five parallel analytical branches derive from this common harmonized cohort rather than sequential attrition."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F01_study_population_counts.csv",
        ps.RUN_DIR / "stage2/reconciliation_v5_to_g0.csv",
        ps.RUN_DIR / "aim1/onset_censoring_audit.csv",
        ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv",
        ps.RUN_DIR / "aim3/eligibility_flow.csv",
    ]
    ps.save_pub_figure(fig, "main", "F01_study_population_flow", cap, src, "scripts/02_generate_main_figures.py", "Pooled source inventory (n=379 recordings; n=358 patients)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F02 — Daily Reconstruction Rules & Real Observed Holter Histories
# ---------------------------------------------------------------------------
def make_f02() -> None:
    summ = pd.read_csv(ps.SOURCE_DATA_DIR / "F02_patient_examples_summary.csv")
    itvs = pd.read_csv(ps.SOURCE_DATA_DIR / "F02_patient_examples_intervals.csv")

    w_mm, h_mm = 178.0, 165.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.35], hspace=0.34)

    # Panel A: Reconstruction algorithm rules (matching Spitaler Fig 2 structure)
    axA = fig.add_subplot(gs[0])
    ps.add_panel_label(axA, "A", x=-0.04, y=1.04)
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 62)
    axA.axis("off")
    axA.set_title("Daily-burden episode reconstruction algorithm (qualifying day ≥6 min AF; full persistence ≥1,400 min AF)", loc="left", fontsize=9.0, pad=6)

    patterns = [
        ("1. Partial → Full day", [(0, 420, "P"), (1, 1430, "F")], [(0, 1)], "Bridged (1 episode)"),
        ("2. Full → Full day", [(0, 1440, "F"), (1, 1440, "F")], [(0, 1)], "Bridged (1 episode)"),
        ("3. Full → Partial day", [(0, 1440, "F"), (1, 300, "P")], [(0, 1)], "Bridged (1 episode)"),
        ("4. Partial → Partial (no full day)", [(0, 500, "P"), (1, 450, "P")], [(0, 0), (1, 1)], "Separated (2 episodes)"),
        ("5. Missing / <6-min day break", [(0, 1440, "F"), (1, 2, "X"), (2, 480, "P")], [(0, 0), (2, 2)], "Broken at day d+1 (2 episodes)"),
        ("6. Partial tail after bridge", [(0, 1440, "F"), (1, 350, "P"), (2, 400, "P")], [(0, 1), (2, 2)], "Tail separated (2 episodes)"),
    ]

    for idx, (label, days, groups, outcome) in enumerate(patterns):
        y0 = 51.0 - idx * 8.4
        axA.text(0.5, y0 + 2.8, label, ha="left", va="center", fontsize=7.4, color="#111111", fontweight="bold")
        for d_i, mins, tag in days:
            bx = 34.0 + d_i * 11.5
            if tag == "F":
                fill, ec, txt = ps.COLOR_NATIVE, "#111111", f"Day {d_i+1}: {mins}m"
                tc = "#FFFFFF"
            elif tag == "P":
                fill, ec, txt = "#DCE8F2", ps.COLOR_NATIVE, f"Day {d_i+1}: {mins}m"
                tc = "#111111"
            else:
                fill, ec, txt = "#F3F4F6", "#888888", f"Day {d_i+1}: {mins}m"
                tc = "#555555"
            axA.add_patch(mpatches.Rectangle((bx, y0 + 0.6), 10.6, 4.4, facecolor=fill, edgecolor=ec, lw=0.75))
            axA.text(bx + 5.3, y0 + 2.8, txt, ha="center", va="center", fontsize=6.4, color=tc)
        # Bracket/underline reconstructed episode span
        for g_idx, (gs_d, ge_d) in enumerate(groups):
            x_s = 34.0 + gs_d * 11.5
            x_e = 34.0 + ge_d * 11.5 + 10.6
            col_b = ps.COLOR_RECON if len(groups) == 1 or g_idx == 0 else "#6B7280"
            axA.plot([x_s, x_e], [y0 - 0.5, y0 - 0.5], color=col_b, lw=1.8)
        axA.text(72.0, y0 + 2.8, outcome, ha="left", va="center", fontsize=7.2, color="#222222")

    axA.text(
        0.5, 0.2,
        "Observation frame distinction: Primary paired analyses partition recordings into consecutive recording-aligned 24-h blocks "
        "(0–24 h, 24–48 h, …; 210 pooled episodes); wall-clock midnight-aligned calendar reconstruction was evaluated separately in "
        "multi-day IRIDIA-AF recordings ≥36 h (68 episodes).",
        fontsize=6.9, color="#333333", va="bottom", ha="left",
    )

    # Panel B: Actual observed IRIDIA-AF rhythm histories
    axB = fig.add_subplot(gs[1])
    ps.add_panel_label(axB, "B", x=-0.04, y=1.04)
    n_cases = len(summ)
    axB.set_xlim(0, 96.0)
    axB.set_ylim(-0.6, n_cases - 0.2)
    axB.set_xlabel("Elapsed recording time (hours)", fontsize=9.0)
    axB.set_xticks([0, 12, 24, 36, 48, 60, 72, 84, 96])
    for dline in [24, 48, 72]:
        axB.axvline(dline, color="#9CA3AF", linestyle=":", linewidth=0.85, zorder=1)

    axB.set_yticks([])
    axB.spines["left"].set_visible(False)

    # Right summary table placement using secondary coordinate annotations outside 0-96h bar
    for idx, r in summ.iterrows():
        y = n_cases - 1 - idx
        rec_id = r["record"]
        win_h = float(r["display_window_sec"]) / 3600.0
        sub_i = itvs[itvs["record"] == rec_id]

        # Background recording extent
        axB.add_patch(mpatches.Rectangle((0.0, y - 0.26), win_h, 0.52, facecolor=ps.COLOR_NSR, edgecolor="#6B7280", lw=0.6, zorder=2))
        for it in sub_i.itertuples(index=False):
            s_h = it.start_sec / 3600.0
            d_h = it.dur_sec / 3600.0
            r_u = str(it.rhythm).upper()
            if r_u == "AF":
                fc = ps.COLOR_NATIVE
            elif r_u == "UNKNOWN":
                fc = ps.COLOR_UNKNOWN
            else:
                continue
            axB.add_patch(mpatches.Rectangle((s_h, y - 0.25), max(d_h, 0.20), 0.50, facecolor=fc, edgecolor="none", zorder=4))

        axB.text(
            0.0, y + 0.34,
            f"{r['patient']} ({rec_id}): {r['clinical_pattern']}  |  "
            f"Runs: {int(r['n_harmonized_runs'])} | Cum AF: {r['cum_af_hours']:.2f} h | "
            f"Longest run: {r['longest_run_hours']:.2f} h | Recon: {r['reconstructed_dur_display']} "
            f"(Known: {r['known_rhythm_pct']:.1f}%)",
            fontsize=7.0, color="#111111", ha="left", va="bottom",
        )

    leg_handles = [
        mpatches.Patch(facecolor=ps.COLOR_NATIVE, edgecolor="none", label="Annotated AF run"),
        mpatches.Patch(facecolor=ps.COLOR_NSR, edgecolor="#6B7280", label="Known non-AF rhythm"),
        mpatches.Patch(facecolor=ps.COLOR_UNKNOWN, edgecolor="none", label="Unknown / unannotated rhythm"),
    ]
    axB.legend(handles=leg_handles, loc="upper right", bbox_to_anchor=(1.0, 1.02), ncol=3, fontsize=7.3)
    axB.set_title("Observed IRIDIA-AF Holter rhythm annotation timelines (exact ledger timestamps)", loc="left", fontsize=9.0, pad=10)

    cap = (
        "Figure 2. Daily-burden reconstruction rules and representative observed IRIDIA-AF Holter histories. "
        "A, Schematic rules following Spitaler et al. (2026): daily AF exposure ≥6 min qualifies a day, and consecutive qualifying days bridge "
        "into a single reconstructed episode only when at least one adjacent day meets the ≥1,400 min full-persistence threshold. "
        "B, True annotation-defined timelines from five IRIDIA-AF patients illustrating uninterrupted AF (patient_035), fragmented PAF exceeding "
        "6 h cumulative daily AF without a 6-h continuous run (patient_127: 11 runs, max 3.25 h, sum 6.05 h), rapid recurrence (patient_045: 6 runs), "
        "a qualifying cross-day bridge across a full-persistence middle day (patient_009: 41.48 h single reconstructed duration), and a continuous "
        "24.75-h episode split across two partial days (patient_082: 18.59 h and 6.16 h). Vertical dotted lines indicate 24-h observation boundaries."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F02_patient_examples_summary.csv",
        ps.SOURCE_DATA_DIR / "F02_patient_examples_intervals.csv",
        ps.RUN_DIR / "aim2/cross_day_mapping_audit.csv",
    ]
    ps.save_pub_figure(fig, "main", "F02_reconstruction_and_observed_histories", cap, src, "scripts/02_generate_main_figures.py", "5 representative IRIDIA-AF Holter recordings (matched known-rhythm >=99.9%)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F03 — Native AF Episode Survival and Conditional Termination Dynamics
# ---------------------------------------------------------------------------
def make_f03() -> None:
    km_df = pd.read_csv(ps.SOURCE_DATA_DIR / "F03_km_step_curves.csv")
    risk_df = pd.read_csv(ps.SOURCE_DATA_DIR / "F03_km_at_risk_table.csv")
    cens_df = pd.read_csv(ps.SOURCE_DATA_DIR / "F03_censoring_ticks.csv")
    cond_df = pd.read_csv(ps.SOURCE_DATA_DIR / "F03_conditional_termination_grid.csv")

    w_mm, h_mm = 178.0, 178.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.33)

    # Panel A: Early Kaplan-Meier survival (0 to 2 h)
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.14, y=1.05)
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = km_df[(km_df["cohort"] == coh) & (km_df["time_sec"] <= 7200.0)].sort_values("time_sec")
        col = ps.COHORT_COLORS[coh]
        ls = "-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh]
        lw = 1.6 if coh == "POOLED" else 1.35
        axA.step(sub["time_sec"] / 60.0, sub["survival_prob"], where="post", color=col, linestyle=ls, linewidth=lw, label=ps.COHORT_LABELS[coh])
        axA.fill_between(sub["time_sec"] / 60.0, sub["ci_low"], sub["ci_high"], step="post", color=col, alpha=0.14)
    axA.set_xlim(0, 120)
    axA.set_ylim(0, 1.02)
    axA.set_xticks([0, 15, 30, 60, 90, 120])
    axA.set_xlabel("Elapsed AF episode duration (min)")
    axA.set_ylabel("Kaplan–Meier AF survival S(t)")
    axA.set_title("Early AF episode survival (0–2 h)", loc="left", fontsize=9.0)
    axA.legend(loc="upper right", fontsize=7.5)

    # Panel B: Extended Kaplan-Meier survival (supported range up to 24h / 48h where n >= 20, plus dotted tail)
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.14, y=1.05)
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = km_df[(km_df["cohort"] == coh) & (km_df["time_sec"] >= 10.0) & (km_df["time_sec"] <= 172800.0)].sort_values("time_sec")
        ok = sub[~sub["suppressed_lt20"].astype(bool)]
        col = ps.COHORT_COLORS[coh]
        ls = "-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh]
        axB.step(ok["time_sec"], ok["survival_prob"], where="post", color=col, linestyle=ls, linewidth=1.45, label=ps.COHORT_LABELS[coh])
        axB.fill_between(ok["time_sec"], ok["ci_low"], ok["ci_high"], step="post", color=col, alpha=0.12)
        # Censoring ticks for IRIDIA and POOLED
        if coh == "POOLED":
            cc = cens_df[(cens_df["cohort"] == "POOLED") & (cens_df["censor_sec"] >= 30.0) & (cens_df["censor_sec"] <= 86400.0)]
            axB.scatter(cc["censor_sec"], cc["survival_at_censor"], marker="|", s=16, color="#222222", alpha=0.55, zorder=5, label="Right-censored (Pooled)")
    ps.apply_log_duration_axis(axB, ticks_sec=(30, 300, 3600, 21600, 86400), xlim=(15, 100000))
    axB.set_ylim(0, 1.02)
    axB.set_xlabel("Elapsed AF episode duration (log scale)")
    axB.set_ylabel("Kaplan–Meier AF survival S(t)")
    axB.set_title("Supported Holter range (≥20 runs, ≥10 pts)", loc="left", fontsize=8.5)
    # Compact at-risk table inset as clean plain text lines in empty bottom-left / upper-right space
    pr_rows = risk_df[(risk_df["cohort"] == "POOLED") & (risk_df["landmark_sec"].isin([0, 300, 3600, 21600, 43200]))]
    risk_txt = "Pooled at risk (runs / pts):\n" + "\n".join(
        f"  {ps.format_duration_tick(r.landmark_sec)}: {int(r.n_episodes_at_risk):,} / {int(r.n_patients_at_risk)}"
        for r in pr_rows.itertuples(index=False)
    )
    axB.text(0.98, 0.96, risk_txt, transform=axB.transAxes, ha="right", va="top", fontsize=6.8, color="#222222",
             bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6))

    # Panel C: Conditional termination probability P(T <= t + w | T > t) for w = 15m, 30m, 1h, 6h (Pooled)
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.14, y=1.05)
    win_specs = [
        (900.0, "Within next 15 min", "#9CA3AF", ":", "s"),
        (1800.0, "Within next 30 min", "#5C768D", "-.", "^"),
        (3600.0, "Within next 1 h", ps.COLOR_NATIVE, "-", "o"),
        (21600.0, "Within next 6 h", ps.COLOR_RECON, "--", "D"),
    ]
    for w_s, lbl, col, ls, mk in win_specs:
        sub = cond_df[(cond_df["cohort"] == "POOLED") & (cond_df["window_sec"] == w_s) & (~cond_df["suppressed_lt20"])].sort_values("threshold_sec")
        axC.errorbar(
            sub["threshold_sec"], 100.0 * sub["p_term_km"],
            yerr=[100.0 * (sub["p_term_km"] - sub["km_boot_ci_low"]), 100.0 * (sub["km_boot_ci_high"] - sub["p_term_km"])],
            color=col, linestyle=ls, marker=mk, markersize=3.8, linewidth=1.35, capsize=2.0, label=lbl,
        )
    ps.apply_log_duration_axis(axC, ticks_sec=(30, 300, 3600, 21600, 43200), xlim=(22, 65000))
    axC.set_ylim(0, 102)
    axC.set_xlabel("Elapsed AF episode duration t (log scale)")
    axC.set_ylabel("Conditional termination P(T ≤ t+w | T > t) (%)")
    axC.set_title("Pooled conditional termination by horizon w", loc="left", fontsize=9.0)
    axC.legend(loc="lower left", fontsize=7.0, ncol=1)

    # Panel D: Cohort-specific early termination dynamics (aligned small multiples)
    gsD = gs[1, 1].subgridspec(1, 3, wspace=0.22)
    for j, coh in enumerate(["IRIDIA", "SHDB", "LTAFDB"]):
        axD = fig.add_subplot(gsD[0, j])
        if j == 0:
            ps.add_panel_label(axD, "D", x=-0.42, y=1.05)
        sub = km_df[(km_df["cohort"] == coh) & (km_df["time_sec"] <= 3600.0)].sort_values("time_sec")
        col = ps.COHORT_COLORS[coh]
        axD.step(sub["time_sec"] / 60.0, sub["survival_prob"], where="post", color=col, linewidth=1.4)
        axD.fill_between(sub["time_sec"] / 60.0, sub["ci_low"], sub["ci_high"], step="post", color=col, alpha=0.18)
        axD.set_xlim(0, 60)
        axD.set_ylim(0, 1.02)
        axD.set_xticks([0, 30, 60])
        axD.set_title(ps.COHORT_LABELS[coh], fontsize=8.0)
        if j > 0:
            axD.set_yticklabels([])
        else:
            axD.set_ylabel("AF survival S(t)")
        if j == 1:
            axD.set_xlabel("Elapsed duration (min)")
        # Annotate 5-min and 60-min survival cleanly
        s5 = float(np.interp(300.0, sub["time_sec"], sub["survival_prob"]))
        s60 = float(np.interp(3600.0, sub["time_sec"], sub["survival_prob"]))
        r0 = risk_df[(risk_df["cohort"] == coh) & (risk_df["landmark_sec"] == 0)].iloc[0]
        axD.text(0.95, 0.94, f"n={int(r0['n_episodes_at_risk'])}\n({int(r0['n_patients_at_risk'])} pts)\nS(5m)={s5:.2f}\nS(1h)={s60:.2f}",
                 transform=axD.transAxes, ha="right", va="top", fontsize=6.5, color="#222222")

    cap = (
        "Figure 3. Native annotation-defined AF episode survival and conditional termination dynamics across Holter cohorts (4,337 known-onset episodes, 268 patients). "
        "A, Early Kaplan–Meier (KM) episode survival over 0–2 h with patient-clustered 95% bootstrap confidence bands. "
        "B, Extended KM survival across the supported Holter duration range (suppressed where <20 episodes or <10 patients remain at risk; vertical ticks denote right-censoring). "
        "C, Pooled KM conditional termination probability P(T ≤ t + w | T > t) for future horizons w of 15 min, 30 min, 1 h, and 6 h from landmarks t = 30 s to 12 h with patient-clustered 95% CIs. "
        "D, Aligned 0–1 h cohort small multiples demonstrating marked differences in early short-run termination across IRIDIA-AF, SHDB-AF, and LTAFDB."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F03_km_step_curves.csv",
        ps.SOURCE_DATA_DIR / "F03_km_at_risk_table.csv",
        ps.SOURCE_DATA_DIR / "F03_conditional_termination_grid.csv",
        ps.RUN_DIR / "aim1/table1_conditional_probs.csv",
    ]
    ps.save_pub_figure(fig, "main", "F03_native_episode_survival_and_termination", cap, src, "scripts/02_generate_main_figures.py", "4,337 known-onset AF runs across 268 patients (IRIDIA 364, SHDB 729, LTAFDB 3,244)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F04 — PRINCIPAL NOVEL SCIENTIFIC FIGURE: Paired Aggregation Effects
# ---------------------------------------------------------------------------
def make_f04() -> None:
    surv = pd.read_csv(ps.SOURCE_DATA_DIR / "F04_matched_survival_steps.csv")
    cond = pd.read_csv(ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv")
    pboot = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    prim = pboot[(pboot["rhythm_tier"] == "harmonized_annotation") & (pboot["cohort"] == "POOLED")].iloc[0]

    w_mm, h_mm = 178.0, 178.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.44, wspace=0.36)

    # Panel A: Paired completed-duration survival distributions
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    s_pos = surv[surv["time_sec"] >= 2.0].sort_values("time_sec")
    axA.step(s_pos["time_sec"], s_pos["nat_surv"], where="post", color=ps.COLOR_NATIVE, linewidth=1.6, label="Harmonized AF runs (n = 2,195)")
    axA.fill_between(s_pos["time_sec"], s_pos["nat_ci_low"], s_pos["nat_ci_high"], step="post", color=ps.COLOR_NATIVE, alpha=0.16)
    axA.step(s_pos["time_sec"], s_pos["rec_surv"], where="post", color=ps.COLOR_RECON, linestyle="--", linewidth=1.6, label="Daily-burden reconstructions (n = 210)")
    axA.fill_between(s_pos["time_sec"], s_pos["rec_ci_low"], s_pos["rec_ci_high"], step="post", color=ps.COLOR_RECON, alpha=0.16)
    ps.apply_log_duration_axis(axA, ticks_sec=(30, 300, 3600, 21600, 86400), xlim=(15, 200000))
    axA.set_ylim(0, 1.02)
    axA.set_ylabel("Completed-duration survival P(T > t)")
    axA.set_xlabel("AF duration scale (log scale)")
    axA.set_title("Matched completed-duration survival", loc="left", fontsize=8.4)
    axA.legend(loc="lower left", fontsize=6.8)
    # Compact at-risk counts inside empty bottom/top area
    ar_lms = [30, 300, 3600, 21600, 43200]
    ar_lines = ["At risk (Nat / Recon):"]
    for lm in ar_lms:
        rr = surv.iloc[(surv["time_sec"] - lm).abs().argsort()[:1]].iloc[0]
        ar_lines.append(f"  {ps.format_duration_tick(lm)}: {int(rr['nat_n_at_risk']):,} / {int(rr['rec_n_at_risk'])}")
    axA.text(0.98, 0.96, "\n".join(ar_lines), transform=axA.transAxes, ha="right", va="top", fontsize=6.4, color="#222222",
             bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6))

    # Panel B: Conditional termination probability before vs after aggregation (Mandatory Spitaler-style curve)
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.16, y=1.06)
    c1h = cond[(cond["window_sec"] == 3600.0) & (cond["supported_both"])].sort_values("landmark_sec")
    c30 = cond[(cond["window_sec"] == 1800.0) & (cond["supported_both"])].sort_values("landmark_sec")
    c6h = cond[(cond["window_sec"] == 21600.0) & (cond["supported_both"])].sort_values("landmark_sec")

    # Secondary horizons thin muted lines for context, primary w=1h bold with 95% paired CI bands
    axB.plot(c30["landmark_sec"], 100.0 * c30["nat_p_term"], color=ps.COLOR_NATIVE, linestyle=":", marker="^", markersize=2.8, linewidth=0.95, alpha=0.65, label="Harmonized (w = 30 min)")
    axB.plot(c30["landmark_sec"], 100.0 * c30["rec_p_term"], color=ps.COLOR_RECON, linestyle=":", marker="^", markersize=2.8, linewidth=0.95, alpha=0.65, label="Daily recon (w = 30 min)")

    axB.errorbar(
        c1h["landmark_sec"], 100.0 * c1h["nat_p_term"],
        yerr=[100.0 * (c1h["nat_p_term"] - c1h["nat_ci_low"]), 100.0 * (c1h["nat_ci_high"] - c1h["nat_p_term"])],
        color=ps.COLOR_NATIVE, linestyle="-", marker="o", markersize=4.0, linewidth=1.6, capsize=2.2, label="Harmonized (w = 1 h; primary)",
    )
    axB.errorbar(
        c1h["landmark_sec"], 100.0 * c1h["rec_p_term"],
        yerr=[100.0 * (c1h["rec_p_term"] - c1h["rec_ci_low"]), 100.0 * (c1h["rec_ci_high"] - c1h["rec_p_term"])],
        color=ps.COLOR_RECON, linestyle="--", marker="s", markersize=3.8, linewidth=1.6, capsize=2.2, label="Daily recon (w = 1 h; primary)",
    )
    axB.plot(c6h["landmark_sec"], 100.0 * c6h["nat_p_term"], color=ps.COLOR_NATIVE, linestyle="-.", marker="v", markersize=2.8, linewidth=0.95, alpha=0.65, label="Harmonized (w = 6 h)")
    axB.plot(c6h["landmark_sec"], 100.0 * c6h["rec_p_term"], color=ps.COLOR_RECON, linestyle="-.", marker="v", markersize=2.8, linewidth=0.95, alpha=0.65, label="Daily recon (w = 6 h)")

    ps.apply_log_duration_axis(axB, ticks_sec=(30, 300, 1800, 7200, 43200), xlim=(22, 60000))
    axB.set_ylim(0, 126)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_xlabel("Elapsed duration landmark t (log scale)")
    axB.set_ylabel("Conditional termination P(T ≤ t+w | T > t) (%)")
    axB.set_title("Conditional termination across duration", loc="left", fontsize=8.4)
    axB.legend(loc="upper center", fontsize=5.9, ncol=2)

    # Panel C: Paired absolute percentage-point difference (Recon - Harmonized) across landmarks (CRITICAL)
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.16, y=1.06)
    axC.axhline(0.0, color="#333333", linestyle="-", linewidth=0.8)
    axC.errorbar(
        c1h["landmark_sec"], 100.0 * c1h["delta_p_rec_minus_nat"],
        yerr=[100.0 * (c1h["delta_p_rec_minus_nat"] - c1h["delta_ci_low"]), 100.0 * (c1h["delta_ci_high"] - c1h["delta_p_rec_minus_nat"])],
        color=ps.COLOR_POOLED, linestyle="-", marker="o", markersize=4.2, linewidth=1.5, capsize=2.4, label="ΔP (w = 1 h; 95% paired CI)",
    )
    axC.plot(c30["landmark_sec"], 100.0 * c30["delta_p_rec_minus_nat"], color="#5C768D", linestyle=":", marker="^", markersize=3.2, linewidth=1.1, label="ΔP (w = 30 min)")
    axC.plot(c6h["landmark_sec"], 100.0 * c6h["delta_p_rec_minus_nat"], color="#8C6BB1", linestyle="-.", marker="v", markersize=3.2, linewidth=1.1, label="ΔP (w = 6 h)")

    # Highlight t=5 min (300 s) landmark difference (-37.1 pp)
    r5 = c1h[c1h["landmark_sec"] == 300.0].iloc[0]
    axC.annotate(
        f"5 min: {100*r5['delta_p_rec_minus_nat']:+.1f} pp\n(20.0% vs 57.1%)",
        xy=(300.0, 100.0 * r5["delta_p_rec_minus_nat"]),
        xytext=(1500.0, -56.0),
        fontsize=6.8,
        color="#111111",
        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8),
    )
    ps.apply_log_duration_axis(axC, ticks_sec=(30, 300, 1800, 7200, 43200), xlim=(22, 60000))
    axC.set_ylim(-76, 18)
    axC.set_xlabel("Elapsed duration landmark t (log scale)")
    axC.set_ylabel("ΔP (Daily recon − Harmonized, pp)")
    axC.set_title("Paired percentage-point difference ΔP", loc="left", fontsize=8.4)
    axC.legend(loc="lower right", fontsize=6.4)
    # Compact landmark at-risk strip
    sub_ar = c1h[c1h["landmark_sec"].isin([30, 300, 1800, 3600, 21600, 43200])]
    ar_s = "At risk [Nat/Rec]: " + " | ".join(
        f"{ps.format_duration_tick(r.landmark_sec)}:{int(r.nat_n_at_risk)}/{int(r.rec_n_at_risk)}" for r in sub_ar.itertuples(index=False)
    )
    axC.text(0.0, -0.24, ar_s, transform=axC.transAxes, fontsize=6.1, color="#444444", ha="left", va="top")

    # Panel D: Model-implied normalized frailty-adjusted Weibull hazards h(t)/h(1h)
    axD = fig.add_subplot(gs[1, 1])
    ps.add_panel_label(axD, "D", x=-0.16, y=1.06)
    t_grid = np.geomspace(30.0, 86400.0, 300)
    k_nat = float(prim["native_frailty_k"])
    k_rec = float(prim["recon_frailty_k"])
    axD.plot(t_grid, (t_grid / 3600.0) ** (k_nat - 1.0), color=ps.COLOR_NATIVE, linestyle="-", linewidth=1.7,
             label=f"Harmonized AF runs (k = {k_nat:.3f})")
    axD.plot(t_grid, (t_grid / 3600.0) ** (k_rec - 1.0), color=ps.COLOR_RECON, linestyle="--", linewidth=1.7,
             label=f"Daily aggregation (k = {k_rec:.3f}; CI 0.905–1.224)")
    axD.axhline(1.0, color="#555555", linestyle=":", linewidth=1.2, label="Constant-hazard reference (k = 1)")
    axD.set_yscale("log")
    ps.apply_log_duration_axis(axD, ticks_sec=(30, 300, 3600, 21600, 86400), xlim=(25, 95000))
    axD.set_xlabel("Duration scale (log scale)")
    axD.set_ylabel("Model-implied normalized hazard h(t) / h(1 h)")
    axD.set_title("Model-implied Weibull hazard shape", loc="left", fontsize=8.4)
    axD.legend(loc="upper right", fontsize=6.6)
    axD.text(
        0.04, 0.08,
        f"Paired frailty Δk = +{float(prim['delta_frailty_k']):.3f}\n"
        f"(95% CI +{float(prim['delta_frailty_k_ci_lo']):.3f} to +{float(prim['delta_frailty_k_ci_hi']):.3f}; n = 173 pts)\n"
        f"Note: Recon 95% CI includes k = 1.0.",
        transform=axD.transAxes, fontsize=6.8, color="#111111", ha="left", va="bottom",
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6),
    )

    cap = (
        "Figure 4. Effect of daily AF aggregation on episode survival and conditional termination dynamics on matched observation support "
        "(173 patients, 214 recording-aligned windows, 2,195 harmonized AF runs, 210 daily-burden reconstructions). "
        "Because episodes crossing recording boundaries are excluded to enforce identical observation support, Panels A–C represent completed-duration "
        "distributions rather than unbiased right-censored natural history. A, Completed-duration survival step curves before (dark blue) and after (vermilion) "
        "daily aggregation with patient-clustered 95% bootstrap confidence bands. B, Empirical conditional termination probability P(T ≤ t + w | T > t) across "
        "elapsed landmarks t from 30 s to 12 h (suppressed where <20 episodes or <10 patients remain at risk) for w = 1 h (primary, 95% paired bootstrap CIs) "
        "and companion horizons w = 30 min and 6 h. Note that reconstructed time represents summed daily AF exposure rather than an uninterrupted atrial event. "
        "C, Paired absolute percentage-point difference (daily reconstruction minus harmonized) across landmarks; at 5 min, 1-h conditional termination falls by "
        "-37.1 percentage points (20.0% vs 57.1%, 95% CI -45.6 to -27.7). D, Model-implied normalized shared-gamma-frailty Weibull hazard h(t)/h(1 h); "
        "daily aggregation increases k from 0.604 to 1.027 (Δk = +0.423, 95% CI +0.283 to +0.614), with aggregated CI (0.905–1.224) spanning constant hazard (k = 1)."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F04_matched_survival_steps.csv",
        ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv",
        ps.SOURCE_DATA_DIR / "F04_matched_clipped_support_check.csv",
        ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv",
    ]
    ps.save_pub_figure(fig, "main", "F04_paired_aggregation_termination_dynamics", cap, src, "scripts/02_generate_main_figures.py", "Matched observation support: 173 pts, 214 windows, 2,195 runs vs 210 recon", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F05 — Comparison With Published Spitaler et al. Results
# ---------------------------------------------------------------------------
def make_f05() -> None:
    sp = pd.read_csv(ps.SOURCE_DATA_DIR / "F05_spitaler_table3_published.csv")
    sg = pd.read_csv(ps.RUN_DIR / "aim1/table1_spitaler_grid.csv")
    rem = pd.read_csv(ps.SOURCE_DATA_DIR / "F05_expected_remaining_duration.csv")
    risk = pd.read_csv(ps.SOURCE_DATA_DIR / "F03_km_at_risk_table.csv")

    w_mm, h_mm = 178.0, 152.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.34)

    # Panel A: Published Spitaler Table 3 24-h conditional probabilities (1 h to 7 d)
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    axA.errorbar(
        sp["threshold_h"], 100.0 * sp["p_24h"],
        yerr=[100.0 * (sp["p_24h"] - sp["ci_low"]), 100.0 * (sp["ci_high"] - sp["p_24h"])],
        color=ps.COLOR_SPITALER, linestyle="--", marker="D", markersize=3.8, linewidth=1.5, capsize=2.2,
        label="Spitaler et al. (2026) Table 3 (pacemaker, n=7,002)",
    )
    axA.set_xscale("log")
    axA.set_xlim(0.85, 200)
    axA.set_xticks([1, 2, 6, 12, 24, 72, 168])
    axA.set_xticklabels(["1h", "2h", "6h", "12h", "1d", "3d", "7d"])
    axA.set_ylim(0, 104)
    axA.set_xlabel("Elapsed duration landmark (pacemaker)")
    axA.set_ylabel("24-h conditional termination P (%)")
    axA.set_title("Published Spitaler et al. Table 3", loc="left", fontsize=8.4)
    axA.legend(loc="upper right", fontsize=6.6)
    axA.text(0.04, 0.06, "Raw tabulated Table 3 estimates + 95% CIs\n(LOESS curve from Fig 3B not digitized)",
             transform=axA.transAxes, fontsize=6.6, color="#444444", ha="left", va="bottom")

    # Panel B: Supported cohort-specific Holter 24-h conditional probabilities (NO 7-d extrapolation!)
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.14, y=1.06)
    # Show published Spitaler up to 12h/24h dashed reference + supported Holter points (not suppressed)
    sp12 = sp[sp["threshold_h"] <= 24]
    axB.plot(sp12["threshold_h"], 100.0 * sp12["p_24h"], color=ps.COLOR_SPITALER, linestyle="--", marker="D", markersize=3.0, linewidth=1.2, alpha=0.75, label="Spitaler Table 3 (1 h–1 d ref)")
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = sg[(sg["cohort"] == coh) & (~sg["suppressed_lt20"].astype(bool))].sort_values("threshold_h")
        if sub.empty:
            continue
        col = ps.COHORT_COLORS[coh]
        mk = ps.COHORT_MARKERS[coh]
        ls = "-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh]
        axB.errorbar(
            sub["threshold_h"], 100.0 * sub["p_term_km"],
            yerr=[100.0 * (sub["p_term_km"] - sub["km_boot_ci_low"]), 100.0 * (sub["km_boot_ci_high"] - sub["p_term_km"])],
            color=col, linestyle=ls, marker=mk, markersize=3.8, linewidth=1.3, capsize=2.0, label=f"{ps.COHORT_LABELS[coh]} (KM)",
        )
    axB.set_xscale("log")
    axB.set_xlim(0.85, 28)
    axB.set_xticks([1, 2, 4, 6, 12, 24])
    axB.set_xticklabels(["1h", "2h", "4h", "6h", "12h", "24h (suppr.)"])
    axB.set_ylim(0, 105)
    axB.set_xlabel("Elapsed AF episode duration (h; suppressed if n < 20)")
    axB.set_ylabel("24-h conditional termination P (%)")
    axB.set_title("Holter 24-h KM termination (supported range only)", loc="left", fontsize=8.6)
    axB.legend(loc="lower left", fontsize=6.6)

    # Panel C: Expected remaining AF duration Median(T - t | T > t) via KM
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.14, y=1.06)
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = rem[(rem["cohort"] == coh) & (~rem["suppressed_lt20"]) & (rem["estimable"]) & (rem["landmark_sec"] >= 3600.0)].sort_values("landmark_sec")
        if sub.empty:
            continue
        col = ps.COHORT_COLORS[coh]
        mk = ps.COHORT_MARKERS[coh]
        ls = "-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh]
        med_h = sub["median_remaining_sec"] / 3600.0
        lo_h = sub["ci_low_sec"] / 3600.0
        hi_h = sub["ci_high_sec"] / 3600.0
        axC.errorbar(
            sub["landmark_sec"] / 3600.0, med_h,
            yerr=[med_h - lo_h, hi_h - med_h],
            color=col, linestyle=ls, marker=mk, markersize=3.8, linewidth=1.35, capsize=2.0, label=ps.COHORT_LABELS[coh],
        )
    axC.set_xscale("log")
    axC.set_yscale("log")
    axC.set_xlim(0.85, 16)
    axC.set_xticks([1, 2, 3, 4, 6, 12])
    axC.set_xticklabels(["1h", "2h", "3h", "4h", "6h", "12h"])
    axC.set_xlabel("Elapsed AF duration t (hours)")
    axC.set_ylabel("KM median remaining duration (h, log)")
    axC.set_title("KM median residual AF duration", loc="left", fontsize=8.4)
    axC.legend(loc="upper left", fontsize=6.6)

    # Panel D: Observation support comparison (Episodes at risk across 1h to 7d)
    axD = fig.add_subplot(gs[1, 1])
    ps.add_panel_label(axD, "D", x=-0.16, y=1.06)
    axD.plot(sp["threshold_h"], sp["n_at_risk"], color=ps.COLOR_SPITALER, linestyle="--", marker="D", markersize=3.5, linewidth=1.5, label="Spitaler pacemaker (251 pts)")
    for coh in ["POOLED", "IRIDIA", "SHDB", "LTAFDB"]:
        sub_r = risk[(risk["cohort"] == coh) & (risk["landmark_sec"] >= 3600.0)].sort_values("landmark_sec")
        sub_r = sub_r[sub_r["n_episodes_at_risk"] > 0]
        axD.plot(sub_r["landmark_sec"] / 3600.0, sub_r["n_episodes_at_risk"], color=ps.COHORT_COLORS[coh],
                 linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
                 marker=ps.COHORT_MARKERS[coh], markersize=3.4, linewidth=1.3, label=f"{ps.COHORT_LABELS[coh]} episodes")
    axD.axhline(20, color="#991B1B", linestyle=":", linewidth=0.95, label="Minimum support threshold (n = 20)")
    axD.set_xscale("log")
    axD.set_yscale("log")
    axD.set_xlim(0.85, 200)
    axD.set_ylim(2, 18000)
    axD.set_xticks([1, 2, 6, 12, 24, 72, 168])
    axD.set_xticklabels(["1h", "2h", "6h", "12h", "1d", "3d", "7d"])
    axD.set_xlabel("Elapsed AF duration landmark (log scale)")
    axD.set_ylabel("Episodes remaining at risk (log scale)")
    axD.set_title("Observation support across modalities", loc="left", fontsize=8.4)
    axD.legend(loc="upper right", fontsize=5.9)

    cap = (
        "Figure 5. Methodological and numerical comparison against published pacemaker daily-burden results (Spitaler et al., Heart Rhythm 2026). "
        "Because device populations (pacemaker vs Holter), episode reconstruction methods, and monitoring horizons differ, cross-study differences "
        "should not be interpreted as causal effects of recording resolution alone. A, Exact published Spitaler Table 3 conditional 24-h termination "
        "probabilities from 1 h to 7 d with 95% CIs. B, Cohort-specific Holter Kaplan–Meier 24-h conditional termination probabilities plotted strictly "
        "at supported landmarks (≥20 runs and ≥10 patients at risk; 24-h Holter landmark suppressed because only 7 IRIDIA-AF runs reached 24 h). "
        "C, Right-censored KM conditional median remaining AF duration Median(T − t | T > t) across supported Holter landmarks with patient-clustered "
        "95% bootstrap CIs. D, Number of episodes remaining at risk from 1 h to 7 d, illustrating why ambulatory Holter support vanishes beyond 12–24 h."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F05_spitaler_table3_published.csv",
        ps.SOURCE_DATA_DIR / "F05_expected_remaining_duration.csv",
        ps.RUN_DIR / "aim1/table1_spitaler_grid.csv",
        ps.SOURCE_DATA_DIR / "F03_km_at_risk_table.csv",
    ]
    ps.save_pub_figure(fig, "main", "F05_spitaler_external_comparison", cap, src, "scripts/02_generate_main_figures.py", "Spitaler et al. Table 3 vs 4,337 known-onset Holter AF runs", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F06 — Termination Hazard and Patient-Level Heterogeneity
# ---------------------------------------------------------------------------
def make_f06() -> None:
    hp = pd.read_csv(ps.RUN_DIR / "aim1/hazard_profile.csv")
    mc = pd.read_csv(ps.RUN_DIR / "aim1/model_comparison_frailty.csv")
    mr = pd.read_csv(ps.RUN_DIR / "aim1/weibull_shape_vs_min_run.csv")
    pt = pd.read_csv(ps.SOURCE_DATA_DIR / "F09_patient_episode_counts.csv")

    w_mm, h_mm = 178.0, 155.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.52)

    # Panel A: Piecewise-exponential frailty hazard per hour
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    pw = hp[(hp["estimator"] == "piecewise_exp_frailty") & (~hp["suppressed_lt20"].astype(bool))].copy()
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = pw[pw["cohort"] == coh].sort_values("mid_sec")
        col = ps.COHORT_COLORS[coh]
        mk = ps.COHORT_MARKERS[coh]
        axA.errorbar(
            sub["mid_sec"], sub["hazard_per_hour"],
            yerr=[sub["hazard_per_hour"] - sub["hazard_ci_lo"] * 3600.0, sub["hazard_ci_hi"] * 3600.0 - sub["hazard_per_hour"]],
            color=col, marker=mk, markersize=3.5, linewidth=1.3, capsize=1.8,
            linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
            label=ps.COHORT_LABELS[coh],
        )
    axA.set_yscale("log")
    ps.apply_log_duration_axis(axA, ticks_sec=(15, 60, 300, 3600, 21600, 86400), xlim=(10, 100000))
    axA.set_xlabel("Elapsed duration midpoint (log)")
    axA.set_ylabel("Termination hazard rate (events / h)")
    axA.set_title("Piecewise-exp gamma-frailty hazard", loc="left", fontsize=8.4)
    axA.legend(loc="lower left", fontsize=6.4)

    # Panel B: Frailty vs unadjusted Weibull shape forest plot
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.22, y=1.06)
    strata = [
        ("IRIDIA_primary_PAF", "IRIDIA-AF\n(n=364, 143 pts)"),
        ("SHDB_all", "SHDB-AF\n(n=729, 65 pts)"),
        ("LTAFDB_harmonized", "LTAFDB\n(n=3,244, 60 pts)"),
        ("POOLED_all", "Pooled\n(n=4,337, 268 pts)"),
    ]
    y_pos = np.arange(len(strata))[::-1]
    axB.axvline(1.0, color="#444444", linestyle=":", linewidth=1.0)
    for yi, (st, lbl) in zip(y_pos, strata):
        r = mc[mc["stratum"] == st].iloc[0]
        axB.scatter([r["unfrailty_wb_k"]], [yi + 0.14], marker="o", s=26, facecolor="#FFFFFF", edgecolor="#555555", lw=1.2, zorder=4, label="Without frailty" if yi == 3 else "")
        kf, lo, hi = float(r["frailty_wb_k"]), float(r["frailty_wb_k_ci_lo"]), float(r["frailty_wb_k_ci_hi"])
        axB.errorbar([kf], [yi - 0.14], xerr=[[kf - lo], [hi - kf]], fmt="D", markersize=4.3, color=ps.COLOR_NATIVE, ecolor=ps.COLOR_NATIVE, lw=1.4, capsize=2.5, zorder=5, label="Gamma-frailty" if yi == 3 else "")
        axB.text(hi + 0.025, yi - 0.14, f"{kf:.3f} [{lo:.3f}–{hi:.3f}]", ha="left", va="center", fontsize=6.3, color=ps.COLOR_NATIVE)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([s[1] for s in strata], fontsize=7.0)
    axB.set_xlim(0.15, 1.18)
    axB.set_xlabel("Weibull shape k (k < 1 declining)")
    axB.set_title("Weibull k: unadjusted vs frailty", loc="left", fontsize=8.4)
    axB.legend(loc="lower left", fontsize=6.4)

    # Panel C: Delayed-entry minimum duration sensitivity (30s to 1h)
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.15, y=1.06)
    axC.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0, label="Constant hazard (k = 1)")
    mr_sub = mr[mr["min_run_sec"].isin([0.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0])].copy()
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = mr_sub[mr_sub["cohort"] == coh].sort_values("min_run_sec")
        x_s = sub["min_run_sec"].replace(0.0, 10.0)
        col = ps.COHORT_COLORS[coh]
        axC.errorbar(
            x_s, sub["shape_k_left_trunc"],
            yerr=[sub["shape_k_left_trunc"] - sub["shape_ci_lo_left_trunc"], sub["shape_ci_hi_left_trunc"] - sub["shape_k_left_trunc"]],
            color=col, marker=ps.COHORT_MARKERS[coh], markersize=3.5, linewidth=1.25, capsize=1.8,
            linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
            label=ps.COHORT_LABELS[coh],
        )
    axC.set_xscale("log")
    axC.set_xticks([10, 30, 60, 120, 300, 600, 1800, 3600])
    axC.set_xticklabels(["0s", "30s", "1m", "2m", "5m", "10m", "30m", "1h"])
    axC.set_xlim(8, 4500)
    axC.set_ylim(0, 1.65)
    axC.set_xlabel("Left-truncation minimum-duration threshold (t_min)")
    axC.set_ylabel("Left-truncated frailty Weibull k (95% CI)")
    axC.set_title("Minimum-duration delayed-entry sensitivity", loc="left", fontsize=8.6)
    axC.legend(loc="upper left", fontsize=6.6, ncol=2)

    # Panel D: Patient-level episode duration quantile distributions (>=3 runs per patient)
    axD = fig.add_subplot(gs[1, 1])
    ps.add_panel_label(axD, "D", x=-0.15, y=1.06)
    pt3 = pt[pt["n_known_runs"] >= 3].copy()
    x_offset = 0
    xt_pos, xt_lbl = [], []
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        sub = pt3[pt3["cohort"] == coh].sort_values("median_dur_sec").reset_index(drop=True)
        xs = np.arange(len(sub)) + x_offset
        col = ps.COHORT_COLORS[coh]
        axD.vlines(xs, sub["q25_dur_sec"], sub["q75_dur_sec"], color=col, alpha=0.45, linewidth=0.9)
        axD.scatter(xs, sub["median_dur_sec"], color=col, s=7, zorder=4, label=f"{ps.COHORT_LABELS[coh]} (n={len(sub)} pts)")
        xt_pos.append(x_offset + len(sub) / 2.0)
        xt_lbl.append(f"{ps.COHORT_LABELS[coh]}\n(n={len(sub)})")
        x_offset += len(sub) + 4
        if coh != "LTAFDB":
            axD.axvline(x_offset - 2, color="#D1D5DB", linestyle="--", linewidth=0.8)
    axD.set_yscale("log")
    axD.set_yticks([5, 30, 300, 3600, 21600, 86400])
    axD.set_yticklabels(["5s", "30s", "5m", "1h", "6h", "24h"])
    axD.set_xticks(xt_pos)
    axD.set_xticklabels(xt_lbl, fontsize=7.5)
    axD.set_ylabel("Patient episode duration (median & IQR, log)")
    axD.set_title("Patient-level heterogeneity (≥3 runs/patient)", loc="left", fontsize=8.6)

    cap = (
        "Figure 6. Termination hazard shapes, gamma-frailty adjustment, delayed-entry sensitivity, and descriptive patient-level duration heterogeneity. "
        "A, Piecewise-exponential shared-gamma-frailty hazard per hour across elapsed duration intervals (log-log axes; intervals with <20 episodes suppressed). "
        "B, Comparison of unadjusted Weibull shape parameter k versus shared-gamma-frailty Weibull k across cohorts and the pooled Holter cohort (k < 1 persists). "
        "C, Delayed-entry sensitivity conditioning on survival past minimum thresholds from 30 s to 1 h using the verified left-truncated gamma-frailty likelihood. "
        "D, Descriptive patient-specific median and interquartile AF run durations among patients contributing ≥3 known-onset runs, sorted within cohort; "
        "these distributions quantify observational dispersion rather than validated biological frailty phenotypes."
    )
    src = [
        ps.RUN_DIR / "aim1/hazard_profile.csv",
        ps.RUN_DIR / "aim1/model_comparison_frailty.csv",
        ps.RUN_DIR / "aim1/weibull_shape_vs_min_run.csv",
        ps.SOURCE_DATA_DIR / "F09_patient_episode_counts.csv",
    ]
    ps.save_pub_figure(fig, "main", "F06_duration_dependence_and_patient_heterogeneity", cap, src, "scripts/02_generate_main_figures.py", "4,337 known-onset AF runs across 268 patients", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F07 — Robustness Forest Plot of Paired Aggregation Effect (Delta k)
# ---------------------------------------------------------------------------
def make_f07() -> None:
    pb = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    cov = pd.read_csv(ps.RUN_DIR / "aim2/coverage_sensitivity_aggregation.csv")
    clip = pd.read_csv(ps.SOURCE_DATA_DIR / "F04_matched_clipped_support_check.csv")

    prim = pb[(pb["rhythm_tier"] == "harmonized_annotation") & (pb["cohort"] == "POOLED")].iloc[0]
    cov95 = cov[(cov["coverage_filter"] == "cov_ge_95pct") & (cov["cohort"] == "POOLED")].iloc[0]
    cov99 = cov[(cov["coverage_filter"] == "cov_ge_99pct") & (cov["cohort"] == "POOLED")].iloc[0]
    nonsin = pb[(pb["rhythm_tier"] == "continuity_nonsinus_gaps") & (pb["cohort"] == "POOLED")].iloc[0]
    exnorm = pb[(pb["rhythm_tier"] == "continuity_except_normal") & (pb["cohort"] == "POOLED")].iloc[0]
    min6 = pb[(pb["rhythm_tier"] == "harmonized_annotation_min360s_lt") & (pb["cohort"] == "POOLED")].iloc[0]
    wc_ir = pb[(pb["rhythm_tier"] == "wall_clock_spitaler") & (pb["cohort"] == "IRIDIA")].iloc[0]
    cl_2195 = clip[clip["spec"] == "clipped_to_included_days_2195"].iloc[0]
    ex_2191 = clip[clip["spec"] == "exclude_4_trailing_runs_2191"].iloc[0]

    # Build structured forest rows: (group, label, n_pts, n_nat, n_rec, est, lo, hi)
    rows = [
        ("Primary", "Primary pooled frailty analysis", int(prim["n_patients"]), int(prim["n_native_runs"]), int(prim["n_recon_episodes"]), float(prim["delta_frailty_k"]), float(prim["delta_frailty_k_ci_lo"]), float(prim["delta_frailty_k_ci_hi"])),
        ("Estimator", "Without frailty (unadjusted Weibull)", int(prim["n_patients"]), int(prim["n_native_runs"]), int(prim["n_recon_episodes"]), float(prim["delta_unfrailty_k"]), float(prim["delta_unfrailty_k_ci_lo"]), float(prim["delta_unfrailty_k_ci_hi"])),
        ("Sensitivity", "≥95% known-rhythm coverage", int(cov95["n_patients"]), int(cov95["n_native_runs"]), int(cov95["n_recon_episodes"]), float(cov95["delta_frailty_k"]), float(cov95["delta_frailty_k_ci_lo"]), float(cov95["delta_frailty_k_ci_hi"])),
        ("Sensitivity", "≥99% known-rhythm coverage", int(cov99["n_patients"]), int(cov99["n_native_runs"]), int(cov99["n_recon_episodes"]), float(cov99["delta_frailty_k"]), float(cov99["delta_frailty_k_ci_lo"]), float(cov99["delta_frailty_k_ci_hi"])),
        ("Sensitivity", "Continuity across non-sinus gaps", int(nonsin["n_patients"]), int(nonsin["n_native_runs"]), int(nonsin["n_recon_episodes"]), float(nonsin["delta_frailty_k"]), float(nonsin["delta_frailty_k_ci_lo"]), float(nonsin["delta_frailty_k_ci_hi"])),
        ("Sensitivity", "Continuity except confirmed normal", int(exnorm["n_patients"]), int(exnorm["n_native_runs"]), int(exnorm["n_recon_episodes"]), float(exnorm["delta_frailty_k"]), float(exnorm["delta_frailty_k_ci_lo"]), float(exnorm["delta_frailty_k_ci_hi"])),
        ("Sensitivity", "Clipped trailing-day support (point)", int(cl_2195["n_patients"]), int(cl_2195["n_runs"]), int(cl_2195["n_recon"]), float(cl_2195["delta_k"]), np.nan, np.nan),
        ("Sensitivity", "Exclude 4 trailing-day runs (point)", int(ex_2191["n_patients"]), int(ex_2191["n_runs"]), int(ex_2191["n_recon"]), float(ex_2191["delta_k"]), np.nan, np.nan),
        ("Sensitivity", "Minimum 6-min duration (inconclusive)", int(min6["n_patients"]), int(min6["n_native_runs"]), int(min6["n_recon_episodes"]), float(min6["delta_frailty_k"]), float(min6["delta_frailty_k_ci_lo"]), float(min6["delta_frailty_k_ci_hi"])),
        ("Frame", "IRIDIA wall-clock calendar (≥36 h)", int(wc_ir["n_patients"]), int(wc_ir["n_native_runs"]), int(wc_ir["n_recon_episodes"]), float(wc_ir["delta_frailty_k"]), float(wc_ir["delta_frailty_k_ci_lo"]), float(wc_ir["delta_frailty_k_ci_hi"])),
    ]

    w_mm, h_mm = 178.0, 108.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.04)

    ax_lbl = fig.add_subplot(gs[0, 0])
    ax_plt = fig.add_subplot(gs[0, 1])

    y_coords = np.array([10.0, 8.6, 7.2, 6.2, 5.2, 4.2, 3.2, 2.2, 1.2, -0.2])
    ax_lbl.set_xlim(0, 100)
    ax_lbl.set_ylim(-1.0, 11.4)
    ax_lbl.axis("off")

    ax_lbl.text(0, 10.9, "Analysis specification", fontsize=7.6, fontweight="bold", ha="left", va="bottom")
    ax_lbl.text(76, 10.9, "Pts", fontsize=7.6, fontweight="bold", ha="right", va="bottom")
    ax_lbl.text(88, 10.9, "Nat", fontsize=7.6, fontweight="bold", ha="right", va="bottom")
    ax_lbl.text(99, 10.9, "Rec", fontsize=7.6, fontweight="bold", ha="right", va="bottom")
    ax_lbl.plot([0, 100], [10.6, 10.6], color="#222222", lw=0.8)

    # Visual separators between Primary / Estimator / Sensitivity / Frame
    for sep_y in [9.3, 7.9, 0.5]:
        ax_lbl.plot([0, 100], [sep_y, sep_y], color="#D1D5DB", lw=0.7)
        ax_plt.axhline(sep_y, color="#D1D5DB", lw=0.7)

    ax_plt.axvline(0.0, color="#222222", linestyle="--", lw=1.0, zorder=2)
    for y, (grp, lbl, npts, nnat, nrec, est, lo, hi) in zip(y_coords, rows):
        fw = "bold" if grp == "Primary" else "normal"
        ax_lbl.text(0, y, lbl, fontsize=7.1, fontweight=fw, va="center", ha="left", color="#111111")
        ax_lbl.text(76, y, f"{npts}", fontsize=7.1, fontweight=fw, va="center", ha="right", color="#222222")
        ax_lbl.text(88, y, f"{nnat:,}", fontsize=7.1, fontweight=fw, va="center", ha="right", color="#222222")
        ax_lbl.text(99, y, f"{nrec}", fontsize=7.1, fontweight=fw, va="center", ha="right", color="#222222")

        # Uniform neutral dark slate/blue styling (no significance red/green coding!)
        col = ps.COLOR_NATIVE if grp == "Primary" else ("#374151" if np.isfinite(lo) else "#6B7280")
        mk = "D" if grp == "Primary" else ("o" if np.isfinite(lo) else "s")
        if np.isfinite(lo) and np.isfinite(hi):
            ax_plt.errorbar([est], [y], xerr=[[est - lo], [hi - est]], fmt=mk, markersize=4.5, color=col, ecolor=col, lw=1.35, capsize=2.3, zorder=5)
            txt = f"{est:+.3f} ({lo:+.3f} to {hi:+.3f})"
        else:
            ax_plt.scatter([est], [y], marker=mk, s=22, color=col, zorder=5)
            txt = f"{est:+.3f} (point est.)"
        ax_plt.text(1.32, y, txt, fontsize=7.1, fontweight=fw, va="center", ha="left", color="#111111")

    ax_plt.set_ylim(-1.0, 11.4)
    ax_plt.set_xlim(-0.15, 2.05)
    ax_plt.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax_plt.set_yticks([])
    ax_plt.spines["left"].set_visible(False)
    ax_plt.set_xlabel("Paired Weibull-shape change Δk (daily reconstruction − harmonized)")
    ax_plt.text(1.32, 10.9, "Δk (95% patient-bootstrap CI)", fontsize=7.8, fontweight="bold", ha="left", va="bottom")
    ax_plt.plot([0.0, 2.04], [10.6, 10.6], color="#222222", lw=0.8)

    cap = (
        "Figure 7. Robustness of the paired Weibull-shape shift Δk = k_reconstructed − k_harmonized across sensitivity analyses, "
        "alternative interruption definitions, estimator specification, and calendar-day reconstruction. All paired 95% confidence intervals "
        "were estimated via 300 patient-clustered bootstrap resamples. Across primary pooled analysis (Δk = +0.423, 95% CI +0.283 to +0.614), "
        "unadjusted estimation (+0.582), ≥95%/≥99% coverage restrictions, non-sinus/except-normal rhythm-continuity models, trailing-day clipped-support checks, "
        "and IRIDIA-AF wall-clock calendar reconstruction (+0.606), point estimates remained consistently positive. Restricting to runs ≥6 min with "
        "left-truncated frailty attenuated the effect and included zero (+0.162, 95% CI -0.016 to +0.393)."
    )
    src = [
        ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv",
        ps.RUN_DIR / "aim2/coverage_sensitivity_aggregation.csv",
        ps.SOURCE_DATA_DIR / "F04_matched_clipped_support_check.csv",
    ]
    ps.save_pub_figure(fig, "main", "F07_aggregation_sensitivity_forest", cap, src, "scripts/02_generate_main_figures.py", "Matched Holter cohorts and prespecified sensitivity strata", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F08 — Cumulative Exposure vs Longest Uninterrupted Annotated Run
# ---------------------------------------------------------------------------
def make_f08() -> None:
    win = pd.read_csv(ps.SOURCE_DATA_DIR / "F08_window_level_exposure_vs_maxrun.csv")
    td = pd.read_csv(ps.RUN_DIR / "aim2/threshold_disagreement.csv")
    cov_t = pd.read_csv(ps.RUN_DIR / "aim2/coverage_sensitivity_threshold.csv")

    w_mm, h_mm = 178.0, 152.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.48)

    # Panel A: Scatter across 383 complete 24-h windows (sum_AF vs max_run)
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.15, y=1.06)
    axA.plot([0, 24.5], [0, 24.5], color="#333333", linestyle="-", linewidth=1.0, label="Identity (longest = cumulative)")
    axA.axvline(6.0, color="#6B7280", linestyle=":", linewidth=0.9)
    axA.axhline(6.0, color="#6B7280", linestyle=":", linewidth=0.9)
    axA.axvline(1.0, color="#9CA3AF", linestyle=":", linewidth=0.75)
    axA.axhline(1.0, color="#9CA3AF", linestyle=":", linewidth=0.75)
    # Shaded discordance quadrant (sum >= 6h, max < 6h)
    axA.add_patch(mpatches.Rectangle((6.0, 0.0), 18.5, 6.0, facecolor="#FDE8E4", edgecolor="none", alpha=0.55, zorder=1))

    non_dis = win[~win["discordant_6h"]]
    dis = win[win["discordant_6h"]]
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        s_nd = non_dis[non_dis["cohort"] == coh]
        axA.scatter(s_nd["sum_af_sec"] / 3600.0, s_nd["max_run_sec"] / 3600.0,
                    s=14, color=ps.COHORT_COLORS[coh], alpha=0.45, edgecolors="none", zorder=3)
    axA.scatter(dis["sum_af_sec"] / 3600.0, dis["max_run_sec"] / 3600.0,
                s=26, color=ps.COLOR_RECON, marker="D", edgecolors="#111111", linewidths=0.5, zorder=5,
                label="Discordant ≥6 h daily (<6 h run; n=25/142)")

    axA.set_xlim(-0.3, 24.5)
    axA.set_ylim(-0.3, 24.5)
    axA.set_xticks([0, 1, 6, 12, 18, 24])
    axA.set_yticks([0, 1, 6, 12, 18, 24])
    axA.set_xlabel("Cumulative 24-h AF exposure A_W (hours)")
    axA.set_ylabel("Longest uninterrupted AF run L_W (hours)")
    axA.set_title("383 complete 24-h windows (267 pts; L_W ≤ A_W)", loc="left", fontsize=8.6)
    axA.legend(loc="upper left", fontsize=6.6)
    axA.text(15.5, 4.3, "Discordant region:\nA_W ≥ 6 h, L_W < 6 h\n(25 / 142 = 17.6%)",
             fontsize=6.6, color="#7F1D1D", ha="center", va="center",
             bbox=dict(boxstyle="square,pad=0.2", fc="#FFFFFF", ec="none", alpha=0.82), zorder=4)

    # Panel B: Cohort-specific 6-h threshold discordance horizontal CI plot
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.22, y=1.06)
    sub6 = td[(td["rhythm_tier"] == "harmonized_annotation") & (td["threshold_sec"] == 21600)]
    st_list = [
        ("IRIDIA", "IRIDIA-AF (PAF)"),
        ("SHDB", "SHDB-AF (All)"),
        ("SHDB_PAF", "SHDB-AF (PAF subgrp)"),
        ("LTAFDB", "LTAFDB"),
        ("POOLED", "Pooled Holter"),
    ]
    yp = np.arange(len(st_list))[::-1]
    for y, (st, lbl) in zip(yp, st_list):
        r = sub6[sub6["stratum"] == st].iloc[0]
        p = 100.0 * r["prop_daily_ge_T_disagree_win"]
        lo = 100.0 * r["prop_daily_ge_T_disagree_win_ci_lo"]
        hi = 100.0 * r["prop_daily_ge_T_disagree_win_ci_hi"]
        col = ps.COLOR_POOLED if st == "POOLED" else ps.COHORT_COLORS.get(st, ps.COLOR_SHDB)
        mk = "D" if st == "POOLED" else ("s" if "subgrp" in lbl else "o")
        axB.errorbar([p], [y], xerr=[[p - lo], [hi - p]], fmt=mk, markersize=4.5, color=col, ecolor=col, lw=1.4, capsize=2.4)
        axB.text(hi + 1.5, y, f"{p:.1f}% ({int(r['n_windows_disagree'])}/{int(r['n_windows_daily_ge_T'])})", va="center", ha="left", fontsize=6.8, color="#111111")
    axB.set_yticks(yp)
    axB.set_yticklabels([s[1] for s in st_list], fontsize=7.0)
    axB.set_xlim(0, 62)
    axB.set_xlabel("Discordant ≥6-h daily windows (%)")
    axB.set_title("Six-hour discordance across cohorts", loc="left", fontsize=8.4)
    axB.axhline(0.5, color="#D1D5DB", lw=0.8)

    # Panel C: Threshold sensitivity across 30s, 6m, 1h, 6h, 24h (actual denominators)
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.18, y=1.06)
    t_pool = td[(td["rhythm_tier"] == "harmonized_annotation") & (td["stratum"] == "POOLED")].sort_values("threshold_sec")
    thr_lbls = {30: "30 s", 360: "6 min", 3600: "1 h", 21600: "6 h", 86400: "24 h"}
    xc = np.arange(len(t_pool))
    p_c = 100.0 * t_pool["prop_daily_ge_T_disagree_win"].to_numpy()
    lo_c = 100.0 * t_pool["prop_daily_ge_T_disagree_win_ci_lo"].to_numpy()
    hi_c = 100.0 * t_pool["prop_daily_ge_T_disagree_win_ci_hi"].to_numpy()
    axC.errorbar(xc, p_c, yerr=[p_c - lo_c, hi_c - p_c], fmt="o", markersize=4.8, color=ps.COLOR_NATIVE, ecolor=ps.COLOR_NATIVE, lw=1.45, capsize=2.5)
    for xi, r in zip(xc, t_pool.itertuples(index=False)):
        axC.text(xi, 100.0 * r.prop_daily_ge_T_disagree_win_ci_hi + 1.2,
                 f"{int(r.n_windows_disagree)}/{int(r.n_windows_daily_ge_T)}\n({100*r.prop_daily_ge_T_disagree_win:.1f}%)",
                 ha="center", va="bottom", fontsize=6.6, color="#111111")
    axC.set_xticks(xc)
    axC.set_xticklabels([thr_lbls[int(t)] for t in t_pool["threshold_sec"]], fontsize=7.6)
    axC.set_xlim(-0.55, 4.55)
    axC.set_ylim(-1.0, 32.0)
    axC.set_xlabel("Candidate duration threshold T")
    axC.set_ylabel("Windows A_W ≥ T lacking L_W ≥ T (%)")
    axC.set_title("Threshold sensitivity (actual denoms)", loc="left", fontsize=8.4)

    # Panel D: Rhythm-reference and coverage sensitivity at 6 h
    axD = fig.add_subplot(gs[1, 1])
    ps.add_panel_label(axD, "D", x=-0.22, y=1.06)
    cov6 = cov_t[(cov_t["stratum"] == "POOLED") & (cov_t["threshold_sec"] == 21600)]
    specs_d = [
        ("harmonized_annotation", "all", "All eligible windows"),
        ("harmonized_annotation", "known_cov_ge_95pct", "≥95% known coverage"),
        ("harmonized_annotation", "known_cov_ge_99pct", "≥99% known coverage"),
        ("continuity_nonsinus_gaps", "all", "Non-sinus continuity"),
        ("continuity_nonsinus_gaps", "known_cov_ge_99pct", "Non-sinus (≥99% cov)"),
        ("continuity_except_normal", "all", "Excl. confirmed normal"),
    ]
    yd = np.arange(len(specs_d))[::-1]
    for y, (rt, cf, lbl) in zip(yd, specs_d):
        sub_row = cov6[(cov6["rhythm_tier"] == rt) & (cov6["coverage_filter"] == cf)]
        if sub_row.empty:
            continue
        r = sub_row.iloc[0]
        p = 100.0 * r["prop_daily_ge_T_disagree_win"]
        lo = 100.0 * r["prop_daily_ge_T_disagree_win_ci_lo"]
        hi = 100.0 * r["prop_daily_ge_T_disagree_win_ci_hi"]
        axD.errorbar([p], [y], xerr=[[p - lo], [hi - p]], fmt="s", markersize=4.2, color="#374151", ecolor="#374151", lw=1.35, capsize=2.2)
        axD.text(hi + 1.2, y, f"{p:.1f}% ({int(r['n_windows_disagree'])}/{int(r['n_windows_daily_ge_T'])})", va="center", ha="left", fontsize=6.7, color="#111111")
    axD.set_yticks(yd)
    axD.set_yticklabels([s[2] for s in specs_d], fontsize=7.0)
    axD.set_xlim(0, 42)
    axD.set_xlabel("Discordant ≥6-h daily windows (%)")
    axD.set_title("Coverage & continuity sensitivity", loc="left", fontsize=8.4)

    cap = (
        "Figure 8. Cumulative 24-h AF exposure versus longest uninterrupted annotated AF run across 383 complete 24-h Holter windows (267 patients). "
        "A, Joint scatter plot showing A_W versus L_W on identical temporal support (L_W ≤ A_W for all 383 windows); 25 of 142 windows (17.6%) with "
        "A_W ≥ 6 h contained no single annotated AF run ≥6 h. B, Cohort-specific 6-h discordance proportions with patient-clustered 95% bootstrap CIs "
        "(retaining all SHDB-AF windows in pooled totals alongside the labeled SHDB-AF PAF subgroup). C, Sensitivity across thresholds from 30 s to 24 h "
        "using exact window denominators at each cutoff. D, Persistence of 6-h disagreement under ≥95% and ≥99% known-rhythm coverage filters and "
        "non-sinus rhythm-continuity assumptions (point-and-interval summary)."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F08_window_level_exposure_vs_maxrun.csv",
        ps.RUN_DIR / "aim2/threshold_disagreement.csv",
        ps.RUN_DIR / "aim2/coverage_sensitivity_threshold.csv",
    ]
    ps.save_pub_figure(fig, "main", "F08_duration_threshold_discordance", cap, src, "scripts/02_generate_main_figures.py", "383 complete 24-h Holter windows across 267 patients", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F09 — Patient Specificity and Informative Episode Frequency
# ---------------------------------------------------------------------------
def make_f09() -> None:
    pt = pd.read_csv(ps.SOURCE_DATA_DIR / "F09_patient_episode_counts.csv")
    fn = pd.read_csv(ps.SOURCE_DATA_DIR / "F09_patient_recurrence_funnel.csv")
    dr = pd.read_csv(ps.RUN_DIR / "aim3/descriptive_reinit_km.csv")
    dr_h = dr[(dr["rhythm_tier"] == "harmonized_annotation") & (dr["cohort"] == "POOLED")].iloc[0]

    w_mm, h_mm = 178.0, 152.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.48)

    # Panel A: Distribution of known-onset AF run counts per patient (log-spaced CCDF / histogram)
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.15, y=1.06)
    bins = np.geomspace(0.9, max(pt["n_known_runs"].max(), 500) * 1.1, 16)
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        vals = pt.loc[pt["cohort"] == coh, "n_known_runs"].to_numpy(float)
        axA.hist(vals, bins=bins, histtype="step", linewidth=1.5, color=ps.COHORT_COLORS[coh], label=f"{ps.COHORT_LABELS[coh]} (n={len(vals)} pts, max={int(vals.max())})")
    axA.set_xscale("log")
    axA.set_xticks([1, 2, 5, 10, 25, 100, 300])
    axA.set_xticklabels(["1", "2", "5", "10", "25", "100", "300"])
    axA.set_xlabel("Known-onset runs per patient (log)")
    axA.set_ylabel("Number of patients")
    axA.set_title("Skewed episode counts per patient", loc="left", fontsize=8.4)
    axA.legend(loc="upper right", fontsize=6.6)

    # Panel B: Lorenz cumulative episode share across patients ranked by episode count
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.16, y=1.06)
    axB.plot([0, 100], [0, 100], color="#888888", linestyle=":", linewidth=1.0, label="Equal contribution")
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = pt if coh == "POOLED" else pt[pt["cohort"] == coh]
        s_cnt = np.sort(sub["n_known_runs"].to_numpy(float))[::-1]
        cum_pts = 100.0 * np.arange(1, len(s_cnt) + 1) / len(s_cnt)
        cum_eps = 100.0 * np.cumsum(s_cnt) / np.sum(s_cnt)
        cum_pts = np.insert(cum_pts, 0, 0.0)
        cum_eps = np.insert(cum_eps, 0, 0.0)
        axB.plot(cum_pts, cum_eps, color=ps.COHORT_COLORS[coh], linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
                 linewidth=1.5, label=ps.COHORT_LABELS[coh])
    top12_share = 100.0 * np.sort(pt["n_known_runs"].to_numpy(float))[::-1][:12].sum() / pt["n_known_runs"].sum()
    axB.set_xlabel("Ranked patients by episode count (%)")
    axB.set_ylabel("Cumulative share of AF runs (%)")
    axB.set_title("Concentration of episode-level sample weight", loc="left", fontsize=8.6)
    axB.legend(loc="lower right", fontsize=6.8)
    axB.text(0.45, 0.42, f"Top 12 pooled patients (4.5%)\ncontribute {top12_share:.1f}% of all runs",
             transform=axB.transAxes, fontsize=7.0, color="#111111", ha="left", va="center")

    # Panel C: Standardized Episode-weighted vs Patient-weighted recurrence probabilities (30s, 1m, 6m, 1h)
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.15, y=1.06)
    # Note: Verify exact same follow-up eligibility from events_g0 for fair apples-to-apples comparison
    ev = pd.read_parquet(ps.RUN_DIR / "stage4/events_g0.parquet")
    ev["pat_key"] = ev["cohort"].astype(str) + "||" + ev["patient"].astype(str)
    # Compute uniform censoring-eligible KM & equal-patient-weighted recurrence across [30, 60, 360, 3600]
    hz_secs = [30.0, 60.0, 360.0, 3600.0]
    ep_vals, ep_lo, ep_hi, pt_vals, pt_lo, pt_hi = [], [], [], [], [], []
    rng = np.random.default_rng(20260101)
    for hz in hz_secs:
        # Standard decidable eligibility: event == 1 OR followup_rem_sec >= hz
        elig = ev[(ev["time_to_reinit_sec"] <= hz) | (ev["followup_rem_sec"] >= hz)].copy()
        y = (elig["time_to_reinit_sec"] <= hz).to_numpy(float) if "reinit" else None
        # Wait: event==0 means censored at followup_rem_sec! Recurrence <= hz iff (event==1 and time_to_reinit_sec <= hz)
        y = ((elig["event"] == 1) & (elig["time_to_reinit_sec"] <= hz)).to_numpy(float)
        u_p, pinv = np.unique(elig["pat_key"].to_numpy(), return_inverse=True)
        m_p = len(u_p)
        num_p = np.bincount(pinv, weights=y, minlength=m_p)
        den_p = np.bincount(pinv, minlength=m_p)
        p_per_pt = num_p / den_p
        ep_vals.append(100.0 * y.mean())
        pt_vals.append(100.0 * p_per_pt.mean())
        eb, pb_l = [], []
        for _ in range(400):
            w = np.bincount(rng.integers(0, m_p, size=m_p), minlength=m_p)
            eb.append(100.0 * np.sum(w * num_p) / max(1.0, np.sum(w * den_p)))
            pb_l.append(100.0 * np.sum(w * p_per_pt) / m_p)
        ep_lo.append(np.percentile(eb, 2.5)); ep_hi.append(np.percentile(eb, 97.5))
        pt_lo.append(np.percentile(pb_l, 2.5)); pt_hi.append(np.percentile(pb_l, 97.5))

    x_hz = np.arange(len(hz_secs))
    axC.errorbar(x_hz - 0.12, ep_vals, yerr=[np.array(ep_vals) - np.array(ep_lo), np.array(ep_hi) - np.array(ep_vals)],
                 fmt="o", markersize=4.5, color=ps.COLOR_NATIVE, ecolor=ps.COLOR_NATIVE, lw=1.4, capsize=2.3, label="Episode-weighted (Pooled)")
    axC.errorbar(x_hz + 0.12, pt_vals, yerr=[np.array(pt_vals) - np.array(pt_lo), np.array(pt_hi) - np.array(pt_vals)],
                 fmt="s", markersize=4.5, color=ps.COLOR_RECON, ecolor=ps.COLOR_RECON, lw=1.4, capsize=2.3, label="Equal-patient-weighted (Pooled)")
    axC.set_xticks(x_hz)
    axC.set_xticklabels(["30 s", "1 min", "6 min", "1 h"])
    axC.set_ylim(0, 100)
    axC.set_xlabel("Post-termination recurrence horizon")
    axC.set_ylabel("AF recurrence probability (%)")
    axC.set_title("Unit-of-analysis weighting contrast", loc="left", fontsize=8.4)
    axC.legend(loc="upper left", fontsize=6.6)

    # Panel D: Funnel plot of individual patient 6-min recurrence proportion vs event denominator
    axD = fig.add_subplot(gs[1, 1])
    ps.add_panel_label(axD, "D", x=-0.16, y=1.06)
    p0 = float(fn["n_reinit_360s"].sum() / fn["n_events_decidable_360s"].sum())
    p_pt0 = float(fn["prop_reinit_360s"].mean())
    ns = np.geomspace(1.0, max(fn["n_events_decidable_360s"].max(), 150), 200)
    z95 = 1.96
    w_c = (p_pt0 + z95**2 / (2 * ns)) / (1 + z95**2 / ns)
    w_h = (z95 * np.sqrt((p_pt0 * (1 - p_pt0) + z95**2 / (4 * ns)) / ns)) / (1 + z95**2 / ns)
    axD.axhline(100.0 * p_pt0, color="#333333", linestyle="-", lw=1.0, label=f"Patient mean ({100*p_pt0:.1f}%)")
    axD.plot(ns, 100.0 * np.clip(w_c + w_h, 0, 1), color="#6B7280", linestyle="--", lw=0.9, label="95% Wilson funnel")
    axD.plot(ns, 100.0 * np.clip(w_c - w_h, 0, 1), color="#6B7280", linestyle="--", lw=0.9)
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        sub = fn[fn["cohort"] == coh]
        axD.scatter(sub["n_events_decidable_360s"], 100.0 * sub["prop_reinit_360s"],
                    s=16, color=ps.COHORT_COLORS[coh], alpha=0.65, edgecolors="none", label=ps.COHORT_LABELS[coh])
    axD.set_xscale("log")
    axD.set_xticks([1, 2, 5, 10, 25, 100, 200])
    axD.set_xticklabels(["1", "2", "5", "10", "25", "100", "200"])
    axD.set_ylim(-4, 106)
    axD.set_xlabel("Decidable terminations per patient (log)")
    axD.set_ylabel("Patient 6-min AF recurrence (%)")
    axD.set_title("Recurrence propensity vs denominator", loc="left", fontsize=8.4)
    axD.legend(loc="lower right", fontsize=5.8, ncol=2)

    cap = (
        "Figure 9. Informative episode frequency and unit-of-analysis sensitivity in episode duration and recurrence weighting. "
        "A, Log-scaled distribution of known-onset AF run counts contributed per patient by cohort. B, Lorenz concentration curve showing that the top "
        "12 patients (4.5% of the sample) contribute over half of all harmonized runs. C, Standardized episode-weighted versus equal-patient-weighted "
        "post-termination recurrence probabilities at 30 s, 1 min, 6 min, and 1 h on identical censoring-eligible denominators (95% patient-clustered bootstrap CIs). "
        "D, Funnel plot of observed patient-level 6-min AF recurrence proportions against decidable termination denominators with 95% Wilson uncertainty bounds "
        "centered at the patient-weighted mean; high proportions at small denominators reflect low statistical precision rather than stable longitudinal phenotypes."
    )
    src = [
        ps.SOURCE_DATA_DIR / "F09_patient_episode_counts.csv",
        ps.SOURCE_DATA_DIR / "F09_patient_recurrence_funnel.csv",
        ps.RUN_DIR / "aim3/descriptive_reinit_km.csv",
    ]
    ps.save_pub_figure(fig, "main", "F09_patient_weighting_and_episode_frequency", cap, src, "scripts/02_generate_main_figures.py", "268 patients (episode counts) / 257 patients (2,346 qualifying offsets)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# F10 — Post-Termination Reinitiation Dynamics
# ---------------------------------------------------------------------------
def make_f10() -> None:
    kmr = pd.read_parquet(ps.RUN_DIR / "aim3/km_reinit_curves.parquet")
    dr = pd.read_csv(ps.RUN_DIR / "aim3/descriptive_reinit_km.csv")
    wb = pd.read_csv(ps.RUN_DIR / "aim3/within_between_decomposition.csv")
    f10d = pd.read_csv(ps.SOURCE_DATA_DIR / "F10_reinit_definition_sensitivity.csv")

    w_mm, h_mm = 178.0, 155.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.55)

    # Panel A: Recurrence-free survival following eligible AF offset
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    sub_km = kmr[kmr["stratum"] == "all"]
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        s = sub_km[(sub_km["cohort"] == coh) & (sub_km["time_sec"] >= 5.0)].sort_values("time_sec")
        axA.step(s["time_sec"], s["survival_prob"], where="post", color=ps.COHORT_COLORS[coh],
                 linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
                 linewidth=1.5, label=ps.COHORT_LABELS[coh])
    ps.apply_log_duration_axis(axA, ticks_sec=(10, 60, 360, 3600, 21600, 86400), xlim=(5, 90000))
    axA.set_ylim(0, 1.02)
    axA.set_xlabel("Time after AF offset (log scale)")
    axA.set_ylabel("AF-free survival probability")
    axA.set_title("Post-termination recurrence-free survival", loc="left", fontsize=8.6)
    axA.legend(loc="lower left", fontsize=6.8)
    dr_p = dr[dr["rhythm_tier"] == "harmonized_annotation"].set_index("cohort")
    axA.text(0.98, 0.96,
             f"Events / Patients:\nIRIDIA: {int(dr_p.loc['IRIDIA','n_events'])} / {int(dr_p.loc['IRIDIA','n_patients'])}\n"
             f"SHDB: {int(dr_p.loc['SHDB','n_events'])} / {int(dr_p.loc['SHDB','n_patients'])}\n"
             f"LTAFDB: {int(dr_p.loc['LTAFDB','n_events'])} / {int(dr_p.loc['LTAFDB','n_patients'])}",
             transform=axA.transAxes, ha="right", va="top", fontsize=6.6, color="#222222",
             bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6))

    # Panel B: Early recurrence probability at 60s, 6 min, 1 h across cohorts
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.15, y=1.06)
    hzs = [(60, "60 s", "reinit_60s_km", "reinit_60s_ci_lo", "reinit_60s_ci_hi"),
           (360, "6 min", "reinit_360s_km", "reinit_360s_ci_lo", "reinit_360s_ci_hi"),
           (3600, "1 h", "reinit_3600s_km", "reinit_3600s_ci_lo", "reinit_3600s_ci_hi")]
    xb = np.arange(len(hzs))
    offsets = {"IRIDIA": -0.18, "SHDB": -0.06, "LTAFDB": 0.06, "POOLED": 0.18}
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        r = dr_p.loc[coh]
        ys = [100.0 * r[c] for _, _, c, _, _ in hzs]
        lo = [100.0 * r[c] for _, _, _, c, _ in hzs]
        hi = [100.0 * r[c] for _, _, _, _, c in hzs]
        axB.errorbar(xb + offsets[coh], ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)],
                     fmt=ps.COHORT_MARKERS[coh], markersize=4.2, color=ps.COHORT_COLORS[coh], ecolor=ps.COHORT_COLORS[coh],
                     lw=1.35, capsize=2.2, label=ps.COHORT_LABELS[coh])
    axB.set_xticks(xb)
    axB.set_xticklabels([h[1] for h in hzs])
    axB.set_ylim(0, 104)
    axB.set_xlabel("Early recurrence horizon post-offset")
    axB.set_ylabel("KM recurrence probability (%, 95% CI)")
    axB.set_title("Early recurrence probability (episode-weighted KM)", loc="left", fontsize=8.6)
    axB.legend(loc="upper left", fontsize=6.6, ncol=2)

    # Panel C: Within- vs between-patient associations (full vs marker cohorts)
    axC = fig.add_subplot(gs[1, 0])
    ps.add_panel_label(axC, "C", x=-0.20, y=1.06)
    wb_rows = [
        ("all_events_g0", "within_between", "joint", "log_dur_between", "Full (2,346): Log dur (between-pt)"),
        ("all_events_g0", "within_between", "joint", "log_dur_within", "Full (2,346): Log dur (within-pt)"),
        ("all_events_g0", "patient_stratified", "joint", "log_dur", "Full (2,346): Log dur (pt-stratified)"),
        ("clean_449", "within_between", "joint", "log_dur_within", "Marker (449): Log dur (within-pt)"),
        ("all_events_g0", "within_between", "joint", "cum_af_sec_before_t0_between", "Full (2,346): Prior AF (between-pt)"),
        ("all_events_g0", "within_between", "joint", "cum_af_sec_before_t0_within", "Full (2,346): Prior AF (within-pt)"),
        ("all_events_g0", "patient_stratified", "joint", "cum_af_sec_before_t0", "Full (2,346): Prior AF (pt-stratified)"),
        ("clean_449", "within_between", "joint", "cum_af_sec_before_t0_within", "Marker (449): Prior AF (within-pt)"),
    ]
    yc = np.arange(len(wb_rows))[::-1]
    axC.axvline(1.0, color="#333333", linestyle="--", lw=0.95)
    axC.axhline(3.5, color="#D1D5DB", lw=0.8)
    for y, (subs, mtype, spc, pred, lbl) in zip(yc, wb_rows):
        row = wb[(wb["subset"] == subs) & (wb["model_type"] == mtype) & (wb["spec"] == spc) & (wb["predictor"] == pred)].iloc[0]
        hr, lo, hi = float(row["hr_per_sd"]), float(row["hr_ci_lo"]), float(row["hr_ci_hi"])
        col = ps.COLOR_NATIVE if "log_dur" in pred else ps.COLOR_RECON
        axC.errorbar([hr], [y], xerr=[[hr - lo], [hi - hr]], fmt="o", markersize=4.0, color=col, ecolor=col, lw=1.35, capsize=2.1)
    axC.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    axC.set_xticks([0.4, 0.7, 1.0, 1.5, 2.5])
    axC.set_xticklabels(["0.4", "0.7", "1.0", "1.5", "2.5"])
    axC.xaxis.set_minor_formatter(NullFormatter())
    axC.set_yticks(yc)
    axC.set_yticklabels([r[4] for r in wb_rows], fontsize=6.6)
    axC.set_xlim(0.32, 3.0)
    axC.set_xlabel("Hazard ratio per 1 SD (log scale, 95% CI)")
    axC.set_title("Within- vs between-patient HRs", loc="left", fontsize=8.4)

    # Panel D: Influence of interruption definitions on 6-min recurrence (Pooled + IRIDIA)
    axD = fig.add_subplot(gs[1, 1])
    ps.add_panel_label(axD, "D", x=-0.22, y=1.06)
    sub_d = f10d[(f10d["horizon_sec"] == 360) & (f10d["cohort"] == "POOLED")].copy()
    short_def_lbls = {
        "harmonized_g0": "Harmonized (g=0s)",
        "gap_30s": "Merge gap ≤30s",
        "gap_120s": "Merge gap ≤120s",
        "gap_360s": "Merge gap ≤360s*",
        "gap_2400s": "Merge gap ≤2,400s*",
        "cont_nonsinus": "Non-sinus continuity",
        "cont_except_normal": "Except normal rhythm",
    }
    defs = list(sub_d["definition"])
    yd = np.arange(len(defs))[::-1]
    for y, dkey in zip(yd, defs):
        rp = sub_d[sub_d["definition"] == dkey].iloc[0]
        axD.errorbar([100 * rp["ep_weighted_prop"]], [y + 0.12],
                     xerr=[[100 * (rp["ep_weighted_prop"] - rp["ep_ci_lo"])], [100 * (rp["ep_ci_hi"] - rp["ep_weighted_prop"])]],
                     fmt="o", markersize=3.8, color=ps.COLOR_POOLED, ecolor=ps.COLOR_POOLED, lw=1.25, capsize=2.0,
                     label="Pooled (episode-weighted)" if y == yd[0] else "")
        axD.errorbar([100 * rp["pt_weighted_prop"]], [y - 0.12],
                     xerr=[[100 * (rp["pt_weighted_prop"] - rp["pt_ci_lo"])], [100 * (rp["pt_ci_hi"] - rp["pt_weighted_prop"])]],
                     fmt="s", markersize=3.6, color=ps.COLOR_RECON, ecolor=ps.COLOR_RECON, lw=1.25, capsize=2.0,
                     label="Pooled (patient-weighted)" if y == yd[0] else "")
    axD.set_yticks(yd)
    axD.set_yticklabels([short_def_lbls.get(k, k) for k in defs], fontsize=6.9)
    axD.set_xlim(-3, 100)
    axD.set_xlabel("6-min AF recurrence probability (%)")
    axD.set_title("Sensitivity to interruption rules", loc="left", fontsize=8.4)
    axD.legend(loc="center right", fontsize=6.0)
    axD.text(0.98, 0.40, "*g ≥ 360 s eliminates\ngaps < 360 s by definition", transform=axD.transAxes, ha="right", va="center", fontsize=6.0, color="#444444")

    cap = (
        "Figure 10. Post-termination AF reinitiation dynamics across cohorts, within-between predictors, and interruption definitions. "
        "A, Recurrence-free survival following 2,346 qualifying AF offsets (257 patients). B, Early recurrence probabilities at 60 s, 6 min, and 1 h "
        "with patient-clustered 95% bootstrap CIs. C, Adjusted log hazard ratios per SD for preceding AF duration and prior cumulative AF exposure in "
        "joint within-between Cox models and patient-stratified Cox models across full-event (n = 2,346) and marker-eligible (n = 449) populations. "
        "D, Sensitivity of pooled 6-min recurrence probabilities (episode-weighted and patient-weighted) to short-gap merging (0 to 2,400 s) and rhythm-continuity rules."
    )
    src = [
        ps.RUN_DIR / "aim3/km_reinit_curves.parquet",
        ps.RUN_DIR / "aim3/descriptive_reinit_km.csv",
        ps.RUN_DIR / "aim3/within_between_decomposition.csv",
        ps.SOURCE_DATA_DIR / "F10_reinit_definition_sensitivity.csv",
    ]
    ps.save_pub_figure(fig, "main", "F10_reinitiation_dynamics", cap, src, "scripts/02_generate_main_figures.py", "2,346 qualifying AF terminations across 257 patients", w_mm, h_mm)


def main() -> None:
    ps.init_pub_style()
    ps.clear_manifest_buffer()
    print("[02] Building F01..F10 main manuscript figures...")
    make_f01()
    make_f02()
    make_f03()
    make_f04()
    make_f05()
    make_f06()
    make_f07()
    make_f08()
    make_f09()
    make_f10()
    import json
    m_path = ps.SOURCE_DATA_DIR / "_manifest_main.json"
    m_path.write_text(json.dumps(ps.get_manifest_buffer(), indent=2), encoding="utf-8")
    print(f"[02] Generated {len(ps.get_manifest_buffer())} main figures cleanly.")


if __name__ == "__main__":
    main()
