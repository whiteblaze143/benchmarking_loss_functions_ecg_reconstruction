#!/usr/bin/env python3
"""
Stage 03 — Generate Supplementary Manuscript Figures S01 through S19.
Each figure is standalone, uses consistent publication styling, includes source data
and formal manuscript caption, and exports PDF + SVG + 600 DPI PNG + 600 DPI TIFF.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pub_style as ps  # noqa: E402


# ---------------------------------------------------------------------------
# S01 — Cohort Characteristics & Metadata Availability
# ---------------------------------------------------------------------------
def make_s01() -> None:
    s01 = pd.read_csv(ps.SOURCE_DATA_DIR / "S01_cohort_characteristics.csv")
    ind = pd.read_csv(ps.SOURCE_DATA_DIR / "S01_demographics_individual.csv")

    w_mm, h_mm = 178.0, 128.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.28)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.05)
    bins = np.arange(20, 100, 5)
    for coh_lbl, col in [("IRIDIA-AF", ps.COLOR_IRIDIA), ("SHDB-AF", ps.COLOR_SHDB)]:
        ages = ind.loc[ind["cohort"] == coh_lbl, "age"].dropna().to_numpy(float)
        axA.hist(ages, bins=bins, histtype="step", linewidth=1.55, color=col,
                 label=f"{coh_lbl} (n={len(ages)} pts, med={np.median(ages):.0f} y)")
    axA.text(0.05, 0.94, "LTAFDB: age/sex unavailable\nin PhysioNet v1.0.0", transform=axA.transAxes,
             fontsize=7.0, color=ps.COLOR_LTAFDB, va="top", ha="left")
    axA.set_xlabel("Patient age (years)")
    axA.set_ylabel("Number of patients")
    axA.set_title("Age distributions (available cohorts)", loc="left", fontsize=8.8)
    axA.legend(loc="upper right", fontsize=7.0)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.06, y=1.05)
    axB.axis("off")
    vars_order = [
        "Annotated recordings / unique patients",
        "Age (years), median [IQR]",
        "Female sex, n/N (%)",
        "Clinical AF subtype",
        "Holter clinical indication",
        "Previous AF ablation",
        "Antiarrhythmic medication",
        "Recording duration (h), median [IQR]",
        "Sampling frequency (Hz)",
    ]
    # Compact matching map
    def lookup(coh, var_prefix):
        sub = s01[(s01["cohort"] == coh) & (s01["variable"].str.startswith(var_prefix))]
        if sub.empty:
            return ("Unavailable", False)
        return (str(sub.iloc[0]["value"]), bool(sub.iloc[0]["available"]))

    prefixes = [
        ("Annotated rec / pts", "Annotated recordings"),
        ("Age (y), med [IQR]", "Age (years)"),
        ("Female sex", "Female sex"),
        ("AF classification", "Clinical AF subtype"),
        ("Holter indication", "Holter clinical indication"),
        ("Prior AF ablation", "Previous AF ablation"),
        ("AAD therapy", "Antiarrhythmic"),
        ("Rec duration (h)", "Recording duration"),
        ("Sampling rate", "Sampling frequency"),
    ]
    axB.set_xlim(0, 106)
    axB.set_ylim(0, len(prefixes) + 1.5)
    axB.text(0, len(prefixes) + 0.6, "Cohort variable", fontsize=7.4, fontweight="bold")
    axB.text(32, len(prefixes) + 0.6, "IRIDIA-AF", fontsize=7.4, fontweight="bold", color=ps.COLOR_IRIDIA)
    axB.text(59, len(prefixes) + 0.6, "SHDB-AF", fontsize=7.4, fontweight="bold", color=ps.COLOR_SHDB)
    axB.text(83, len(prefixes) + 0.6, "LTAFDB", fontsize=7.4, fontweight="bold", color=ps.COLOR_LTAFDB)
    axB.plot([0, 105], [len(prefixes) + 0.35, len(prefixes) + 0.35], color="#222222", lw=0.8)

    for idx, (short_lbl, pref) in enumerate(prefixes):
        y = len(prefixes) - 0.5 - idx
        axB.text(0, y, short_lbl, fontsize=6.8, va="center", color="#111111")
        for xcol, coh in [(32, "IRIDIA-AF"), (59, "SHDB-AF"), (83, "LTAFDB")]:
            val, avail = lookup(coh, pref)
            val = (
                val.replace(" (100% inclusion criterion)", " (incl.)")
                   .replace(" (incl. BB)", "")
                   .replace("Unavailable in metadata", "Unavailable")
                   .replace("Unavailable in PhysioNet v1.0.0", "Unavailable")
                   .replace("PAF/sustained AF history (subtype unspecified)", "Unspecified")
            )
            axB.text(xcol, y, val, fontsize=6.3, va="center", color="#111111" if avail else "#888888",
                     style="normal" if avail else "italic")
        axB.plot([0, 105], [y - 0.45, y - 0.45], color="#F3F4F6", lw=0.6)

    cap = (
        "Supplementary Figure S1. Baseline cohort characteristics and clinical metadata availability across IRIDIA-AF, SHDB-AF, and LTAFDB. "
        "A, Patient-level age distributions for cohorts with demographic metadata (IRIDIA-AF and SHDB-AF). B, Summary of annotated recording counts, "
        "patient demographics, clinical AF classification, Holter indication, ablation history, antiarrhythmic drug (AAD) use, recording durations, and "
        "sampling rates. Missing fields are explicitly indicated rather than imputed."
    )
    ps.save_pub_figure(fig, "supplementary", "S01_cohort_characteristics", cap,
                       [ps.SOURCE_DATA_DIR / "S01_cohort_characteristics.csv", ps.SOURCE_DATA_DIR / "S01_demographics_individual.csv"],
                       "scripts/03_generate_supplementary_figures.py", "349 annotated Holter recordings", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S02 — Distribution of Recording Duration & Known-Rhythm Coverage
# ---------------------------------------------------------------------------
def make_s02() -> None:
    cov = pd.read_csv(ps.SOURCE_DATA_DIR / "S02_recording_coverage.csv")
    ds_map = {"IRIDIA-AF": "IRIDIA", "SHDB-AF": "SHDB", "LTAFDB": "LTAFDB"}

    w_mm, h_mm = 178.0, 96.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.28)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.15, y=1.06)
    for ds in ["IRIDIA-AF", "SHDB-AF", "LTAFDB"]:
        sub = cov[cov["dataset"] == ds]
        c = ps.COHORT_COLORS[ds_map[ds]]
        axA.scatter(sub["raw_h"], 100.0 * sub["known_frac"], s=14, alpha=0.65, color=c, edgecolors="none", label=f"{ds} (n={len(sub)})")
    axA.axhline(95.0, color="#555555", linestyle="--", lw=0.9, label="95% coverage cutoff")
    axA.axhline(99.0, color="#111111", linestyle=":", lw=0.9, label="99% coverage cutoff")
    axA.set_xlabel("Total recording duration (hours)")
    axA.set_ylabel("Known-rhythm annotation coverage (%)")
    axA.set_title("Recording duration vs known-rhythm fraction", loc="left", fontsize=8.8)
    axA.legend(loc="lower right", fontsize=6.6)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.15, y=1.06)
    # Retention across all / >=95% / >=99% in complete 24-h windows and per-recording
    ct = pd.read_csv(ps.RUN_DIR / "aim2/coverage_sensitivity_threshold.csv")
    ct6 = ct[(ct["rhythm_tier"] == "harmonized_annotation") & (ct["threshold_sec"] == 21600) & (ct["stratum"].isin(["IRIDIA", "SHDB_PAF", "LTAFDB", "POOLED"]))]
    cohs = ["IRIDIA", "SHDB_PAF", "LTAFDB", "POOLED"]
    lbls = ["IRIDIA-AF", "SHDB-AF\n(PAF)", "LTAFDB", "Pooled\n(All)"]
    filts = [("all", "All windows", "#374151"), ("known_cov_ge_95pct", "≥95% known", ps.COLOR_NATIVE), ("known_cov_ge_99pct", "≥99% known", ps.COLOR_RECON)]
    x = np.arange(len(cohs))
    bw = 0.25
    for i, (fk, fl, col) in enumerate(filts):
        vals = [int(ct6[(ct6["stratum"] == c) & (ct6["coverage_filter"] == fk)].iloc[0]["n_windows_eligible"]) for c in cohs]
        axB.bar(x + (i - 1) * bw, vals, width=bw, color=col, edgecolor="none", label=fl)
        for xi, v in zip(x + (i - 1) * bw, vals):
            axB.text(xi, v + 5, str(v), ha="center", va="bottom", fontsize=6.2, color="#111111")
    axB.set_xticks(x)
    axB.set_xticklabels(lbls, fontsize=7.5)
    axB.set_ylim(0, 440)
    axB.set_ylabel("Eligible 24-h windows (count)")
    axB.set_title("Window retention under coverage restrictions", loc="left", fontsize=8.8)
    axB.legend(loc="upper left", fontsize=6.8)

    cap = (
        "Supplementary Figure S2. Distribution of recording duration, interpretable known-rhythm coverage, and retention under 95% and 99% "
        "coverage restrictions across 349 annotated recordings. A, Total recording hours versus known-rhythm fraction per recording (excluding unannotated intervals). "
        "B, Number of complete 24-h observation windows retained before and after applying ≥95% and ≥99% known-rhythm coverage thresholds."
    )
    ps.save_pub_figure(fig, "supplementary", "S02_recording_duration_and_coverage", cap,
                       [ps.SOURCE_DATA_DIR / "S02_recording_coverage.csv", ps.RUN_DIR / "aim2/coverage_sensitivity_threshold.csv"],
                       "scripts/03_generate_supplementary_figures.py", "349 annotated recordings / 383 complete 24-h windows", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S03 — Annotation Harmonization Reconciliation
# ---------------------------------------------------------------------------
def make_s03() -> None:
    rv5 = pd.read_csv(ps.RUN_DIR / "stage2/reconciliation_v5_to_g0.csv")
    harm = rv5[rv5["tier"] == "harmonized_annotation"].set_index("cohort")
    onset = pd.read_csv(ps.RUN_DIR / "aim1/onset_censoring_audit.csv").set_index("cohort")

    w_mm, h_mm = 178.0, 98.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.58)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    cohs = ["IRIDIA", "SHDB", "LTAFDB"]
    steps = ["Canonical\nAF", "Merged\n(<5 gap)", "Dropped\n(<5 AF b)", "Harm.\n(g=0 s)", "Unk.\nonset", "Known\nonset"]
    x = np.arange(len(steps))
    bw = 0.24
    for idx, c in enumerate(cohs):
        h = harm.loc[c]
        o = onset.loc[c]
        vals = [int(h["n_canon_af_intervals"]), int(h["n_merged_lt5_gap_beats"]), int(h["n_dropped_lt5_af_beats"]),
                int(h["n_retained_g0"]), int(o["n_excluded_unknown_onset"]), int(o["n_analyzed_known_onset"])]
        axA.bar(x + (idx - 1) * bw, np.maximum(vals, 0.8), width=bw, color=ps.COHORT_COLORS[c], label=ps.COHORT_LABELS[c])
        for xi, v in zip(x + (idx - 1) * bw, vals):
            if v > 0:
                axA.text(xi, max(v, 1) * 1.15, f"{v:,}", ha="center", va="bottom", fontsize=5.5, rotation=70)
    axA.set_yscale("log")
    axA.set_ylim(0.7, 32000)
    axA.set_xticks(x)
    axA.set_xticklabels(steps, fontsize=6.4)
    axA.set_ylabel("Interval / run count (log)")
    axA.set_title("Exact interval harmonization", loc="left", fontsize=8.4)
    axA.legend(loc="upper right", fontsize=6.4)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.22, y=1.06)
    tiers = [
        ("harmonized_annotation", "Harmonized\n(g = 0 s)"),
        ("continuity_nonsinus_gaps", "Non-sinus\ncontinuity"),
        ("continuity_except_normal", "Except confirmed\nnormal"),
    ]
    y = np.arange(len(tiers))[::-1]
    for yi, (tk, tlbl) in zip(y, tiers):
        sub = rv5[rv5["tier"] == tk].set_index("cohort")
        left = 0
        for c in ["IRIDIA", "SHDB", "LTAFDB"]:
            v = int(sub.loc[c, "n_retained_g0"])
            axB.barh([yi], [v], left=left, height=0.48, color=ps.COHORT_COLORS[c])
            if v >= 280:
                axB.text(left + v / 2.0, yi, f"{v:,}", ha="center", va="center", fontsize=7.0, color="#FFFFFF", fontweight="bold")
            left += v
        axB.text(left + 60, yi, f"Total {left:,}", va="center", ha="left", fontsize=7.2, color="#111111")
    axB.set_yticks(y)
    axB.set_yticklabels([t[1] for t in tiers], fontsize=7.2)
    axB.set_xlim(0, 5200)
    axB.set_xlabel("Retained AF run count")
    axB.set_title("Run counts across alternative gap-continuity tiers", loc="left", fontsize=8.8)

    cap = (
        "Supplementary Figure S3. Annotation harmonization reconciliation from 8,540 canonical AF intervals to 4,425 harmonized AF runs and "
        "4,337 known-onset episodes (A), and comparison across non-sinus rhythm continuity sensitivity tiers (B). Representative authentic beat-resolved "
        "ECGs illustrating short non-AF interruptions and harmonized transitions are provided in the companion ECG gallery (ECG01–ECG12)."
    )
    ps.save_pub_figure(fig, "supplementary", "S03_annotation_harmonization", cap,
                       [ps.RUN_DIR / "stage2/reconciliation_v5_to_g0.csv", ps.RUN_DIR / "aim1/onset_censoring_audit.csv"],
                       "scripts/03_generate_supplementary_figures.py", "8,540 canonical AF intervals across 349 annotated recordings", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S04 — Rhythm Transition Taxonomy at AF Offset
# ---------------------------------------------------------------------------
def make_s04() -> None:
    tax = pd.read_csv(ps.SOURCE_DATA_DIR / "S04_rhythm_transition_taxonomy.csv")
    classes = [
        ("CONFIRMED_SINUS_N", "Confirmed normal sinus (SHDB/LTAFDB)"),
        ("SINUS_BRADYCARDIA", "Sinus bradycardia"),
        ("ORGANIZED_ATRIAL", "Organized atrial tachyarrhythmia"),
        ("VENTRICULAR_OR_ECTOPIC", "Ventricular / ectopic rhythm"),
        ("IRIDIA_NON_AF_UNSPECIFIED", "IRIDIA non-AF (subtype unspecified)"),
        ("UNKNOWN", "Unknown / unannotated rhythm"),
        ("end_of_recording", "Recording boundary (censored)"),
    ]

    w_mm, h_mm = 178.0, 102.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.22)

    for p_i, (col_metric, xlab, title) in enumerate([
        ("n_offsets", "AF offset count (log scale)", "Transitions by offset event count"),
        ("cum_next_interval_hours", "Cumulative subsequent duration (h, log)", "Transitions by cumulative post-offset hours"),
    ]):
        ax = fig.add_subplot(gs[0, p_i])
        ps.add_panel_label(ax, "A" if p_i == 0 else "B", x=-0.14, y=1.06)
        y = np.arange(len(classes))[::-1]
        sub_p = tax[tax["cohort"] == "POOLED"].set_index("next_rhythm_grp")
        for yi, (ck, clbl) in zip(y, classes):
            val = float(sub_p.loc[ck, col_metric]) if ck in sub_p.index else 0.0
            ax.barh([yi], [max(val, 0.05)], height=0.52, color=ps.COLOR_UNKNOWN if ck == "UNKNOWN" else ps.COLOR_NATIVE)
            lbl_v = f"{int(round(val)):,}" if p_i == 0 else f"{val:,.1f} h"
            ax.text(max(val, 0.08) * 1.18, yi, lbl_v, va="center", ha="left", fontsize=6.8, color="#111111")
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([c[1] for c in classes] if p_i == 0 else [""] * len(classes), fontsize=7.0)
        ax.set_xlim(0.5 if p_i == 0 else 0.05, 18000 if p_i == 0 else 25000)
        ax.set_xlabel(xlab)
        ax.set_title(title, loc="left", fontsize=8.4)

    cap = (
        "Supplementary Figure S4. Rhythm transition taxonomy following 4,337 known-onset AF runs, reported separately by event count (A) "
        "and cumulative post-offset interval duration in hours (B). Annotations reflect subsequent surface-ECG/Holter rhythm labels; "
        "ventricular rhythm transitions do not independently establish cessation of atrial fibrillation."
    )
    ps.save_pub_figure(fig, "supplementary", "S04_rhythm_transition_taxonomy", cap,
                       [ps.SOURCE_DATA_DIR / "S04_rhythm_transition_taxonomy.csv"],
                       "scripts/03_generate_supplementary_figures.py", "4,337 known-onset AF runs", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S05 — Interruption-Duration Sensitivity (Gap-Merging 0 to 2400 s)
# ---------------------------------------------------------------------------
def make_s05() -> None:
    t2 = pd.read_csv(ps.RUN_DIR / "aim2/table2_reconstruction_metrics.csv")
    gaps = [0, 30, 120, 360, 2400]

    w_mm, h_mm = 178.0, 80.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 3, wspace=0.35)

    metrics = [
        ("n_true_runs_all", "Known-onset AF runs (log)", "Run count compression", True),
        ("true_median_dur_sec", "Median run duration (min, log)", "Median AF duration", True),
        ("true_weibull_shape", "Unadjusted Weibull shape k", "Termination hazard shape", False),
    ]
    for j, (col, ylab, ttl, is_log) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, j])
        ps.add_panel_label(ax, ["A", "B", "C"][j], x=-0.22, y=1.06)
        for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
            sub = t2[t2["cohort"] == coh].sort_values("gap_sec")
            yv = sub[col].to_numpy(float)
            if col == "true_median_dur_sec":
                yv = yv / 60.0
            ax.plot(np.arange(len(gaps)), yv, color=ps.COHORT_COLORS[coh],
                    marker=ps.COHORT_MARKERS[coh], markersize=3.8, linewidth=1.35,
                    linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
                    label=ps.COHORT_LABELS[coh])
        if is_log:
            ax.set_yscale("log")
        else:
            ax.axhline(1.0, color="#555555", linestyle=":", lw=0.9)
            ax.set_ylim(0, 1.08)
        ax.set_xticks(np.arange(len(gaps)))
        ax.set_xticklabels(["0s*", "30s", "120s", "360s", "2400s"], fontsize=7.0)
        ax.set_xlabel("Gap-merging threshold g")
        ax.set_ylabel(ylab)
        ax.set_title(ttl, loc="left", fontsize=8.4)
        if j == 0:
            ax.legend(loc="lower left", fontsize=6.3)

    cap = (
        "Supplementary Figure S5. Sensitivity of harmonized AF run counts (A), median episode duration (B), and unadjusted Weibull shape k (C) "
        "to merging short non-AF gaps up to 0, 30, 120, 360, and 2,400 s. *Note that the g = 0 s harmonized reference already incorporates "
        "the prespecified <5-beat annotation preprocessing."
    )
    ps.save_pub_figure(fig, "supplementary", "S05_interruption_duration_sensitivity", cap,
                       [ps.RUN_DIR / "aim2/table2_reconstruction_metrics.csv"],
                       "scripts/03_generate_supplementary_figures.py", "4,337 known-onset AF runs across gap thresholds", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S06 — Episode Duration Distributions (ECDF & CCDF Before vs After Aggregation)
# ---------------------------------------------------------------------------
def make_s06() -> None:
    nat = pd.read_csv(ps.RUN_DIR / "aim2/matched_eligibility_run_ledger.csv")
    rec = pd.read_parquet(ps.RUN_DIR / "aim2/reconstructed_episodes.parquet")

    w_mm, h_mm = 178.0, 130.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(2, 4, hspace=0.40, wspace=0.25)

    cohs = ["POOLED", "IRIDIA", "SHDB", "LTAFDB"]
    for j, coh in enumerate(cohs):
        dn = np.sort((nat if coh == "POOLED" else nat[nat["cohort"] == coh])["dur_sec"].to_numpy(float))
        dr = np.sort((rec if coh == "POOLED" else rec[rec["cohort"] == coh])["dur_sec"].to_numpy(float))

        # Top row: ECDF
        ax_top = fig.add_subplot(gs[0, j])
        if j == 0:
            ps.add_panel_label(ax_top, "A", x=-0.22, y=1.08)
            ax_top.set_ylabel("Empirical CDF F(t)")
        ax_top.step(dn, np.arange(1, len(dn) + 1) / len(dn), where="post", color=ps.COLOR_NATIVE, lw=1.35, label="Harmonized")
        ax_top.step(dr, np.arange(1, len(dr) + 1) / len(dr), where="post", color=ps.COLOR_RECON, linestyle="--", lw=1.35, label="Daily recon")
        ps.apply_log_duration_axis(ax_top, ticks_sec=(30, 3600, 86400), xlim=(5, 250000))
        ax_top.set_ylim(0, 1.02)
        ax_top.set_title(f"{ps.COHORT_LABELS[coh]} ({len(dn):,} / {len(dr)})", fontsize=8.0)
        if j == 0:
            ax_top.legend(loc="lower right", fontsize=6.2)

        # Bottom row: Log-Log CCDF
        ax_bot = fig.add_subplot(gs[1, j])
        if j == 0:
            ps.add_panel_label(ax_bot, "B", x=-0.22, y=1.08)
            ax_bot.set_ylabel("CCDF P(T ≥ t) (log)")
        ax_bot.step(dn, np.arange(len(dn), 0, -1) / len(dn), where="post", color=ps.COLOR_NATIVE, lw=1.35)
        ax_bot.step(dr, np.arange(len(dr), 0, -1) / len(dr), where="post", color=ps.COLOR_RECON, linestyle="--", lw=1.35)
        ax_bot.set_yscale("log")
        ps.apply_log_duration_axis(ax_bot, ticks_sec=(30, 3600, 86400), xlim=(5, 250000))
        ax_bot.set_ylim(0.0005, 1.15)
        ax_bot.set_xlabel("Duration (log)")

    cap = (
        "Supplementary Figure S6. Empirical cumulative distribution functions (ECDF, A) and complementary cumulative distribution functions (CCDF on log–log axes, B) "
        "comparing matched harmonized annotation-defined runs (n = 2,195) against daily-burden reconstructed episodes (n = 210) across the pooled cohort and individual Holter cohorts."
    )
    ps.save_pub_figure(fig, "supplementary", "S06_episode_duration_distributions", cap,
                       [ps.RUN_DIR / "aim2/matched_eligibility_run_ledger.csv", ps.RUN_DIR / "aim2/reconstructed_episodes.parquet"],
                       "scripts/03_generate_supplementary_figures.py", "Matched 2,195 harmonized runs vs 210 reconstructed episodes", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S07 — Power-Law and Alternative Duration Distribution Tail Fits
# ---------------------------------------------------------------------------
def make_s07() -> None:
    ccdf = pd.read_parquet(ps.RUN_DIR / "aim4/ccdf_data.parquet")
    t4 = pd.read_csv(ps.RUN_DIR / "aim4/table4_duration_distributions.csv")
    from scipy import stats

    w_mm, h_mm = 178.0, 96.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.28)

    configs = [
        ("A", "runs_g0", "POOLED", "all", "clauset_ks", "Pooled harmonized AF runs (Clauset x_min)"),
        ("B", "spitaler_reconstructed", "POOLED", "all", "fixed_filter", "Daily-burden reconstructions (completed events)"),
    ]
    for j, (plbl, ds, coh, flt, xmode, ttl) in enumerate(configs):
        ax = fig.add_subplot(gs[0, j])
        ps.add_panel_label(ax, plbl, x=-0.16, y=1.06)
        sub_c = ccdf[(ccdf["dataset"] == ds) & (ccdf["cohort"] == coh) & (ccdf["filter"] == flt)].sort_values("dur_sec")
        fit = t4[(t4["dataset"] == ds) & (t4["cohort"] == coh) & (t4["filter"] == flt) & (t4["xmin_mode"] == xmode)].iloc[0]
        xm = float(fit["xmin_sec"])
        ax.scatter(sub_c["dur_sec"], sub_c["ccdf"], s=8, color="#374151", alpha=0.6, edgecolors="none", label=f"Empirical CCDF (N={int(fit['n_all']):,})")
        ax.axvline(xm, color="#6B7280", linestyle=":", lw=1.0, label=f"Tail threshold x_min={ps.format_duration_tick(xm)} (n_tail={int(fit['n_tail'])})")

        # Overlay conditional tail model curves scaled by P(T >= xmin)
        p_tail = float(sub_c.loc[sub_c["dur_sec"] >= xm, "ccdf"].iloc[0]) if any(sub_c["dur_sec"] >= xm) else 1.0
        xg = np.geomspace(xm, float(sub_c["dur_sec"].max()), 200)
        # Power-law: (x / xmin)^-(alpha-1)
        alpha = float(fit["pl_alpha"])
        ax.plot(xg, p_tail * (xg / xm) ** (-(alpha - 1.0)), color=ps.COLOR_RECON, linestyle="--", lw=1.35, label=f"Power law (α={alpha:.2f})")
        # Lognormal conditional on >= xmin
        mu, sig = float(fit["ln_mu"]), float(fit["ln_sigma"])
        s_ln_xm = stats.lognorm.sf(xm, s=sig, scale=np.exp(mu))
        if s_ln_xm > 1e-12:
            ax.plot(xg, p_tail * stats.lognorm.sf(xg, s=sig, scale=np.exp(mu)) / s_ln_xm, color=ps.COLOR_NATIVE, linestyle="-", lw=1.35, label="Lognormal")
        # Weibull conditional on >= xmin
        wk, ws = float(fit["wb_shape"]), float(fit["wb_scale"])
        s_wb_xm = np.exp(-(xm / ws) ** wk) if ws > 0 else 1.0
        if s_wb_xm > 1e-12:
            ax.plot(xg, p_tail * np.exp(-(xg / ws) ** wk) / s_wb_xm, color=ps.COLOR_SHDB, linestyle="-.", lw=1.35, label=f"Weibull (k={wk:.2f})")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(left=max(1.5, float(sub_c["dur_sec"].min()) * 0.8))
        ax.set_ylim(0.0004, 1.3)
        ax.set_xlabel("Completed episode duration (s, log scale)")
        ax.set_ylabel("CCDF P(T ≥ t) (log scale)")
        ax.set_title(ttl, loc="left", fontsize=8.4)
        ax.legend(loc="lower left", fontsize=6.1)
        ax.text(0.97, 0.56, f"Vuong PL vs LN:\nR = {fit['vuong_R_pl_vs_ln']:.2f}, p = {fit['vuong_p_pl_vs_ln']:.2g}",
                transform=ax.transAxes, ha="right", va="center", fontsize=6.3, color="#111111")

    cap = (
        "Supplementary Figure S7. Power-law, lognormal, and Weibull tail fits on empirical completed-episode CCDFs. "
        "A, Pooled known-onset complete AF runs (n = 4,266) at the Clauset KS-selected tail threshold x_min = 52.6 s (n_tail = 1,836), "
        "where lognormal and Weibull outperform power-law (Vuong R = -4.34, p = 1.4e-5); note that in the subset ≥360 s (n_tail = 176), "
        "the Vuong comparison is inconclusive (p = 0.12). B, Completed daily-burden reconstructed episodes (n = 210); Clauset tail fits on reconstructions "
        "(n_tail = 28) are statistically underpowered (n < 50)."
    )
    ps.save_pub_figure(fig, "supplementary", "S07_power_law_and_tail_fits", cap,
                       [ps.RUN_DIR / "aim4/ccdf_data.parquet", ps.RUN_DIR / "aim4/table4_duration_distributions.csv"],
                       "scripts/03_generate_supplementary_figures.py", "Completed AF runs (n=4,266) and reconstructed episodes (n=210)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S08 — Cross-Day Boundary Reconstruction Audit (All 18 Boundary Runs)
# ---------------------------------------------------------------------------
def make_s08() -> None:
    s08 = pd.read_csv(ps.SOURCE_DATA_DIR / "S08_cross_day_timelines.csv")
    clip = pd.read_csv(ps.SOURCE_DATA_DIR / "F04_matched_clipped_support_check.csv")
    # Order by mapping classification then duration
    order_map = {"bridged_ge1400min_single_ep": 0, "split_across_days_lt1400min": 1, "trailing_day_excluded_retained_on_index_day": 2}
    s08["ord"] = s08["mapping_classification"].map(order_map)
    s08 = s08.sort_values(["ord", "native_dur_hr"], ascending=[True, False]).reset_index(drop=True)

    w_mm, h_mm = 178.0, 128.0
    fig, ax = plt.subplots(figsize=ps.mm_size(w_mm, h_mm))
    grp_cols = {"bridged_ge1400min_single_ep": ps.COLOR_NATIVE, "split_across_days_lt1400min": ps.COLOR_RECON, "trailing_day_excluded_retained_on_index_day": "#6B7280"}
    grp_lbls = {"bridged_ge1400min_single_ep": "Bridged single recon episode (n=2)", "split_across_days_lt1400min": "Split across adjacent days <1,400 min (n=12)", "trailing_day_excluded_retained_on_index_day": "Trailing day excluded; retained on index day (n=4)"}

    for d_h in [24, 48, 72, 96]:
        ax.axvline(d_h, color="#9CA3AF", linestyle=":", lw=0.85)
    seen = set()
    for idx, r in s08.iterrows():
        y = len(s08) - 1 - idx
        on_h = float(r["onset_sec"]) / 3600.0
        off_h = float(r["offset_sec"]) / 3600.0
        cls = str(r["mapping_classification"])
        col = grp_cols[cls]
        lbl = grp_lbls[cls] if cls not in seen else ""
        seen.add(cls)
        ax.barh([y], [off_h - on_h], left=on_h, height=0.58, color=col, alpha=0.88, label=lbl)
        # If trailing excluded, mark the excluded trailing segment visually with hatched overlay
        if cls == "trailing_day_excluded_retained_on_index_day" and pd.notna(r["excluded_trailing_days"]):
            ex_d = int(float(r["excluded_trailing_days"]))
            ex_s = ex_d * 24.0
            if off_h > ex_s:
                ax.barh([y], [off_h - ex_s], left=ex_s, height=0.58, facecolor="#E5E7EB", edgecolor="#111111", hatch="///", lw=0.5)
        ax.text(off_h + 0.8, y, f"{r['native_dur_hr']:.1f} h → [{r['recon_ep_durs_sec']}]", va="center", ha="left", fontsize=6.2, color="#111111")

    ax.set_yticks(np.arange(len(s08))[::-1])
    ax.set_yticklabels([f"{r['cohort']} {r['record']} (d{r['day_span']})" for _, r in s08.iterrows()], fontsize=6.6)
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 24, 48, 72, 96])
    ax.set_xlabel("Elapsed recording time (hours; vertical lines indicate 24-h observation boundaries)")
    ax.set_title("All 18 boundary-crossing matched runs (including 4 runs >24 h)", loc="left", fontsize=9.0)
    ax.legend(loc="upper right", fontsize=6.6)

    c0 = clip[clip["spec"] == "primary_unclipped_2195"].iloc[0]
    c1 = clip[clip["spec"] == "clipped_to_included_days_2195"].iloc[0]
    c2 = clip[clip["spec"] == "exclude_4_trailing_runs_2191"].iloc[0]
    ax.text(0.98, 0.04,
            f"Support-clipping sensitivity (4 trailing-day runs):\n"
            f"Primary unclipped (2,195): Δk = {c0['delta_k']:+.4f}\n"
            f"Clipped to included days (2,195): Δk = {c1['delta_k']:+.4f}\n"
            f"Exclude 4 trailing runs (2,191): Δk = {c2['delta_k']:+.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#111111",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6))

    cap = (
        "Supplementary Figure S8. Timestamp audit of all 18 AF runs (out of 2,195 matched runs) crossing 24-h recording-aligned observation boundaries. "
        "Two IRIDIA-AF runs bridged across a full-persistence (≥1,400 min) intermediate day into one reconstructed duration (up to 41.48 h in record_009); "
        "12 runs split across adjacent days failing the ≥1,400-min bridge criterion; and 4 brief tail extensions entered an excluded trailing day (hatched). "
        "Sensitivity analyses clipping those 4 trailing portions or excluding the 4 runs yielded essentially identical Δk (+0.4230 and +0.4228 vs +0.4228)."
    )
    ps.save_pub_figure(fig, "supplementary", "S08_cross_day_reconstruction_audit", cap,
                       [ps.SOURCE_DATA_DIR / "S08_cross_day_timelines.csv", ps.SOURCE_DATA_DIR / "F04_matched_clipped_support_check.csv"],
                       "scripts/03_generate_supplementary_figures.py", "18 cross-boundary runs within 2,195 matched runs", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S09 — Calendar-Day vs Recording-Aligned Aggregation (IRIDIA-AF Only)
# ---------------------------------------------------------------------------
def make_s09() -> None:
    pb = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    rec_al = pb[(pb["rhythm_tier"] == "harmonized_annotation") & (pb["cohort"] == "IRIDIA")].iloc[0]
    cal = pb[(pb["rhythm_tier"] == "wall_clock_spitaler") & (pb["cohort"] == "IRIDIA")].iloc[0]
    wc_ep = pd.read_parquet(ps.RUN_DIR / "aim2/wall_clock_reconstructed_episodes.parquet")
    rc_ep = pd.read_parquet(ps.RUN_DIR / "aim2/reconstructed_episodes.parquet")
    rc_ir = rc_ep[rc_ep["cohort"] == "IRIDIA"]

    w_mm, h_mm = 178.0, 92.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 3, wspace=0.35)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.20, y=1.06)
    cats = ["Patients", "Native runs", "Recon eps"]
    x = np.arange(len(cats))
    v1 = [int(rec_al["n_patients"]), int(rec_al["n_native_runs"]), int(rec_al["n_recon_episodes"])]
    v2 = [int(cal["n_patients"]), int(cal["n_native_runs"]), int(cal["n_recon_episodes"])]
    axA.bar(x - 0.16, v1, width=0.30, color=ps.COLOR_NATIVE, label="Recording-aligned (all IRIDIA)")
    axA.bar(x + 0.16, v2, width=0.30, color=ps.COLOR_RECON, label="Calendar-day (IRIDIA ≥36 h)")
    for xi, a, b in zip(x, v1, v2):
        axA.text(xi - 0.16, a + 4, str(a), ha="center", va="bottom", fontsize=6.5)
        axA.text(xi + 0.16, b + 4, str(b), ha="center", va="bottom", fontsize=6.5)
    axA.set_xticks(x)
    axA.set_xticklabels(cats, fontsize=7.3)
    axA.set_ylim(0, 310)
    axA.set_ylabel("Sample count")
    axA.set_title("IRIDIA-AF sample yield", loc="left", fontsize=8.4)
    axA.legend(loc="upper right", fontsize=5.9)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.20, y=1.06)
    d1 = np.sort(rc_ir["dur_sec"].to_numpy(float) / 3600.0)
    d2 = np.sort(wc_ep["dur_sec"].to_numpy(float) / 3600.0)
    axB.step(d1, np.arange(1, len(d1) + 1) / len(d1), where="post", color=ps.COLOR_NATIVE, lw=1.45, label=f"Recording-aligned (n={len(d1)})")
    axB.step(d2, np.arange(1, len(d2) + 1) / len(d2), where="post", color=ps.COLOR_RECON, linestyle="--", lw=1.45, label=f"Calendar-day (n={len(d2)})")
    axB.set_xscale("log")
    axB.set_xlabel("Reconstructed duration (h, log)")
    axB.set_ylabel("ECDF")
    axB.set_title("Reconstructed duration ECDF", loc="left", fontsize=8.4)
    axB.legend(loc="upper left", fontsize=6.2)

    axC = fig.add_subplot(gs[0, 2])
    ps.add_panel_label(axC, "C", x=-0.20, y=1.06)
    axC.axvline(0, color="#333333", linestyle="--", lw=0.9)
    for yi, (lbl, row, col) in enumerate([("Calendar-day\n(≥36 h IRIDIA)", cal, ps.COLOR_RECON), ("Recording-aligned\n(all IRIDIA)", rec_al, ps.COLOR_NATIVE)]):
        dk, lo, hi = float(row["delta_frailty_k"]), float(row["delta_frailty_k_ci_lo"]), float(row["delta_frailty_k_ci_hi"])
        axC.errorbar([dk], [yi], xerr=[[dk - lo], [hi - dk]], fmt="o", markersize=4.5, color=col, ecolor=col, lw=1.4, capsize=2.4)
        axC.text(dk, yi + 0.18, f"{dk:+.3f} [{lo:.3f}, {hi:.3f}]", ha="center", va="bottom", fontsize=6.6)
    axC.set_yticks([0, 1])
    axC.set_yticklabels(["Calendar-day\n(≥36 h only)", "Recording-\naligned"], fontsize=7.0)
    axC.set_ylim(-0.5, 1.6)
    axC.set_xlim(-0.05, 1.38)
    axC.set_xlabel("Paired Δk (95% bootstrap CI)")
    axC.set_title("IRIDIA-AF Δk comparison", loc="left", fontsize=8.4)

    cap = (
        "Supplementary Figure S9. Comparison between recording-aligned 24-h aggregation (136 reconstructed episodes, 101 patients) and "
        "wall-clock midnight-aligned calendar-day aggregation (68 reconstructed episodes, 45 patients), restricted strictly to multi-day ≥36-h "
        "IRIDIA-AF recordings where complete calendar days exist (not pooled with 24-h SHDB-AF/LTAFDB recordings)."
    )
    ps.save_pub_figure(fig, "supplementary", "S09_calendar_vs_recording_aggregation", cap,
                       [ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv", ps.RUN_DIR / "aim2/wall_clock_reconstructed_episodes.parquet"],
                       "scripts/03_generate_supplementary_figures.py", "IRIDIA-AF: 101 pts (recording-aligned) vs 45 pts (>=36 h calendar-day)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S10 — Paired Bootstrap Distributions
# ---------------------------------------------------------------------------
def make_s10() -> None:
    rep = pd.read_csv(ps.RUN_DIR / "aim2/paired_bootstrap_replicates.csv")
    pb = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    r_pool = rep[(rep["rhythm_tier"] == "harmonized_annotation") & (rep["cohort"] == "POOLED")]
    p_pool = pb[(pb["rhythm_tier"] == "harmonized_annotation") & (pb["cohort"] == "POOLED")].iloc[0]

    # Compute exact 300 paired bootstrap replicates for median ratio and delta P(1h | 5m) on the matched dataset
    nat = pd.read_csv(ps.RUN_DIR / "aim2/matched_eligibility_run_ledger.csv")
    rec = pd.read_parquet(ps.RUN_DIR / "aim2/reconstructed_episodes.parquet")
    nat["pat_key"] = nat["cohort"].astype(str) + "||" + nat["patient"].astype(str)
    rec["pat_key"] = rec["cohort"].astype(str) + "||" + rec["patient"].astype(str)
    u_pats = np.sort(nat["pat_key"].unique())
    nat_g = [nat.loc[nat["pat_key"] == p, "dur_sec"].to_numpy(float) for p in u_pats]
    rec_g = [rec.loc[rec["pat_key"] == p, "dur_sec"].to_numpy(float) for p in u_pats]
    rng = np.random.default_rng(20260101)
    med_ratios, dp_vals = [], []
    for _ in range(300):
        idx = rng.integers(0, len(u_pats), size=len(u_pats))
        dn = np.concatenate([nat_g[i] for i in idx])
        dr = np.concatenate([rec_g[i] for i in idx])
        med_ratios.append(float(np.median(dr) / np.median(dn)))
        rn = dn[dn > 300.0]
        rr = dr[dr > 300.0]
        pn = float(np.mean(rn <= 3900.0)) if len(rn) else np.nan
        pr = float(np.mean(rr <= 3900.0)) if len(rr) else np.nan
        dp_vals.append(100.0 * (pr - pn))

    w_mm, h_mm = 178.0, 76.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 3, wspace=0.35)

    panels = [
        ("A", r_pool["delta_frailty_k"].to_numpy(float), float(p_pool["delta_frailty_k"]), float(p_pool["delta_frailty_k_ci_lo"]), float(p_pool["delta_frailty_k_ci_hi"]), "Paired Δk (recon − native)", 0.0),
        ("B", np.asarray(med_ratios), float(p_pool["recon_median_dur_sec"] / p_pool["native_median_dur_sec"]), float(np.percentile(med_ratios, 2.5)), float(np.percentile(med_ratios, 97.5)), "Median duration ratio (recon / native)", 1.0),
        ("C", np.asarray(dp_vals), 100.0 * float(p_pool["delta_p_term_lm_1h"]), float(np.percentile(dp_vals, 2.5)), float(np.percentile(dp_vals, 97.5)), "ΔP_1h at 5 min (pp)", 0.0),
    ]
    for j, (plbl, arr, pt, lo, hi, xlab, ref) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ps.add_panel_label(ax, plbl, x=-0.20, y=1.06)
        ax.hist(arr, bins=22, color=ps.COLOR_NATIVE, alpha=0.65, edgecolor="#FFFFFF", linewidth=0.5)
        ax.axvline(pt, color="#111111", lw=1.4, label=f"Point est: {pt:.3g}")
        ax.axvline(lo, color=ps.COLOR_RECON, linestyle="--", lw=1.1, label=f"95% CI: [{lo:.3g}, {hi:.3g}]")
        ax.axvline(hi, color=ps.COLOR_RECON, linestyle="--", lw=1.1)
        ax.axvline(ref, color="#6B7280", linestyle=":", lw=0.9)
        ax.set_xlabel(xlab)
        if j == 0:
            ax.set_ylabel("Bootstrap replicates (n = 300)")
        ax.legend(loc="upper right", fontsize=6.0)

    cap = (
        "Supplementary Figure S10. Paired patient-clustered bootstrap distributions (n = 300 replicates, 173 matched patients) for the primary pooled "
        "Weibull-shape shift Δk (A), median duration ratio (B), and 1-h conditional termination change from 5 min in percentage points (C). "
        "Solid vertical lines denote point estimates; dashed lines denote 2.5th and 97.5th percentile bounds."
    )
    ps.save_pub_figure(fig, "supplementary", "S10_bootstrap_distributions", cap,
                       [ps.RUN_DIR / "aim2/paired_bootstrap_replicates.csv", ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv"],
                       "scripts/03_generate_supplementary_figures.py", "300 paired patient-bootstrap replicates (173 pts)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S11 — Frailty Identifiability Diagnostic
# ---------------------------------------------------------------------------
def make_s11() -> None:
    ida = pd.read_csv(ps.RUN_DIR / "aim2/bootstrap_identifiability_audit.csv")
    sub_ida = ida[(ida["rhythm_tier"] == "harmonized_annotation") & (ida["frame"] == "recording_24h_windows")].set_index("cohort")
    rep = pd.read_csv(ps.RUN_DIR / "aim2/paired_bootstrap_replicates.csv")
    r_prim = rep[rep["rhythm_tier"] == "harmonized_annotation"]

    w_mm, h_mm = 178.0, 90.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 3, wspace=0.35)

    cohs = ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]
    # Panel A: Single-episode patient proportion & theta boundary hits (%)
    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.22, y=1.06)
    x = np.arange(len(cohs))
    s_frac = [100.0 * float(sub_ida.loc[c, "frac_single_ep_patients_recon"]) for c in cohs]
    b_hits = [100.0 * float(sub_ida.loc[c, "n_boundary_hit_theta_rec"]) / 300.0 for c in cohs]
    axA.bar(x - 0.16, s_frac, width=0.30, color="#6B7280", label="Single-episode patients (%)")
    axA.bar(x + 0.16, b_hits, width=0.30, color=ps.COLOR_RECON, label="θ boundary hits (%)")
    axA.set_xticks(x)
    axA.set_xticklabels(["IRIDIA", "SHDB", "LTAFDB", "Pooled"], fontsize=7.0)
    axA.set_ylim(0, 115)
    axA.set_ylabel("Percentage (%)")
    axA.set_title("Reconstructed cluster sparsity", loc="left", fontsize=8.4)
    axA.legend(loc="upper left", fontsize=6.0)

    # Panel B: Bootstrap distribution of reconstructed k across cohorts (showing LTAFDB/SHDB upper tails!)
    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.20, y=1.06)
    for i, c in enumerate(cohs):
        vals = np.clip(r_prim.loc[r_prim["cohort"] == c, "recon_frailty_k"].to_numpy(float), 0.1, 25.0)
        q05, q50, q95 = np.percentile(vals, [2.5, 50, 97.5])
        axB.vlines(i, q05, q95, color=ps.COHORT_COLORS[c], lw=1.6)
        axB.scatter([i], [q50], color=ps.COHORT_COLORS[c], s=26, zorder=4)
        axB.scatter(np.full(len(vals), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(vals)), vals, s=4, color=ps.COHORT_COLORS[c], alpha=0.25)
    axB.set_yscale("log")
    axB.set_xticks(np.arange(len(cohs)))
    axB.set_xticklabels(["IRIDIA", "SHDB", "LTAFDB", "Pooled"], fontsize=7.0)
    axB.set_ylabel("Bootstrap recon frailty k (log)")
    axB.set_title("Reconstructed k bootstrap tails", loc="left", fontsize=8.4)

    # Panel C: Frailty theta_rec bootstrap distribution (log)
    axC = fig.add_subplot(gs[0, 2])
    ps.add_panel_label(axC, "C", x=-0.20, y=1.06)
    for i, c in enumerate(cohs):
        vals = np.clip(r_prim.loc[r_prim["cohort"] == c, "recon_frailty_theta"].to_numpy(float), 1e-6, 500.0)
        q05, q50, q95 = np.percentile(vals, [5, 50, 95])
        axC.vlines(i, q05, q95, color=ps.COHORT_COLORS[c], lw=1.6)
        axC.scatter([i], [q50], color=ps.COHORT_COLORS[c], s=26, zorder=4)
    axC.set_yscale("log")
    axC.set_xticks(np.arange(len(cohs)))
    axC.set_xticklabels(["IRIDIA", "SHDB", "LTAFDB", "Pooled"], fontsize=7.0)
    axC.set_ylabel("Bootstrap recon frailty θ (log)")
    axC.set_title("Frailty variance θ identifiability", loc="left", fontsize=8.4)

    cap = (
        "Supplementary Figure S11. Frailty parameter identifiability in daily-burden reconstructed episodes across cohorts (300 bootstrap replicates per stratum). "
        "Because 100% of LTAFDB patients (28/28) and 95.5% of SHDB-AF patients (42/44) contribute only a single reconstructed episode, patient-level "
        "frailty variance θ is poorly identified in single-cohort reconstructed fits, yielding frequent boundary hits (A) and extreme upper-tail k/θ replicates (B, C). "
        "Pooling across cohorts (173 patients, 210 episodes) stabilizes estimation without boundary hits on k."
    )
    ps.save_pub_figure(fig, "supplementary", "S11_frailty_identifiability", cap,
                       [ps.RUN_DIR / "aim2/bootstrap_identifiability_audit.csv", ps.RUN_DIR / "aim2/paired_bootstrap_replicates.csv"],
                       "scripts/03_generate_supplementary_figures.py", "Bootstrap identifiability across 4 matched strata", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S12 — Delayed-Entry Likelihood Verification (Simulated Fixtures)
# ---------------------------------------------------------------------------
def make_s12() -> None:
    dl = pd.read_csv(ps.RUN_DIR / "aim1/delayed_entry_likelihood_verification.csv")

    w_mm, h_mm = 135.0, 82.0
    fig, ax = plt.subplots(figsize=ps.mm_size(w_mm, h_mm))
    lbls = [
        "Fixture A (SIMULATED)\nDelayed entry ≥300 s",
        "Fixture B (SIMULATED)\n30 s–24 h selection",
        "Fixture C (SIMULATED)\nHeterogeneous mixture",
    ]
    y = np.arange(len(dl))[::-1]
    for yi, r in zip(y, dl.itertuples(index=False)):
        ax.scatter([r.true_k], [yi + 0.16], marker="D", s=42, color="#111111", zorder=5, label="True generative k" if yi == 2 else "")
        ax.scatter([r.recovered_k_lt], [yi], marker="o", s=40, color=ps.COLOR_NATIVE, zorder=5, label="Left-truncated frailty MLE" if yi == 2 else "")
        if np.isfinite(r.naive_untrunc_k):
            ax.scatter([r.naive_untrunc_k], [yi - 0.16], marker="^", s=40, color=ps.COLOR_RECON, zorder=5, label="Naive untruncated MLE" if yi == 2 else "")
        ax.plot([min(r.true_k, r.recovered_k_lt), max(r.true_k, r.recovered_k_lt)], [yi + 0.08, yi + 0.08], color="#9CA3AF", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=7.4)
    ax.set_xlim(0.0, 1.45)
    ax.set_xlabel("Weibull shape k")
    ax.set_title("Simulated left-truncated shared-gamma-frailty likelihood verification", loc="left", fontsize=8.8)
    ax.legend(loc="lower right", fontsize=6.8)

    cap = (
        "Supplementary Figure S12. Validation of the left-truncated shared-gamma-frailty Weibull likelihood on three prespecified SIMULATED parameter-recovery fixtures "
        "(A: conditional delayed entry ≥300 s; B: single-population 30 s–24 h window selection; C: heterogeneous two-component frailty mixture). "
        "Left-truncated frailty estimation recovers true shape parameters closely, whereas ignoring left-truncation produces severe directional bias."
    )
    ps.save_pub_figure(fig, "supplementary", "S12_delayed_entry_likelihood_verification", cap,
                       [ps.RUN_DIR / "aim1/delayed_entry_likelihood_verification.csv"],
                       "scripts/03_generate_supplementary_figures.py", "3 prespecified synthetic simulation fixtures (not clinical data)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S13 — Patient Influence Analysis (LOPO & High-Contributor Exclusion)
# ---------------------------------------------------------------------------
def make_s13() -> None:
    lopo = pd.read_csv(ps.SOURCE_DATA_DIR / "S13_patient_influence_lopo.csv")
    ch = pd.read_csv(ps.RUN_DIR / "aim1/cohort_hierarchy_summary.csv").set_index("stratum")

    w_mm, h_mm = 178.0, 88.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.58)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    lopo_s = lopo.sort_values("lopo_delta_k").reset_index(drop=True)
    full_dk = float(lopo_s["full_delta_k"].iloc[0])
    axA.axhline(full_dk, color="#111111", linestyle="-", lw=1.2, label=f"Full matched Δk = {full_dk:+.3f}")
    axA.axhline(0.0, color="#6B7280", linestyle=":", lw=0.9)
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        m = lopo_s["cohort"] == coh
        axA.scatter(np.where(m)[0], lopo_s.loc[m, "lopo_delta_k"], s=10, color=ps.COHORT_COLORS[coh], alpha=0.8, label=ps.COHORT_LABELS[coh])
    axA.set_ylim(-0.02, 0.55)
    axA.set_xlabel("Omitted patient rank (173 LOPO fits)")
    axA.set_ylabel("Leave-one-patient-out Δk")
    axA.set_title("LOPO stability of paired Δk", loc="left", fontsize=8.4)
    axA.legend(loc="lower right", fontsize=6.4)
    axA.text(0.04, 0.94, f"Range across all 173 LOPO omits:\n[{lopo_s['lopo_delta_k'].min():+.3f}, {lopo_s['lopo_delta_k'].max():+.3f}]",
             transform=axA.transAxes, va="top", fontsize=6.8, color="#111111")

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.22, y=1.06)
    mc = pd.read_csv(ps.RUN_DIR / "aim1/model_comparison_frailty.csv").set_index("stratum")
    items = [
        ("POOLED_all", "All pooled runs\n(n=4,337; 268 pts)"),
        ("POOLED_no_super_contributors", "Excl top-12 pts\n(n=1,973; 256 pts)"),
    ]
    for yi, (st, lbl) in enumerate(items):
        r = mc.loc[st]
        k, lo, hi = float(r["frailty_wb_k"]), float(r["frailty_wb_k_ci_lo"]), float(r["frailty_wb_k_ci_hi"])
        axB.errorbar([k], [yi], xerr=[[k - lo], [hi - k]], fmt="D", markersize=4.8, color=ps.COLOR_NATIVE, ecolor=ps.COLOR_NATIVE, lw=1.4, capsize=2.5)
        axB.text(hi + 0.02, yi, f"k = {k:.3f}\n[{lo:.3f}–{hi:.3f}]", ha="left", va="center", fontsize=6.8)
    axB.axvline(1.0, color="#444444", linestyle=":", lw=1.0)
    axB.set_yticks([0, 1])
    axB.set_yticklabels([x[1] for x in items], fontsize=7.0)
    axB.set_ylim(-0.5, 1.6)
    axB.set_xlim(0.45, 1.08)
    axB.set_xlabel("Native AF frailty Weibull k")
    axB.set_title("Native k without top-12 pts", loc="left", fontsize=8.4)

    cap = (
        "Supplementary Figure S13. Patient-level influence diagnostics. A, Exhaustive leave-one-patient-out (LOPO) sensitivity of the paired "
        "aggregation effect Δk across all 173 matched patients; Δk remained strictly positive within [+0.399, +0.461] regardless of which patient was excluded. "
        "B, Exclusion of the top 12 episode-count patients in Aim 1 (4,337 to 1,973 known-onset runs) preserves declining termination hazard (k = 0.538 vs 0.584)."
    )
    ps.save_pub_figure(fig, "supplementary", "S13_patient_influence_analysis", cap,
                       [ps.SOURCE_DATA_DIR / "S13_patient_influence_lopo.csv", ps.RUN_DIR / "aim1/model_comparison_frailty.csv"],
                       "scripts/03_generate_supplementary_figures.py", "173 matched patients (LOPO) / 268 Aim 1 patients", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S14 — SHDB-AF Clinical Subgroup Analysis
# ---------------------------------------------------------------------------
def make_s14() -> None:
    mc = pd.read_csv(ps.RUN_DIR / "aim1/model_comparison_frailty.csv").set_index("stratum")
    sg = pd.read_csv(ps.RUN_DIR / "secondary/shdb_subgroups.csv").set_index("subgroup")

    w_mm, h_mm = 178.0, 88.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.35)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.22, y=1.06)
    subs = [
        ("SHDB_PAF", "Paroxysmal AF"),
        ("SHDB_PerAF", "Persistent AF"),
        ("SHDB_prior_ablation_yes", "Prior AF ablation: Yes"),
        ("SHDB_prior_ablation_no", "Prior AF ablation: No"),
        ("SHDB_any_AAD_yes", "Any AAD/BB: Yes"),
        ("SHDB_any_AAD_no", "Any AAD/BB: No"),
    ]
    y = np.arange(len(subs))[::-1]
    axA.axvline(1.0, color="#444444", linestyle=":", lw=1.0)
    for yi, (st, lbl) in zip(y, subs):
        r = mc.loc[st]
        k, lo, hi = float(r["frailty_wb_k"]), float(r["frailty_wb_k_ci_lo"]), float(r["frailty_wb_k_ci_hi"])
        axA.errorbar([k], [yi], xerr=[[k - lo], [hi - k]], fmt="o", markersize=4.2, color=ps.COLOR_SHDB, ecolor=ps.COLOR_SHDB, lw=1.35, capsize=2.2)
        axA.text(hi + 0.02, yi, f"k={k:.3f} (n={int(r['n_runs'])}, {int(r['n_patients'])} pts)", va="center", ha="left", fontsize=6.5)
    axA.set_yticks(y)
    axA.set_yticklabels([s[1] for s in subs], fontsize=7.2)
    axA.set_xlim(0.35, 1.15)
    axA.set_xlabel("Frailty-adjusted Weibull shape k (95% CI)")
    axA.set_title("SHDB-AF termination hazard by clinical subgroup", loc="left", fontsize=8.4)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.20, y=1.06)
    ind_grps = ["AF monitoring after ablation", "Palpitation"]
    x = np.arange(2)
    p60 = [100 * float(sg.loc[g, "reinit_60s_prop"]) for g in ind_grps]
    p360 = [100 * float(sg.loc[g, "reinit_360s_prop"]) for g in ind_grps]
    axB.bar(x - 0.16, p60, width=0.30, color=ps.COLOR_NATIVE, label="Recurrence ≤60 s")
    axB.bar(x + 0.16, p360, width=0.30, color=ps.COLOR_SHDB, label="Recurrence ≤6 min")
    for xi, (g, a, b) in enumerate(zip(ind_grps, p60, p360)):
        axB.text(xi - 0.16, a + 1.5, f"{a:.1f}%", ha="center", va="bottom", fontsize=6.8)
        axB.text(xi + 0.16, b + 1.5, f"{b:.1f}%", ha="center", va="bottom", fontsize=6.8)
        axB.text(xi, -11, f"n={int(sg.loc[g,'n_termination_events'])} ev / {int(sg.loc[g,'n_records_with_af'])} rec", ha="center", va="top", fontsize=6.4, color="#444444")
    axB.set_xticks(x)
    axB.set_xticklabels(["Post-ablation\nmonitoring", "Palpitation\nevaluation"], fontsize=7.2)
    axB.set_ylim(0, 88)
    axB.set_ylabel("Early AF recurrence (%)")
    axB.set_title("Recurrence by Holter indication (GEE p=0.18 at 60s)", loc="left", fontsize=8.4)
    axB.legend(loc="upper left", fontsize=6.6)

    cap = (
        "Supplementary Figure S14. SHDB-AF clinical subgroup analyses stratified by AF classification, prior ablation, antiarrhythmic therapy (A), "
        "and Holter indication (B), showing independent patient/recording counts. Observational differences do not establish causal treatment effects."
    )
    ps.save_pub_figure(fig, "supplementary", "S14_shdb_clinical_subgroups", cap,
                       [ps.RUN_DIR / "aim1/model_comparison_frailty.csv", ps.RUN_DIR / "secondary/shdb_subgroups.csv"],
                       "scripts/03_generate_supplementary_figures.py", "SHDB-AF annotated AF cohort (n=65 patients, 729 known-onset runs)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S15 — Biomarker Complete-Case Eligibility Attrition
# ---------------------------------------------------------------------------
def make_s15() -> None:
    ef = pd.read_csv(ps.RUN_DIR / "aim3/eligibility_flow.csv")
    ef_p = ef[ef["cohort"] == "POOLED"].set_index("gate")
    t3 = pd.read_csv(ps.RUN_DIR / "aim3/table3_primary_hrs.csv")

    w_mm, h_mm = 178.0, 96.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.35)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.22, y=1.06)
    gates = [
        ("2_stage4_qualifying_terminations_ge30s", "Qualifying terminations (≥30 s AF)"),
        ("3_full_terminal_window_ge300s", "Full terminal window (≥300 s AF)"),
        ("4_terminal_sqi_pass", "Terminal SQI passed"),
        ("5b_marker_eligible_pmva_nonnull", "Post-A sinus & SQI valid (marker eligible)"),
        ("6_landmark_120s_untruncated_postA", "Landmark ≥120 s post-offset (unbiased)"),
        ("7_complete_case_with_pac_coupling", "Complete-case (with PAC coupling)"),
    ]
    y = np.arange(len(gates))[::-1]
    for yi, (gk, glbl) in zip(y, gates):
        r = ef_p.loc[gk]
        ne, np_c = int(r["n_events"]), int(r["n_patients"])
        axA.barh([yi], [ne], height=0.52, color=ps.COLOR_NATIVE if yi > 1 else "#6B7280")
        axA.text(ne + 40, yi, f"{ne:,} events ({np_c} pts)", va="center", ha="left", fontsize=6.8)
    axA.set_yticks(y)
    axA.set_yticklabels([g[1] for g in gates], fontsize=6.9)
    axA.set_xlim(0, 3250)
    axA.set_xlabel("Eligible termination events")
    axA.set_title("Biomarker cohort filtering & selection", loc="left", fontsize=8.6)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.16, y=1.06)
    # Contrast event rates & population sizes between full events vs marker eligible vs landmark 120s/720s
    m_rows = [
        ("all_events_history_only", "All qualifying offsets"),
        ("marker_eligible_449_pac_count", "Marker-eligible (Window A)"),
        ("landmark_120s_untruncated", "Landmark ≥120 s"),
        ("landmark_720s_H4b_PMV_A", "Landmark ≥720 s (Window D)"),
    ]
    xb = np.arange(len(m_rows))
    rates = []
    texts = []
    for mk, ml in m_rows:
        r = t3[t3["model"] == mk].iloc[0]
        rate = 100.0 * float(r["n_reinit"]) / float(r["n_events"])
        rates.append(rate)
        texts.append(f"{int(r['n_reinit'])}/{int(r['n_events'])}")
    axB.bar(xb, rates, width=0.45, color="#4B5563")
    for xi, (rt, tx) in enumerate(zip(rates, texts)):
        axB.text(xi, rt + 1.5, f"{rt:.1f}%\n({tx})", ha="center", va="bottom", fontsize=6.8)
    axB.set_xticks(xb)
    axB.set_xticklabels([m[1] for m in m_rows], fontsize=6.7, rotation=12, ha="right")
    axB.set_ylim(0, 108)
    axB.set_ylabel("Observed reinitiation proportion (%)")
    axB.set_title("Loss of rapid (<120 s) events across landmark gates", loc="left", fontsize=8.6)

    cap = (
        "Supplementary Figure S15. Selection from 2,346 qualifying AF terminations to 336–449 surface-ECG biomarker-eligible events (A), "
        "and corresponding reduction in observed rapid reinitiations across post-termination landmark windows (B). Post-termination sinus "
        "window requirements selectively exclude rapid reinitiations occurring during the initial 120–720 s."
    )
    ps.save_pub_figure(fig, "supplementary", "S15_biomarker_complete_case_eligibility", cap,
                       [ps.RUN_DIR / "aim3/eligibility_flow.csv", ps.RUN_DIR / "aim3/table3_primary_hrs.csv"],
                       "scripts/03_generate_supplementary_figures.py", "2,346 qualifying AF terminations down to 336 complete cases", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S16 — ECG Biomarker Hazard-Ratio Forest Plot (Null-Retaining)
# ---------------------------------------------------------------------------
def make_s16() -> None:
    t3 = pd.read_csv(ps.RUN_DIR / "aim3/table3_primary_hrs.csv")
    pmv = pd.read_csv(ps.RUN_DIR / "aim3/pmva_specification_curve.csv")

    w_mm, h_mm = 178.0, 128.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.72)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.28, y=1.05)
    preds = [
        ("log_dur", "Log AF duration"),
        ("AFR_DF_mean", "AFR mean"),
        ("AFR_DF_slope", "AFR slope (5m)"),
        ("fwave_SampEn_mean", "f-wave SampEn"),
        ("VCC", "VCC"),
        ("RR_mean", "Mean R–R"),
        ("PMV_A", "PMV (0–120 s)"),
        ("PAC_count_A", "PAC count"),
        ("first_PAC_coupling_ms", "1st PAC coupling"),
        ("cum_af_sec_before_t0", "Prior AF sum"),
    ]
    y = np.arange(len(preds))[::-1]
    axA.axvline(1.0, color="#333333", linestyle="--", lw=0.9)
    m449 = t3[t3["model"] == "marker_eligible_449_pac_count"].set_index("predictor")
    m336 = t3[t3["model"] == "primary_marker_eligible_complete_case"].set_index("predictor")
    m120 = t3[t3["model"] == "landmark_120s_untruncated"].set_index("predictor")
    for yi, (pk, plbl) in zip(y, preds):
        src_df = m336 if pk == "first_PAC_coupling_ms" else m449
        if pk in src_df.index:
            r = src_df.loc[pk]
            hr, lo, hi = float(r["hr_per_sd"]), float(r["hr_ci_lo"]), float(r["hr_ci_hi"])
            axA.errorbar([hr], [yi + 0.12], xerr=[[hr - lo], [hi - hr]], fmt="o", markersize=4.0, color=ps.COLOR_NATIVE, ecolor=ps.COLOR_NATIVE, lw=1.3, capsize=2.0,
                         label="Primary / Win A (336–449)" if yi == y[0] else "")
        if pk in m120.index:
            r2 = m120.loc[pk]
            hr2, lo2, hi2 = float(r2["hr_per_sd"]), float(r2["hr_ci_lo"]), float(r2["hr_ci_hi"])
            axA.errorbar([hr2], [yi - 0.12], xerr=[[hr2 - lo2], [hi2 - hr2]], fmt="s", markersize=3.6, color="#6B7280", ecolor="#6B7280", lw=1.2, capsize=2.0,
                         label="≥120-s landmark (339)" if yi == y[0] else "")
    axA.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    axA.set_xticks([0.4, 0.7, 1.0, 1.5, 2.2])
    axA.set_xticklabels(["0.4", "0.7", "1.0", "1.5", "2.2"])
    axA.xaxis.set_minor_formatter(NullFormatter())
    axA.set_yticks(y)
    axA.set_yticklabels([p[1] for p in preds], fontsize=7.0)
    axA.set_xlim(0.30, 2.5)
    axA.set_xlabel("Hazard ratio per SD (95% CI)")
    axA.set_title("Prespecified ECG & history HRs", loc="left", fontsize=8.4)
    axA.legend(loc="lower left", fontsize=5.8)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.28, y=1.05)
    yp = np.arange(len(pmv))[::-1]
    axB.axvline(1.0, color="#333333", linestyle="--", lw=0.9)
    pmv_lbls = {
        "primary_marker_eligible_complete_case": "Complete-case (336)",
        "marker_eligible_449_pac_count": "Window A (449)",
        "ecg_markers_only_449": "ECG-only (449)",
        "landmark_120s_untruncated": "Landmark 120 s (339)",
        "landmark_720s_H4b_PMV_A": "Lm 720 s PMV_A (270)",
        "landmark_720s_H4b_PMV_D": "Lm 720 s PMV_D (270)",
        "H4b_ge30s_landmark720_PMV_A": "≥30s, lm 720s A (322)",
        "H4b_ge30s_landmark720_PMV_D": "≥30s, lm 720s D (322)",
        "no_super_contributors_clean": "Excl top-12 pts (414)",
    }
    for yi, r in zip(yp, pmv.itertuples(index=False)):
        axB.errorbar([r.hr_per_sd], [yi], xerr=[[r.hr_per_sd - r.hr_ci_lo], [r.hr_ci_hi - r.hr_per_sd]],
                     fmt="o", markersize=4.0, color="#374151", ecolor="#374151", lw=1.3, capsize=2.0)
    axB.set_xscale("log")
    axB.set_xticks([0.7, 1.0, 1.4])
    axB.set_xticklabels(["0.7", "1.0", "1.4"])
    axB.set_yticks(yp)
    axB.set_yticklabels([pmv_lbls.get(r.model, r.model) for r in pmv.itertuples(index=False)], fontsize=6.6)
    axB.set_xlim(0.65, 1.65)
    axB.set_xlabel("PMV hazard ratio per SD (95% robust CI)")
    axB.set_title("PMV specification sensitivity (predominantly null)", loc="left", fontsize=8.4)

    cap = (
        "Supplementary Figure S16. Exploratory Cox hazard ratios for prespecified surface-ECG markers and clinical history predictors (A), "
        "and specification curve for post-termination P-wave morphological variability (PMV) across complete-case and unbiased landmark definitions (B). "
        "All null estimates are retained; isolated nominally significant Window-A PMV associations attenuated to null in unbiased ≥120-s and ≥720-s landmarks."
    )
    ps.save_pub_figure(fig, "supplementary", "S16_ecg_biomarker_associations", cap,
                       [ps.RUN_DIR / "aim3/table3_primary_hrs.csv", ps.RUN_DIR / "aim3/pmva_specification_curve.csv"],
                       "scripts/03_generate_supplementary_figures.py", "Marker-eligible events (n=270 to n=449)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S17 — Cross-Cohort External Prediction & Calibration
# ---------------------------------------------------------------------------
def make_s17() -> None:
    loco = pd.read_csv(ps.RUN_DIR / "aim3/tableS3_loco_validation.csv")
    cal = pd.read_csv(ps.RUN_DIR / "aim3/loco_calibration_bins.csv")

    w_mm, h_mm = 178.0, 88.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs = fig.add_gridspec(1, 2, wspace=0.28)

    axA = fig.add_subplot(gs[0, 0])
    ps.add_panel_label(axA, "A", x=-0.16, y=1.06)
    models = [("history_only_matched_449", "History-only", ps.COLOR_NATIVE), ("ecg_markers_only_449", "ECG-only", "#6B7280"), ("marker_eligible_449_pac_count", "Combined", ps.COLOR_RECON)]
    splits = [("5fold_patient_CV", "5-fold CV\n(mean)"), ("IRIDIA", "LOCO:\nIRIDIA-AF"), ("SHDB", "LOCO:\nSHDB-AF"), ("LTAFDB", "LOCO:\nLTAFDB")]
    x = np.arange(len(splits))
    bw = 0.25
    for i, (ms, ml, col) in enumerate(models):
        vals = []
        for sp_t, _ in splits:
            if sp_t == "5fold_patient_CV":
                sub = loco[(loco["model_spec"] == ms) & (loco["validation_type"] == "5fold_patient_CV")]
            else:
                sub = loco[(loco["model_spec"] == ms) & (loco["validation_type"] == "LOCO") & (loco["split"] == sp_t)]
            vals.append(float(sub["harrell_c"].mean()) if not sub.empty else np.nan)
        axA.bar(x + (i - 1) * bw, vals, width=bw, color=col, label=ml)
        for xi, v in zip(x + (i - 1) * bw, vals):
            if np.isfinite(v):
                axA.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0)
    axA.axhline(0.5, color="#333333", linestyle=":", lw=0.9)
    axA.set_xticks(x)
    axA.set_xticklabels([s[1] for s in splits], fontsize=7.0)
    axA.set_ylim(0.4, 0.88)
    axA.set_ylabel("Harrell C-index (descriptive comparison)")
    axA.set_title("Matched n = 449 external discrimination", loc="left", fontsize=8.6)
    axA.legend(loc="upper right", fontsize=6.4)

    axB = fig.add_subplot(gs[0, 1])
    ps.add_panel_label(axB, "B", x=-0.16, y=1.06)
    axB.plot([0, 1], [0, 1], color="#333333", linestyle="--", lw=0.9, label="Ideal calibration")
    for coh in ["IRIDIA", "SHDB", "LTAFDB"]:
        sub = cal[cal["held_out_cohort"] == coh].sort_values("bin")
        sl = loco[(loco["model_spec"] == "marker_eligible_449_pac_count") & (loco["validation_type"] == "LOCO") & (loco["split"] == coh)].iloc[0]["calibration_slope"]
        axB.plot(sub["pred_risk_360s"], sub["obs_risk_360s"], marker=ps.COHORT_MARKERS[coh], markersize=4.2,
                 color=ps.COHORT_COLORS[coh], lw=1.4, label=f"{ps.COHORT_LABELS[coh]} (slope={sl:.2f})")
    axB.set_xlim(0, 1.03)
    axB.set_ylim(0, 1.05)
    axB.set_xlabel("Predicted 6-min AF recurrence probability")
    axB.set_ylabel("Observed 6-min AF recurrence proportion")
    axB.set_title("LOCO combined-model calibration (miscalibration)", loc="left", fontsize=8.6)
    axB.legend(loc="lower right", fontsize=6.4)

    cap = (
        "Supplementary Figure S17. Matched-sample (n = 449) 5-fold patient-level cross-validation and leave-one-cohort-out (LOCO) validation "
        "comparing History-only, ECG-only, and Combined models (A; labeled descriptive because paired uncertainty intervals on C-index differences were not computed) "
        "and external 6-min recurrence calibration curves (B), showing systematic over-prediction in held-out IRIDIA-AF and under-prediction in LTAFDB."
    )
    ps.save_pub_figure(fig, "supplementary", "S17_cross_cohort_prediction", cap,
                       [ps.RUN_DIR / "aim3/tableS3_loco_validation.csv", ps.RUN_DIR / "aim3/loco_calibration_bins.csv"],
                       "scripts/03_generate_supplementary_figures.py", "Matched marker-eligible cohort (n=449 events, 193 pts)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S18 — Repeat-Recording Patient Trajectories (9 IRIDIA Patients)
# ---------------------------------------------------------------------------
def make_s18() -> None:
    rv = pd.read_csv(ps.RUN_DIR / "secondary/iridia_repeat_visits_audit.csv")
    icc = pd.read_csv(ps.RUN_DIR / "secondary/iridia_repeat_icc.csv")
    r_icc = icc[icc["metric"] == "reinit_360s_prop"].iloc[0]

    # Identify patients with >=2 visits having valid reinit_360s_prop
    dec = rv[rv["reinit_360s_prop"].notna()].copy()
    vc = dec.groupby("patient_id").size()
    elig_pts = sorted(vc[vc >= 2].index.tolist())
    dec = dec[dec["patient_id"].isin(elig_pts)].sort_values(["patient_id", "days_since_first_visit"])

    w_mm, h_mm = 155.0, 92.0
    fig, ax = plt.subplots(figsize=ps.mm_size(w_mm, h_mm))
    y_pos = np.arange(len(elig_pts))[::-1]
    for yi, pid in zip(y_pos, elig_pts):
        sub = dec[dec["patient_id"] == pid].sort_values("days_since_first_visit")
        props = 100.0 * sub["reinit_360s_prop"].to_numpy(float)
        # Plot per-visit markers with numerator/denominator annotations
        xs = np.arange(len(sub))
        col = ps.COLOR_RECON if pid == "patient_045" else ps.COLOR_IRIDIA
        ax.plot(xs, [yi + 0.0] * len(sub), color="#E5E7EB", lw=1.0, zorder=1)
        for xi, (_, r) in enumerate(sub.iterrows()):
            p = 100.0 * r["reinit_360s_prop"]
            ax.scatter([xi + p / 350.0], [yi], s=32 if p > 0 else 18, color=col if p > 0 else "#FFFFFF", edgecolor=col, lw=1.2, zorder=4)
            ax.text(xi + 0.06, yi + (0.14 if xi % 2 == 0 else -0.22),
                    f"V{xi+1}: {int(r['n_reinit_360s'])}/{int(r['n_qualifying_terminations'])} ({p:.0f}%)",
                    fontsize=6.4, color=col if p > 0 else "#444444", va="center", ha="left")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{p} {'(only nonzero)' if p=='patient_045' else ''}" for p in elig_pts], fontsize=7.4)
    ax.set_xlim(-0.2, 3.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Visit 1", "Visit 2", "Visit 3"])
    ax.set_title("All 9 repeat-eligible IRIDIA-AF patients (6-min recurrence numerator/denominator)", loc="left", fontsize=8.8)
    ax.text(0.98, 0.04,
            f"1/9 patients (patient_045) had nonzero\nrapid recurrence across eligible visits.\n"
            f"Raw ICC(1,1)={r_icc['icc_1_1']:.2f} collapses without patient_045\n"
            f"({int(r_icc['n_boot_undefined_zero_var'])}/500 bootstrap resamples zero-var).",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#111111",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6))

    cap = (
        "Supplementary Figure S18. Repeat-recording audit across all nine IRIDIA-AF patients contributing ≥2 recordings with decidable post-termination intervals. "
        "Numerators and denominators show observed 6-min AF reinitiations over qualifying terminations at each visit. Eight of nine patients exhibited 0% rapid "
        "recurrence across all visits, and only patient_045 contributed nonzero events (9/10 and 3/5), invalidating ICC = 0.93 as evidence of a population-wide stable trait."
    )
    ps.save_pub_figure(fig, "supplementary", "S18_repeat_recording_patient_trajectories", cap,
                       [ps.RUN_DIR / "secondary/iridia_repeat_visits_audit.csv", ps.RUN_DIR / "secondary/iridia_repeat_icc.csv"],
                       "scripts/03_generate_supplementary_figures.py", "9 repeat-eligible IRIDIA-AF patients (19 visits)", w_mm, h_mm)


# ---------------------------------------------------------------------------
# S19 — Circadian Recurrence Analysis
# ---------------------------------------------------------------------------
def make_s19() -> None:
    circ = pd.read_csv(ps.RUN_DIR / "secondary/circadian_analysis.csv")
    bins_order = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]

    w_mm, h_mm = 178.0, 92.0
    fig, ax = plt.subplots(figsize=ps.mm_size(w_mm, h_mm))
    x = np.arange(len(bins_order))
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = circ[circ["cohort"] == coh].set_index("hour_bin").loc[bins_order]
        ys = 100.0 * sub["reinit_360s_prop"].to_numpy(float)
        ns = sub["n_events"].to_numpy(int)
        # Wilson CIs on bin proportions
        lo, hi = [], []
        for p, n in zip(sub["reinit_360s_prop"].to_numpy(float), ns):
            wl, wh = ps.wilson_ci(int(round(p * n)), int(n))
            lo.append(100.0 * wl); hi.append(100.0 * wh)
        gp = float(sub["gee_cosinor_p"].iloc[0])
        col = ps.COHORT_COLORS[coh]
        ax.errorbar(x + ({"IRIDIA": -0.12, "SHDB": -0.04, "LTAFDB": 0.04, "POOLED": 0.12}[coh]),
                    ys, yerr=[ys - np.array(lo), np.array(hi) - ys],
                    color=col, marker=ps.COHORT_MARKERS[coh], markersize=4.0, lw=1.35, capsize=2.0,
                    linestyle="-" if coh in ("IRIDIA", "POOLED") else ps.COHORT_LINESTYLES[coh],
                    label=f"{ps.COHORT_LABELS[coh]} (GEE cosinor p={gp:.3f})")
        if coh in ("IRIDIA", "LTAFDB"):
            for xi, yv, nv in zip(x, ys, ns):
                ax.text(xi, yv + (-5.5 if coh == "IRIDIA" else 4.5), f"n={nv}", ha="center", va="center", fontsize=5.8, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(bins_order)
    ax.set_ylim(-2, 108)
    ax.set_xlabel("Recording clock time bin (4-hour intervals)")
    ax.set_ylabel("6-min AF recurrence proportion (%)")
    ax.set_title("Lack of cross-cohort circadian replication (recording start-time headers)", loc="left", fontsize=8.8)
    ax.legend(bbox_to_anchor=(0.98, 0.44), loc="center right", ncol=2, fontsize=6.2)
    ax.text(0.02, 0.44, "Note: PhysioNet LTAFDB archival dates\nare de-identified; clock validity across\nsites is not independently confirmed.",
            transform=ax.transAxes, fontsize=6.4, color="#444444", va="center")

    cap = (
        "Supplementary Figure S19. Six-minute AF recurrence across 4-h clock-time intervals by cohort using WFDB/metadata recording start timestamps. "
        "Error bars indicate bin-wise Wilson 95% confidence bounds; legend values show clustered GEE cosinor p-values. Cosinor variation was absent "
        "in IRIDIA-AF (p = 0.185) and SHDB-AF (p = 0.289), indicating lack of cross-cohort replication; PhysioNet LTAFDB header dates are de-identified."
    )
    ps.save_pub_figure(fig, "supplementary", "S19_circadian_recurrence_analysis", cap,
                       [ps.RUN_DIR / "secondary/circadian_analysis.csv", ps.SOURCE_DATA_DIR / "S19_clock_validity_audit.csv"],
                       "scripts/03_generate_supplementary_figures.py", "2,346 qualifying offsets across 3 cohorts", w_mm, h_mm)


def main() -> None:
    ps.init_pub_style()
    ps.clear_manifest_buffer()
    print("[03] Building S01..S19 supplementary figures...")
    make_s01()
    make_s02()
    make_s03()
    make_s04()
    make_s05()
    make_s06()
    make_s07()
    make_s08()
    make_s09()
    make_s10()
    make_s11()
    make_s12()
    make_s13()
    make_s14()
    make_s15()
    make_s16()
    make_s17()
    make_s18()
    make_s19()
    m_path = ps.SOURCE_DATA_DIR / "_manifest_supp.json"
    m_path.write_text(json.dumps(ps.get_manifest_buffer(), indent=2), encoding="utf-8")
    print(f"[03] Generated {len(ps.get_manifest_buffer())} supplementary figures cleanly.")


if __name__ == "__main__":
    main()
