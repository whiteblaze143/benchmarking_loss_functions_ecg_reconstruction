#!/usr/bin/env python3
"""
Stage 05 — Generate HRS 2027 Conference Composites (Options A, B, C + 3 Compact Two-Panel Alternatives).

Optimized for screen readability without promotional headlines, keeping distinct
horizons strictly separated and matching all frozen numerical estimates.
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


def _draw_real_timeline(ax: plt.Axes, records: list[str], show_legend: bool = False) -> None:
    summ = pd.read_csv(ps.SOURCE_DATA_DIR / "F02_patient_examples_summary.csv").set_index("record")
    itvs = pd.read_csv(ps.SOURCE_DATA_DIR / "F02_patient_examples_intervals.csv")
    n = len(records)
    ax.set_xlim(0, 92)
    ax.set_ylim(-0.45, n - 0.15)
    for d in [24, 48, 72]:
        ax.axvline(d, color="#9CA3AF", linestyle=":", lw=0.8)
    for idx, rec_id in enumerate(records):
        y = n - 1 - idx
        r = summ.loc[rec_id]
        win_h = float(r["display_window_sec"]) / 3600.0
        ax.add_patch(mpatches.Rectangle((0.0, y - 0.25), win_h, 0.48, facecolor=ps.COLOR_NSR, edgecolor="#6B7280", lw=0.6))
        sub = itvs[itvs["record"] == rec_id]
        for it in sub.itertuples(index=False):
            ru = str(it.rhythm).upper()
            fc = ps.COLOR_NATIVE if ru == "AF" else (ps.COLOR_UNKNOWN if ru == "UNKNOWN" else None)
            if fc:
                ax.add_patch(mpatches.Rectangle((it.start_sec / 3600.0, y - 0.24), max(it.dur_sec / 3600.0, 0.22), 0.46, facecolor=fc, edgecolor="none", zorder=4))
        ax.text(0.0, y + 0.30,
                f"{r['patient']}: {int(r['n_harmonized_runs'])} runs | Cum {r['cum_af_hours']:.1f}h | Max {r['longest_run_hours']:.1f}h | Recon {r['reconstructed_dur_display']}",
                fontsize=6.4, color="#111111", va="bottom", ha="left")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 24, 48, 72, 92])
    ax.set_xlabel("Elapsed Holter time (h)")
    if show_legend:
        hs = [
            mpatches.Patch(facecolor=ps.COLOR_NATIVE, label="Annotated AF"),
            mpatches.Patch(facecolor=ps.COLOR_NSR, edgecolor="#6B7280", label="Known non-AF"),
            mpatches.Patch(facecolor=ps.COLOR_UNKNOWN, label="Unknown"),
        ]
        ax.legend(handles=hs, loc="upper right", fontsize=6.4, ncol=3)


def _draw_matched_survival(ax: plt.Axes) -> None:
    surv = pd.read_csv(ps.SOURCE_DATA_DIR / "F04_matched_survival_steps.csv")
    s_pos = surv[surv["time_sec"] >= 2.0].sort_values("time_sec")
    ax.step(s_pos["time_sec"], s_pos["nat_surv"], where="post", color=ps.COLOR_NATIVE, lw=1.6, label="Harmonized runs (n=2,195)")
    ax.fill_between(s_pos["time_sec"], s_pos["nat_ci_low"], s_pos["nat_ci_high"], step="post", color=ps.COLOR_NATIVE, alpha=0.16)
    ax.step(s_pos["time_sec"], s_pos["rec_surv"], where="post", color=ps.COLOR_RECON, linestyle="--", lw=1.6, label="Daily recon (n=210)")
    ax.fill_between(s_pos["time_sec"], s_pos["rec_ci_low"], s_pos["rec_ci_high"], step="post", color=ps.COLOR_RECON, alpha=0.16)
    ps.apply_log_duration_axis(ax, ticks_sec=(30, 300, 1800, 3600, 21600, 86400), xlim=(15, 200000))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("AF duration scale (log)")
    ax.set_ylabel("Completed-duration survival P(T > t)")
    ax.legend(loc="lower left", fontsize=6.8)


def _draw_matched_cond_1h(ax: plt.Axes) -> None:
    cond = pd.read_csv(ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv")
    c1h = cond[(cond["window_sec"] == 3600.0) & (cond["supported_both"])].sort_values("landmark_sec")
    ax.errorbar(c1h["landmark_sec"], 100.0 * c1h["nat_p_term"],
                yerr=[100.0 * (c1h["nat_p_term"] - c1h["nat_ci_low"]), 100.0 * (c1h["nat_ci_high"] - c1h["nat_p_term"])],
                color=ps.COLOR_NATIVE, linestyle="-", marker="o", markersize=4.0, lw=1.6, capsize=2.2, label="Harmonized AF runs (n=2,195)")
    ax.errorbar(c1h["landmark_sec"], 100.0 * c1h["rec_p_term"],
                yerr=[100.0 * (c1h["rec_p_term"] - c1h["rec_ci_low"]), 100.0 * (c1h["rec_ci_high"] - c1h["rec_p_term"])],
                color=ps.COLOR_RECON, linestyle="--", marker="s", markersize=3.8, lw=1.6, capsize=2.2, label="Daily aggregation (n=210)")
    ps.apply_log_duration_axis(ax, ticks_sec=(30, 60, 300, 1800, 3600, 7200, 21600, 43200), xlim=(22, 60000))
    ax.set_ylim(0, 102)
    ax.set_xlabel("Elapsed duration landmark t (log)")
    ax.set_ylabel("1-h conditional termination (%)")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.annotate("5 min: 57.1% vs 20.0%\n(−37.1 pp)", xy=(300, 57.1), xytext=(900, 72),
                fontsize=6.8, color="#111111", arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8))


def _draw_compact_forest(ax: plt.Axes) -> None:
    pb = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    cov = pd.read_csv(ps.RUN_DIR / "aim2/coverage_sensitivity_aggregation.csv")
    prim = pb[(pb["rhythm_tier"] == "harmonized_annotation") & (pb["cohort"] == "POOLED")].iloc[0]
    cov99 = cov[(cov["coverage_filter"] == "cov_ge_99pct") & (cov["cohort"] == "POOLED")].iloc[0]
    nonsin = pb[(pb["rhythm_tier"] == "continuity_nonsinus_gaps") & (pb["cohort"] == "POOLED")].iloc[0]
    min6 = pb[(pb["rhythm_tier"] == "harmonized_annotation_min360s_lt") & (pb["cohort"] == "POOLED")].iloc[0]
    wc_ir = pb[(pb["rhythm_tier"] == "wall_clock_spitaler") & (pb["cohort"] == "IRIDIA")].iloc[0]

    items = [
        ("Primary frailty (173 pts)", prim["delta_frailty_k"], prim["delta_frailty_k_ci_lo"], prim["delta_frailty_k_ci_hi"], ps.COLOR_NATIVE),
        ("No frailty (unadjusted)", prim["delta_unfrailty_k"], prim["delta_unfrailty_k_ci_lo"], prim["delta_unfrailty_k_ci_hi"], "#374151"),
        ("≥99% known coverage", cov99["delta_frailty_k"], cov99["delta_frailty_k_ci_lo"], cov99["delta_frailty_k_ci_hi"], "#374151"),
        ("Non-sinus continuity", nonsin["delta_frailty_k"], nonsin["delta_frailty_k_ci_lo"], nonsin["delta_frailty_k_ci_hi"], "#374151"),
        ("≥6-min min dur (inconc.)", min6["delta_frailty_k"], min6["delta_frailty_k_ci_lo"], min6["delta_frailty_k_ci_hi"], "#6B7280"),
        ("IRIDIA calendar (≥36h)", wc_ir["delta_frailty_k"], wc_ir["delta_frailty_k_ci_lo"], wc_ir["delta_frailty_k_ci_hi"], "#374151"),
    ]
    y = np.arange(len(items))[::-1]
    ax.axvline(0.0, color="#222222", linestyle="--", lw=0.95)
    for yi, (lbl, est, lo, hi, col) in zip(y, items):
        ax.errorbar([est], [yi], xerr=[[est - lo], [hi - est]], fmt="D" if col == ps.COLOR_NATIVE else "o",
                    markersize=4.2, color=col, ecolor=col, lw=1.35, capsize=2.2)
        ax.text(max(hi + 0.03, 0.92), yi, f"{est:+.3f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=6.4, color="#111111")
    ax.set_yticks(y)
    ax.set_yticklabels([i[0] for i in items], fontsize=6.9)
    ax.set_xlim(-0.12, 1.85)
    ax.set_xlabel("Paired Weibull Δk (recon − harmonized)")


def make_hrs_options() -> None:
    # 1. HRS Option A (4-panel preferred)
    w, h = 190.0, 145.0
    fig = plt.figure(figsize=ps.mm_size(w, h))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.34)
    axA = fig.add_subplot(gs[0, 0]); ps.add_panel_label(axA, "A", -0.05, 1.05); _draw_real_timeline(axA, ["record_141", "record_038", "record_009"], show_legend=True); axA.set_title("Observed Holter histories: fragmentation vs bridging", loc="left", fontsize=8.4)
    axB = fig.add_subplot(gs[0, 1]); ps.add_panel_label(axB, "B", -0.15, 1.05); _draw_matched_survival(axB); axB.set_title("Matched completed-duration survival", loc="left", fontsize=8.4)
    axC = fig.add_subplot(gs[1, 0]); ps.add_panel_label(axC, "C", -0.15, 1.05); _draw_matched_cond_1h(axC); axC.set_title("Conditional 1-h termination (matched cohort)", loc="left", fontsize=8.4)
    axD = fig.add_subplot(gs[1, 1]); ps.add_panel_label(axD, "D", -0.35, 1.05); _draw_compact_forest(axD); axD.set_title("Sensitivity of paired Weibull shape shift Δk", loc="left", fontsize=8.4)
    capA = "HRS Option A (Direct extension of Spitaler et al.). A, Observed IRIDIA-AF Holter histories. B, Matched completed-duration survival (2,195 runs vs 210 daily reconstructions, 173 patients). C, Conditional 1-h termination across elapsed duration. D, Robustness of paired Weibull Δk."
    ps.save_pub_figure(fig, "hrs", "HRS_OptionA_extension_of_spitaler", capA, [ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv"], "scripts/05_generate_hrs_composites.py", "Matched 173 patients", w, h)

    # Compact A (2-panel)
    wc, hc = 178.0, 76.0
    fig = plt.figure(figsize=ps.mm_size(wc, hc))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.45)
    ax1 = fig.add_subplot(gs[0, 0]); ps.add_panel_label(ax1, "A", -0.16, 1.06); _draw_matched_cond_1h(ax1); ax1.set_title("1-h conditional termination", loc="left", fontsize=8.4)
    ax2 = fig.add_subplot(gs[0, 1]); ps.add_panel_label(ax2, "B", -0.35, 1.06); _draw_compact_forest(ax2); ax2.set_title("Paired Weibull Δk sensitivity", loc="left", fontsize=8.4)
    ps.save_pub_figure(fig, "hrs", "HRS_OptionA_compact", capA, [ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv"], "scripts/05_generate_hrs_composites.py", "Matched 173 patients", wc, hc)

    # 2. HRS Option B (Clinical measurement emphasis)
    win = pd.read_csv(ps.SOURCE_DATA_DIR / "F08_window_level_exposure_vs_maxrun.csv")
    td = pd.read_csv(ps.RUN_DIR / "aim2/threshold_disagreement.csv")
    pb = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    prim = pb[(pb["rhythm_tier"] == "harmonized_annotation") & (pb["cohort"] == "POOLED")].iloc[0]

    fig = plt.figure(figsize=ps.mm_size(w, h))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30)
    axA = fig.add_subplot(gs[0, 0]); ps.add_panel_label(axA, "A", -0.05, 1.05); _draw_real_timeline(axA, ["record_141", "record_009", "record_091"], show_legend=True); axA.set_title("Observed IRIDIA-AF rhythm timelines", loc="left", fontsize=8.4)

    axB = fig.add_subplot(gs[0, 1]); ps.add_panel_label(axB, "B", -0.15, 1.05)
    axB.plot([0, 24.5], [0, 24.5], color="#333333", lw=1.0)
    axB.axvline(6, color="#6B7280", linestyle=":", lw=0.9); axB.axhline(6, color="#6B7280", linestyle=":", lw=0.9)
    axB.add_patch(mpatches.Rectangle((6, 0), 18.5, 6, fc="#FDE8E4", alpha=0.55))
    nd = win[~win["discordant_6h"]]; dis = win[win["discordant_6h"]]
    axB.scatter(nd["sum_af_sec"] / 3600, nd["max_run_sec"] / 3600, s=12, color=ps.COLOR_NATIVE, alpha=0.35, label="Concordant windows")
    axB.scatter(dis["sum_af_sec"] / 3600, dis["max_run_sec"] / 3600, s=22, color=ps.COLOR_RECON, marker="D", ec="#111111", lw=0.5, label="Discordant ≥6 h (25/142)")
    axB.set_xlim(-0.3, 24.5); axB.set_ylim(-0.3, 24.5); axB.set_xlabel("Cumulative 24-h AF exposure (h)"); axB.set_ylabel("Longest run (h)")
    axB.set_title("Exposure vs longest uninterrupted run (383 win)", loc="left", fontsize=8.4); axB.legend(loc="upper left", fontsize=6.4)

    axC = fig.add_subplot(gs[1, 0]); ps.add_panel_label(axC, "C", -0.22, 1.05)
    sub6 = td[(td["rhythm_tier"] == "harmonized_annotation") & (td["threshold_sec"] == 21600)].set_index("stratum")
    sts = [("IRIDIA", "IRIDIA-AF (PAF)"), ("SHDB", "SHDB-AF (All)"), ("LTAFDB", "LTAFDB"), ("POOLED", "Pooled Holter")]
    yc = np.arange(len(sts))[::-1]
    for yi, (sk, sl) in zip(yc, sts):
        r = sub6.loc[sk]
        p, lo, hi = 100 * r["prop_daily_ge_T_disagree_win"], 100 * r["prop_daily_ge_T_disagree_win_ci_lo"], 100 * r["prop_daily_ge_T_disagree_win_ci_hi"]
        axC.errorbar([p], [yi], xerr=[[p - lo], [hi - p]], fmt="D" if sk == "POOLED" else "o", markersize=4.5, color=ps.COHORT_COLORS[sk], ecolor=ps.COHORT_COLORS[sk], lw=1.4, capsize=2.3)
        axC.text(hi + 1.5, yi, f"{p:.1f}% ({int(r['n_windows_disagree'])}/{int(r['n_windows_daily_ge_T'])})", va="center", fontsize=6.8)
    axC.set_yticks(yc); axC.set_yticklabels([s[1] for s in sts], fontsize=7.0); axC.set_xlim(0, 56); axC.set_xlabel("≥6-h daily windows lacking ≥6-h run (%)")
    axC.set_title("Six-hour threshold discordance", loc="left", fontsize=8.4)

    axD = fig.add_subplot(gs[1, 1]); ps.add_panel_label(axD, "D", -0.15, 1.05)
    tg = np.geomspace(30.0, 86400.0, 200)
    axD.plot(tg, (tg / 3600.0) ** (float(prim["native_frailty_k"]) - 1.0), color=ps.COLOR_NATIVE, lw=1.6, label=f"Harmonized (k={prim['native_frailty_k']:.3f})")
    axD.plot(tg, (tg / 3600.0) ** (float(prim["recon_frailty_k"]) - 1.0), color=ps.COLOR_RECON, ls="--", lw=1.6, label=f"Daily recon (k={prim['recon_frailty_k']:.3f})")
    axD.axhline(1.0, color="#444444", ls=":", lw=1.0, label="Constant hazard (k=1)")
    axD.set_yscale("log"); ps.apply_log_duration_axis(axD, ticks_sec=(30, 300, 1800, 3600, 21600, 86400), xlim=(25, 95000))
    axD.set_xlabel("Duration scale (log)"); axD.set_ylabel("Model-implied h(t)/h(1 h)")
    axD.set_title("Model-implied Weibull hazard shift (Δk = +0.423)", loc="left", fontsize=8.4); axD.legend(loc="upper right", fontsize=6.4)
    capB = "HRS Option B (Clinical measurement emphasis). A, Observed IRIDIA-AF Holter histories. B, Cumulative 24-h AF exposure vs longest run across 383 complete 24-h windows. C, Six-hour threshold discordance across cohorts. D, Primary paired frailty-adjusted Weibull hazard shift."
    ps.save_pub_figure(fig, "hrs", "HRS_OptionB_clinical_measurement", capB, [ps.SOURCE_DATA_DIR / "F08_window_level_exposure_vs_maxrun.csv"], "scripts/05_generate_hrs_composites.py", "383 windows / 173 matched pts", w, h)

    # Compact B
    fig = plt.figure(figsize=ps.mm_size(wc, hc))
    gs = fig.add_gridspec(1, 2, wspace=0.45)
    ax1 = fig.add_subplot(gs[0, 0]); ps.add_panel_label(ax1, "A", -0.16, 1.06)
    ax1.plot([0, 24.5], [0, 24.5], color="#333333", lw=1.0)
    ax1.axvline(6, color="#6B7280", ls=":", lw=0.9); ax1.axhline(6, color="#6B7280", ls=":", lw=0.9)
    ax1.add_patch(mpatches.Rectangle((6, 0), 18.5, 6, fc="#FDE8E4", alpha=0.55))
    ax1.scatter(nd["sum_af_sec"] / 3600, nd["max_run_sec"] / 3600, s=11, color=ps.COLOR_NATIVE, alpha=0.35)
    ax1.scatter(dis["sum_af_sec"] / 3600, dis["max_run_sec"] / 3600, s=20, color=ps.COLOR_RECON, marker="D", ec="#111111", lw=0.5)
    ax1.set_xlim(-0.3, 24.5); ax1.set_ylim(-0.3, 24.5); ax1.set_xlabel("Cumulative 24-h AF (h)"); ax1.set_ylabel("Longest run (h)")
    ax1.set_title("Cumulative vs longest AF (383 win)", loc="left", fontsize=8.2)
    ax2 = fig.add_subplot(gs[0, 1]); ps.add_panel_label(ax2, "B", -0.35, 1.06)
    for yi, (sk, sl) in zip(yc, sts):
        r = sub6.loc[sk]
        p, lo, hi = 100 * r["prop_daily_ge_T_disagree_win"], 100 * r["prop_daily_ge_T_disagree_win_ci_lo"], 100 * r["prop_daily_ge_T_disagree_win_ci_hi"]
        ax2.errorbar([p], [yi], xerr=[[p - lo], [hi - p]], fmt="D" if sk == "POOLED" else "o", markersize=4.5, color=ps.COHORT_COLORS[sk], ecolor=ps.COHORT_COLORS[sk], lw=1.4, capsize=2.3)
        ax2.text(hi + 1.5, yi, f"{p:.1f}% ({int(r['n_windows_disagree'])}/{int(r['n_windows_daily_ge_T'])})", va="center", fontsize=6.6)
    ax2.set_yticks(yc); ax2.set_yticklabels([s[1] for s in sts], fontsize=6.9); ax2.set_xlim(0, 56); ax2.set_xlabel("6-h discordance (%)")
    ax2.set_title("Cohort threshold discordance", loc="left", fontsize=8.2)
    ps.save_pub_figure(fig, "hrs", "HRS_OptionB_compact", capB, [ps.SOURCE_DATA_DIR / "F08_window_level_exposure_vs_maxrun.csv"], "scripts/05_generate_hrs_composites.py", "383 windows", wc, hc)

    # 3. HRS Option C (Contemporary literature comparison — distinct horizons strictly separated!)
    sp = pd.read_csv(ps.SOURCE_DATA_DIR / "F05_spitaler_table3_published.csv")
    sg = pd.read_csv(ps.RUN_DIR / "aim1/table1_spitaler_grid.csv")
    fig = plt.figure(figsize=ps.mm_size(w, h))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.34)
    axA = fig.add_subplot(gs[0, 0]); ps.add_panel_label(axA, "A", -0.15, 1.05)
    axA.errorbar(sp["threshold_h"], 100 * sp["p_24h"], yerr=[100 * (sp["p_24h"] - sp["ci_low"]), 100 * (sp["ci_high"] - sp["p_24h"])],
                 color=ps.COLOR_SPITALER, ls="--", marker="D", markersize=3.5, lw=1.45, capsize=2.0, label="Spitaler Table 3 (pacemaker)")
    axA.set_xscale("log"); axA.set_xlim(0.85, 200); axA.set_xticks([1, 2, 6, 12, 24, 72, 168]); axA.set_xticklabels(["1h", "2h", "6h", "12h", "1d", "3d", "7d"])
    axA.set_ylim(0, 102); axA.set_xlabel("Elapsed duration"); axA.set_ylabel("24-h termination (%)")
    axA.set_title("Published Spitaler Table 3 (pacemaker)", loc="left", fontsize=8.4); axA.legend(loc="upper right", fontsize=6.4)

    axB = fig.add_subplot(gs[0, 1]); ps.add_panel_label(axB, "B", -0.15, 1.05)
    for coh in ["IRIDIA", "SHDB", "LTAFDB", "POOLED"]:
        sub = sg[(sg["cohort"] == coh) & (~sg["suppressed_lt20"].astype(bool))].sort_values("threshold_h")
        if sub.empty:
            continue
        axB.errorbar(sub["threshold_h"], 100 * sub["p_term_km"], yerr=[100 * (sub["p_term_km"] - sub["km_boot_ci_low"]), 100 * (sub["km_boot_ci_high"] - sub["p_term_km"])],
                     color=ps.COHORT_COLORS[coh], marker=ps.COHORT_MARKERS[coh], markersize=3.5, lw=1.3, capsize=2.0, label=ps.COHORT_LABELS[coh])
    axB.set_xscale("log"); axB.set_xlim(0.85, 24); axB.set_xticks([1, 2, 4, 6, 12]); axB.set_xticklabels(["1h", "2h", "4h", "6h", "12h"])
    axB.set_ylim(0, 104); axB.set_xlabel("Elapsed AF duration (supported range)"); axB.set_ylabel("24-h KM termination (%)")
    axB.set_title("Holter 24-h KM termination (native runs)", loc="left", fontsize=8.4); axB.legend(loc="lower left", fontsize=6.4)

    axC = fig.add_subplot(gs[1, 0]); ps.add_panel_label(axC, "C", -0.15, 1.05); _draw_matched_cond_1h(axC); axC.set_title("Matched Holter 1-h conditional termination", loc="left", fontsize=8.4)
    axD = fig.add_subplot(gs[1, 1]); ps.add_panel_label(axD, "D", -0.35, 1.05); _draw_compact_forest(axD); axD.set_title("Paired Weibull Δk sensitivity", loc="left", fontsize=8.4)
    capC = "HRS Option C (Contemporary literature comparison, distinct horizons plotted separately). A, Published Spitaler Table 3 pacemaker 24-h conditional termination (1 h–7 d). B, Supported Holter 24-h KM conditional termination (1 h–12 h). C, Matched native vs daily-aggregated 1-h conditional termination. D, Sensitivity of paired Weibull Δk."
    ps.save_pub_figure(fig, "hrs", "HRS_OptionC_literature_comparison", capC, [ps.SOURCE_DATA_DIR / "F05_spitaler_table3_published.csv", ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv"], "scripts/05_generate_hrs_composites.py", "Spitaler external reference & matched Holter cohort", w, h)

    # Compact C
    fig = plt.figure(figsize=ps.mm_size(wc, hc))
    gs = fig.add_gridspec(1, 2, wspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0]); ps.add_panel_label(ax1, "A", -0.16, 1.06)
    ax1.errorbar(sp["threshold_h"], 100 * sp["p_24h"], yerr=[100 * (sp["p_24h"] - sp["ci_low"]), 100 * (sp["ci_high"] - sp["p_24h"])],
                 color=ps.COLOR_SPITALER, ls="--", marker="D", markersize=3.2, lw=1.4, capsize=2.0, label="Spitaler 24-h P(T≤t+24h)")
    ax1.set_xscale("log"); ax1.set_xlim(0.85, 200); ax1.set_xticks([1, 6, 12, 24, 72, 168]); ax1.set_xticklabels(["1h", "6h", "12h", "1d", "3d", "7d"])
    ax1.set_ylim(0, 102); ax1.set_xlabel("Duration"); ax1.set_ylabel("24-h termination (%)"); ax1.set_title("Spitaler Table 3 (pacemaker, 24-h w)", loc="left", fontsize=8.0)
    ax2 = fig.add_subplot(gs[0, 1]); ps.add_panel_label(ax2, "B", -0.16, 1.06); _draw_matched_cond_1h(ax2); ax2.set_title("Matched Holter (1-h horizon w)", loc="left", fontsize=8.0)
    ps.save_pub_figure(fig, "hrs", "HRS_OptionC_compact", capC, [ps.SOURCE_DATA_DIR / "F05_spitaler_table3_published.csv", ps.SOURCE_DATA_DIR / "F04_matched_conditional_termination.csv"], "scripts/05_generate_hrs_composites.py", "Spitaler vs Matched Holter (separate horizons)", wc, hc)


def main() -> None:
    ps.init_pub_style()
    ps.clear_manifest_buffer()
    print("[05] Building HRS 2027 composites (Options A, B, C + compact alternatives)...")
    make_hrs_options()
    m_path = ps.SOURCE_DATA_DIR / "_manifest_hrs.json"
    m_path.write_text(json.dumps(ps.get_manifest_buffer(), indent=2), encoding="utf-8")
    print(f"[05] Generated {len(ps.get_manifest_buffer())} HRS figures cleanly.")


if __name__ == "__main__":
    main()
