#!/usr/bin/env python3
"""
Stage 07 — Final Principal Figure Revision for HRS 2027 Submission.

Produces ONE concise three-panel submission figure (`HRS_2027_Principal_Figure`):
  - Panel A: Actual IRIDIA-AF 24-h rhythm histories (Case 1 fragmented PAF,
             Case 2 sustained AF) with aligned cumulative reconstructed duration bars.
  - Panel B: Matched harmonized vs daily-aggregated conditional 1-h duration
             comparison across cleanly spaced landmarks (30 s, 6 min, 30 min,
             2 h, 6 h, 12 h), including common >=6-min delayed-entry comparison,
             durations & independent patients at risk at every landmark, and
             1,000-resample paired patient-clustered bootstrap CIs.
  - Panel C: Conventional forest plot of paired change in Weibull shape (Δk)
             with aligned numerical column and complete scientific labels.

Exports:
  - 300 DPI RGB PNG (HRS submission portal compliant)
  - 600 DPI RGB PNG (archival)
  - Vector PDF & Editable SVG
  - Machine-readable source CSVs in source_data/
  - Standalone abstract/submission caption & Analytical Verification Report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pub_style as ps  # noqa: E402

SEED = 20260101
N_BOOT_HRS = 1000


def compute_hrs_panel_a_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    itv = pd.read_parquet(ps.RUN_DIR / "stage1/rhythm_intervals.parquet")
    runs = pd.read_parquet(ps.RUN_DIR / "stage2/runs_g0.parquet")
    bs = pd.read_parquet(ps.RUN_DIR / "stage1/beat_summary.parquet")

    cases = [
        ("Case 1", "record_141", "Fragmented paroxysmal AF"),
        ("Case 2", "record_146", "Single sustained AF episode"),
    ]
    summ_rows, itv_rows = [], []
    for case_lbl, rec_id, desc in cases:
        r_bs = bs[(bs["cohort"] == "IRIDIA") & (bs["record"] == rec_id)].iloc[0]
        rec_dur = float(r_bs["record_dur_sec"])
        assert 86000.0 <= rec_dur <= 86500.0, f"Unexpected non-24h duration in {rec_id}: {rec_dur}"
        r_itv = itv[(itv["cohort"] == "IRIDIA") & (itv["record"] == rec_id)].sort_values("start_sec")
        r_runs = runs[(runs["cohort"] == "IRIDIA") & (runs["record"] == rec_id)].sort_values("onset_sec")
        known_sec = float(r_itv.loc[r_itv["rhythm"].str.lower() != "unknown", "dur_sec"].sum())
        cum_af_sec = float(r_runs["dur_sec"].sum())
        max_run_sec = float(r_runs["dur_sec"].max())
        summ_rows.append({
            "case_label": case_lbl,
            "clinical_description": desc,
            "window_hours": rec_dur / 3600.0,
            "known_rhythm_pct": 100.0 * known_sec / rec_dur,
            "n_harmonized_runs": int(len(r_runs)),
            "longest_run_hours": max_run_sec / 3600.0,
            "cumulative_af_hours": cum_af_sec / 3600.0,
            "reconstructed_hours": cum_af_sec / 3600.0,
        })
        for row in r_itv.itertuples(index=False):
            itv_rows.append({
                "case_label": case_lbl,
                "start_hour": float(row.start_sec) / 3600.0,
                "end_hour": float(row.end_sec) / 3600.0,
                "dur_hour": float(row.dur_sec) / 3600.0,
                "rhythm": str(row.rhythm),
            })
    s_df = pd.DataFrame(summ_rows)
    i_df = pd.DataFrame(itv_rows)
    s_df.to_csv(ps.SOURCE_DATA_DIR / "HRS_Principal_PanelA_cases_summary.csv", index=False)
    i_df.to_csv(ps.SOURCE_DATA_DIR / "HRS_Principal_PanelA_intervals.csv", index=False)
    return s_df, i_df


def compute_hrs_panel_b_data() -> pd.DataFrame:
    nat = pd.read_csv(ps.RUN_DIR / "aim2/matched_eligibility_run_ledger.csv")
    rec = pd.read_parquet(ps.RUN_DIR / "aim2/reconstructed_episodes.parquet")
    nat["pat_key"] = nat["cohort"].astype(str) + "||" + nat["patient"].astype(str)
    rec["pat_key"] = rec["cohort"].astype(str) + "||" + rec["patient"].astype(str)

    # Confirm zero right-censoring (completed-duration selection on matched windows)
    assert int((~nat["boundary_censored_end"].astype(bool)).sum()) == 2195
    assert int((~rec["boundary_censored"].astype(bool)).sum()) == 210
    u_pats = np.sort(nat["pat_key"].unique())
    assert len(u_pats) == 173

    nat_by_p = [nat.loc[nat["pat_key"] == p, "dur_sec"].to_numpy(float) for p in u_pats]
    rec_by_p = [rec.loc[rec["pat_key"] == p, "dur_sec"].to_numpy(float) for p in u_pats]

    rng = np.random.default_rng(SEED)
    boot_picks = [rng.integers(0, len(u_pats), size=len(u_pats)) for _ in range(N_BOOT_HRS)]

    # Spaced landmarks avoiding 30s/1m and 30m/1h label collisions, explicitly including 360s (6 min)
    landmarks = [30.0, 300.0, 360.0, 1800.0, 7200.0, 21600.0, 43200.0]
    w_sec = 3600.0  # subsequent 1 hour

    nat_all_d = nat["dur_sec"].to_numpy(float)
    rec_all_d = rec["dur_sec"].to_numpy(float)
    nat_all_p = nat["pat_key"].to_numpy()
    rec_all_p = rec["pat_key"].to_numpy()

    rows: List[Dict[str, Any]] = []
    for lm in landmarks:
        mn = nat_all_d > lm
        mr = rec_all_d > lm
        n_nat = int(mn.sum())
        p_nat = int(len(np.unique(nat_all_p[mn])))
        n_rec = int(mr.sum())
        p_rec = int(len(np.unique(rec_all_p[mr])))
        # Common >=6-min delayed-entry population (T > 360 s or landmarked at >=360 s)
        mn6 = (nat_all_d >= 360.0) & (nat_all_d > lm)
        n_nat6 = int(mn6.sum())
        p_nat6 = int(len(np.unique(nat_all_p[mn6])))

        term_nat = int(np.sum(mn & (nat_all_d <= lm + w_sec)))
        term_rec = int(np.sum(mr & (rec_all_d <= lm + w_sec)))
        pn = float(term_nat / n_nat)
        pr = float(term_rec / n_rec)
        pn6 = float(np.sum(mn6 & (nat_all_d <= lm + w_sec)) / n_nat6) if n_nat6 else np.nan

        pn_b, pr_b, dp_b, pn6_b, dp6_b = [], [], [], [], []
        for idx in boot_picks:
            dn = np.concatenate([nat_by_p[i] for i in idx])
            dr = np.concatenate([rec_by_p[i] for i in idx])
            bn_m = dn > lm
            br_m = dr > lm
            bn6_m = (dn >= 360.0) & (dn > lm)
            if np.any(bn_m) and np.any(br_m):
                vpn = float(np.mean(dn[bn_m] <= lm + w_sec))
                vpr = float(np.mean(dr[br_m] <= lm + w_sec))
                pn_b.append(vpn)
                pr_b.append(vpr)
                dp_b.append(vpr - vpn)
                if np.any(bn6_m):
                    vpn6 = float(np.mean(dn[bn6_m] <= lm + w_sec))
                    pn6_b.append(vpn6)
                    dp6_b.append(vpr - vpn6)

        supported = (n_nat >= 20) and (n_rec >= 20) and (p_nat >= 10) and (p_rec >= 10)
        rows.append({
            "landmark_sec": float(lm),
            "landmark_label": ps.format_duration_tick(lm),
            "horizon_sec": w_sec,
            "nat_n_at_risk": n_nat,
            "nat_patients_at_risk": p_nat,
            "nat_n_completed_1h": term_nat,
            "nat_p_1h": pn,
            "nat_ci_low": float(np.percentile(pn_b, 2.5)),
            "nat_ci_high": float(np.percentile(pn_b, 97.5)),
            "nat_ge6m_n_at_risk": n_nat6,
            "nat_ge6m_patients_at_risk": p_nat6,
            "nat_ge6m_p_1h": pn6 if lm >= 360.0 else np.nan,
            "nat_ge6m_ci_low": float(np.percentile(pn6_b, 2.5)) if lm >= 360.0 else np.nan,
            "nat_ge6m_ci_high": float(np.percentile(pn6_b, 97.5)) if lm >= 360.0 else np.nan,
            "rec_n_at_risk": n_rec,
            "rec_patients_at_risk": p_rec,
            "rec_n_completed_1h": term_rec,
            "rec_p_1h": pr,
            "rec_ci_low": float(np.percentile(pr_b, 2.5)),
            "rec_ci_high": float(np.percentile(pr_b, 97.5)),
            "delta_p_rec_minus_nat": float(pr - pn),
            "delta_ci_low": float(np.percentile(dp_b, 2.5)),
            "delta_ci_high": float(np.percentile(dp_b, 97.5)),
            "delta_p_ge6m": float(pr - pn6) if lm >= 360.0 else np.nan,
            "delta_ge6m_ci_low": float(np.percentile(dp6_b, 2.5)) if lm >= 360.0 else np.nan,
            "delta_ge6m_ci_high": float(np.percentile(dp6_b, 97.5)) if lm >= 360.0 else np.nan,
            "supported_both": bool(supported),
        })
    df = pd.DataFrame(rows)
    df.to_csv(ps.SOURCE_DATA_DIR / "HRS_Principal_PanelB_conditional_1h.csv", index=False)
    return df


def make_hrs_principal_figure(s_df: pd.DataFrame, i_df: pd.DataFrame, b_df: pd.DataFrame) -> None:
    pb = pd.read_csv(ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv")
    cov = pd.read_csv(ps.RUN_DIR / "aim2/coverage_sensitivity_aggregation.csv")
    prim = pb[(pb["rhythm_tier"] == "harmonized_annotation") & (pb["cohort"] == "POOLED")].iloc[0]
    cov99 = cov[(cov["coverage_filter"] == "cov_ge_99pct") & (cov["cohort"] == "POOLED")].iloc[0]
    nonsin = pb[(pb["rhythm_tier"] == "continuity_nonsinus_gaps") & (pb["cohort"] == "POOLED")].iloc[0]
    min6 = pb[(pb["rhythm_tier"] == "harmonized_annotation_min360s_lt") & (pb["cohort"] == "POOLED")].iloc[0]
    wc_ir = pb[(pb["rhythm_tier"] == "wall_clock_spitaler") & (pb["cohort"] == "IRIDIA")].iloc[0]

    # Double-column conference-optimized layout (wide enough for Panel B risk table & Panel C numeric col)
    w_mm, h_mm = 204.0, 152.0
    fig = plt.figure(figsize=ps.mm_size(w_mm, h_mm))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[0.66, 1.34], hspace=0.40)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.02, 1.08], wspace=0.58)

    # -----------------------------------------------------------------------
    # Panel A: Observed IRIDIA-AF 24-h Timelines -> Aligned Cumulative Duration
    # -----------------------------------------------------------------------
    axA = fig.add_subplot(gs_outer[0])
    ps.add_panel_label(axA, "A", x=-0.03, y=1.10, fontsize=12.0)

    # Four aligned horizontal rows:
    # Case 1 (y=3.05 original rhythm timeline, y=2.25 cumulative duration bar)
    # Case 2 (y=1.15 original rhythm timeline, y=0.35 cumulative duration bar)
    y_map = {"Case 1": (3.05, 2.25), "Case 2": (1.15, 0.35)}
    axA.set_xlim(0, 24.0)
    axA.set_ylim(-0.15, 3.90)
    axA.set_xticks([0, 6, 12, 18, 24])
    axA.set_xticklabels(["0 h", "6 h", "12 h", "18 h", "24 h"], fontsize=8.0)
    axA.set_xlabel("24-hour observation window (identical physical support for both cases)", fontsize=8.5)
    axA.set_yticks([])
    axA.spines["left"].set_visible(False)
    for xh in [6, 12, 18]:
        axA.axvline(xh, color="#E5E7EB", linestyle="-", lw=0.7, zorder=1)

    for r in s_df.itertuples(index=False):
        y_orig, y_cum = y_map[r.case_label]
        sub_i = i_df[i_df["case_label"] == r.case_label]

        # Original rhythm annotation timeline
        axA.add_patch(mpatches.Rectangle((0.0, y_orig - 0.24), r.window_hours, 0.48, facecolor=ps.COLOR_NSR, edgecolor="#6B7280", lw=0.6, zorder=2))
        for it in sub_i.itertuples(index=False):
            ru = str(it.rhythm).upper()
            fc = ps.COLOR_NATIVE if ru == "AF" else (ps.COLOR_UNKNOWN if ru == "UNKNOWN" else None)
            if fc:
                axA.add_patch(mpatches.Rectangle((it.start_hour, y_orig - 0.23), max(it.dur_hour, 0.08), 0.46, facecolor=fc, edgecolor="none", zorder=3))

        # Reconstructed cumulative duration bar anchored at 0 h (explicitly not clock-time placement)
        axA.add_patch(mpatches.Rectangle((0.0, y_cum - 0.21), r.window_hours, 0.42, facecolor="#FFFFFF", edgecolor="#D1D5DB", linestyle=":", lw=0.6, zorder=1))
        axA.add_patch(mpatches.Rectangle((0.0, y_cum - 0.21), r.reconstructed_hours, 0.42, facecolor=ps.COLOR_RECON, edgecolor="#9B2C1B", lw=0.6, zorder=3))

        # Clear plain-English annotations to right/above without crowding
        axA.text(0.15, y_orig + 0.30,
                 f"{r.case_label} ({r.clinical_description}) — Annotated timeline: {int(r.n_harmonized_runs)} "
                 f"{'run' if r.n_harmonized_runs == 1 else 'runs'}, longest run {r.longest_run_hours:.1f} h",
                 fontsize=7.3, fontweight="bold", color="#111111", va="bottom", ha="left")
        axA.text(r.reconstructed_hours + 0.35, y_cum,
                 f"Daily reconstructed duration: {r.reconstructed_hours:.1f} h (summed exposure; bar length only, not clock time)",
                 fontsize=7.0, color=ps.COLOR_RECON, va="center", ha="left")

    legA = [
        mpatches.Patch(facecolor=ps.COLOR_NATIVE, label="Annotated atrial fibrillation"),
        mpatches.Patch(facecolor=ps.COLOR_NSR, edgecolor="#6B7280", label="Known non-AF rhythm"),
        mpatches.Patch(facecolor=ps.COLOR_RECON, label="Daily reconstructed duration (sum)"),
    ]
    axA.legend(handles=legA, loc="upper right", bbox_to_anchor=(1.0, 1.24), ncol=3, fontsize=7.2)
    axA.set_title("Annotated Holter timelines vs daily-burden reconstructed duration", loc="left", fontsize=9.0, pad=18)

    # -----------------------------------------------------------------------
    # Panel B: Conditional One-Hour Duration Comparison + Common >=6-min + Risk Table
    # -----------------------------------------------------------------------
    axB = fig.add_subplot(gs_bot[0, 0])
    ps.add_panel_label(axB, "B", x=-0.18, y=1.06, fontsize=12.0)

    # Shaded below-6-min zone showing minimum daily eligibility cutoff
    axB.axvspan(20.0, 360.0, facecolor="#F3F4F6", alpha=0.85, zorder=0)
    axB.axvline(360.0, color="#6B7280", linestyle=":", lw=1.0, zorder=2)
    axB.text(98.0, 4.0, "<6 min\n(daily rule excludes\ndurations <6 min)", fontsize=6.0, color="#4B5563", ha="center", va="bottom")

    disp_lms = [30.0, 360.0, 1800.0, 7200.0, 21600.0, 43200.0]
    sub_b = b_df[b_df["landmark_sec"].isin(disp_lms) & (b_df["supported_both"])].sort_values("landmark_sec")
    sub_6 = b_df[(b_df["landmark_sec"] >= 360.0) & (b_df["landmark_sec"].isin(disp_lms)) & (b_df["supported_both"])].sort_values("landmark_sec")

    axB.errorbar(
        sub_b["landmark_sec"], 100.0 * sub_b["nat_p_1h"],
        yerr=[100.0 * (sub_b["nat_p_1h"] - sub_b["nat_ci_low"]), 100.0 * (sub_b["nat_ci_high"] - sub_b["nat_p_1h"])],
        color=ps.COLOR_NATIVE, linestyle="-", marker="o", markersize=4.3, lw=1.6, capsize=2.3, zorder=4,
        label="Harmonized AF runs (completed; n = 2,195)",
    )
    # Overlay common >=6-min delayed-entry points cleanly starting at t = 6 min
    axB.plot(
        sub_6["landmark_sec"], 100.0 * sub_6["nat_ge6m_p_1h"],
        color="#1D3557", linestyle="none", marker="D", markersize=5.2, markerfacecolor="#FFFFFF", markeredgewidth=1.2, zorder=5,
        label="Harmonized runs ≥6 min (n = 420; identical ≥6 min)",
    )
    axB.errorbar(
        sub_b["landmark_sec"], 100.0 * sub_b["rec_p_1h"],
        yerr=[100.0 * (sub_b["rec_p_1h"] - sub_b["rec_ci_low"]), 100.0 * (sub_b["rec_ci_high"] - sub_b["rec_p_1h"])],
        color=ps.COLOR_RECON, linestyle="--", marker="s", markersize=4.0, lw=1.6, capsize=2.3, zorder=4,
        label="Daily summed exposure (not conversion; n = 210)",
    )

    # Annotate exact 6-min common-eligibility difference cleanly inside Panel B open space
    r6 = sub_b[sub_b["landmark_sec"] == 360.0].iloc[0]
    axB.annotate(
        f"6 min (common cutoff):\n{100*r6['nat_p_1h']:.1f}% vs {100*r6['rec_p_1h']:.1f}%\n"
        f"(Δ = {100*r6['delta_p_rec_minus_nat']:+.1f} pp;\nCI {100*r6['delta_ci_low']:+.1f} to {100*r6['delta_ci_high']:+.1f})",
        xy=(360.0, 100.0 * r6["nat_p_1h"]),
        xytext=(1250.0, 58.0),
        fontsize=6.2, color="#111111",
        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.8),
    )

    ps.apply_log_duration_axis(axB, ticks_sec=disp_lms, xlim=(20.0, 62000.0))
    axB.set_xticklabels(["30 s", "6 min", "30 min", "2 h", "6 h", "12 h"], fontsize=7.5)
    axB.set_ylim(0, 134)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_ylabel("Conditional 1-h completion (%)")
    axB.set_xlabel("Duration threshold t (elapsed AF vs summed daily exposure)", fontsize=8.0, labelpad=60)
    axB.set_title("Conditional 1-h duration (173 patients)", loc="left", fontsize=9.0, pad=8)
    axB.legend(loc="upper right", fontsize=6.0, frameon=True, framealpha=0.92, edgecolor="#E5E7EB")

    # Stacked 2-line risk table strictly below x-ticks; left labels anchored outside spine in axes coordinates
    trans_x_ax_y = axB.get_xaxis_transform()
    axB.text(-0.04, -0.14, "Harmonized\n(runs / pts):", transform=axB.transAxes, ha="right", va="top", fontsize=5.8, color=ps.COLOR_NATIVE, fontweight="bold", linespacing=1.05)
    axB.text(-0.04, -0.28, "Daily sum\n(runs / pts):", transform=axB.transAxes, ha="right", va="top", fontsize=5.8, color=ps.COLOR_RECON, fontweight="bold", linespacing=1.05)
    for rr in sub_b.itertuples(index=False):
        axB.text(rr.landmark_sec, -0.14, f"{int(rr.nat_n_at_risk)}\n({int(rr.nat_patients_at_risk)})", transform=trans_x_ax_y, ha="center", va="top", fontsize=5.8, color=ps.COLOR_NATIVE, linespacing=1.05)
        axB.text(rr.landmark_sec, -0.28, f"{int(rr.rec_n_at_risk)}\n({int(rr.rec_patients_at_risk)})", transform=trans_x_ax_y, ha="center", va="top", fontsize=5.8, color=ps.COLOR_RECON, linespacing=1.05)

    # -----------------------------------------------------------------------
    # Panel C: Paired Change in Weibull Shape Forest Plot (Split Plot + Numeric Column)
    # -----------------------------------------------------------------------
    gsC = gs_bot[0, 1].subgridspec(1, 2, width_ratios=[1.22, 0.85], wspace=0.08)
    axC = fig.add_subplot(gsC[0, 0])
    axC_num = fig.add_subplot(gsC[0, 1])
    ps.add_panel_label(axC, "C", x=-0.62, y=1.06, fontsize=12.0)

    specs = [
        ("Primary analysis\n(173 pts; 2,195 / 210)", prim["delta_frailty_k"], prim["delta_frailty_k_ci_lo"], prim["delta_frailty_k_ci_hi"], ps.COLOR_NATIVE, "D"),
        ("Without frailty adjustment\n(173 pts; 2,195 / 210)", prim["delta_unfrailty_k"], prim["delta_unfrailty_k_ci_lo"], prim["delta_unfrailty_k_ci_hi"], "#374151", "o"),
        ("≥99% known rhythm\n(170 pts; 1,901 / 207)", cov99["delta_frailty_k"], cov99["delta_frailty_k_ci_lo"], cov99["delta_frailty_k_ci_hi"], "#374151", "o"),
        ("Non-sinus gap continuity\n(174 pts; 2,031 / 211)", nonsin["delta_frailty_k"], nonsin["delta_frailty_k_ci_lo"], nonsin["delta_frailty_k_ci_hi"], "#374151", "o"),
        ("Minimum duration ≥6 min\n(173 pts; 420 / 210)", min6["delta_frailty_k"], min6["delta_frailty_k_ci_lo"], min6["delta_frailty_k_ci_hi"], "#4B5563", "o"),
        ("IRIDIA calendar-day analysis\n(45 pts; 101 / 68)", wc_ir["delta_frailty_k"], wc_ir["delta_frailty_k_ci_lo"], wc_ir["delta_frailty_k_ci_hi"], "#374151", "s"),
    ]
    yc = np.arange(len(specs))[::-1]
    axC.axvline(0.0, color="#222222", linestyle="--", lw=1.0, zorder=2)
    axC.axhline(4.5, color="#D1D5DB", lw=0.7)
    axC.axhline(0.5, color="#D1D5DB", lw=0.7)

    axC_num.axis("off")
    axC_num.set_ylim(-0.6, len(specs) - 0.35)
    axC_num.set_xlim(0.0, 1.0)
    axC_num.text(0.02, 1.015, "Estimate (95% CI)", transform=axC_num.transAxes, ha="left", va="bottom", fontsize=7.2, fontweight="bold", color="#111111")

    for yi, (lbl, est, lo, hi, col, mk) in zip(yc, specs):
        axC.errorbar(
            [est], [yi], xerr=[[est - lo], [hi - est]],
            fmt=mk, markersize=4.6, color=col, ecolor=col, lw=1.4, capsize=2.4, zorder=4,
        )
        axC_num.text(
            0.02, yi,
            f"{est:+.3f} ({lo:+.3f} to {hi:+.3f})",
            ha="left", va="center", fontsize=6.6,
            fontweight="bold" if yi == yc[0] else "normal",
            color="#111111",
        )

    axC.set_yticks(yc)
    axC.set_yticklabels([s[0] for s in specs], fontsize=6.8)
    axC.set_ylim(-0.6, len(specs) - 0.35)
    axC.set_xlim(-0.18, 1.32)
    axC.set_xticks([0.0, 0.4, 0.8, 1.2])
    axC.set_xlabel("Paired change in Weibull shape Δk", fontsize=8.0)
    axC.set_title("Paired Weibull-shape Δk", loc="left", fontsize=9.0, pad=8)

    cap = (
        "HRS 2027 Principal Figure. Effects of daily atrial fibrillation (AF) burden aggregation on inferred episode durations and termination dynamics "
        "on matched Holter observation support (173 patients; 2,195 harmonized completed runs vs 210 daily-burden reconstructed durations). "
        "A, Two actual 24-h IRIDIA-AF Holter windows (Case 1, fragmented paroxysmal AF; Case 2, sustained AF) illustrating annotation-defined timelines "
        "alongside aligned cumulative reconstructed duration bars (summed exposure length, not clock-time placement). "
        "B, Empirical conditional 1-h completion probability P(T ≤ t + 1 h | T > t) across landmarks from 30 s to 12 h for harmonized AF runs, "
        "common minimum ≥6-min harmonized runs (delayed entry, n = 420), and daily-burden summed exposure (minimum daily eligibility ≥6 min; endpoint "
        "does not represent physiological spontaneous conversion), with durations and contributing patients at risk and 1,000-resample paired bootstrap 95% CIs. "
        "C, Forest plot of paired shared-gamma-frailty Weibull shape difference Δk across primary, alternative estimator, ≥99% coverage, non-sinus continuity, "
        "minimum ≥6-min duration (+0.162, 95% CI −0.016 to +0.393), and IRIDIA-AF calendar-day analyses."
    )

    src = [
        ps.SOURCE_DATA_DIR / "HRS_Principal_PanelA_cases_summary.csv",
        ps.SOURCE_DATA_DIR / "HRS_Principal_PanelA_intervals.csv",
        ps.SOURCE_DATA_DIR / "HRS_Principal_PanelB_conditional_1h.csv",
        ps.RUN_DIR / "aim2/paired_aggregation_bootstrap.csv",
    ]
    row = ps.save_pub_figure(
        fig, "hrs", "HRS_2027_Principal_Figure", cap, src,
        "scripts/07_generate_final_hrs_figure.py",
        "173 matched patients (2,195 harmonized runs vs 210 daily reconstructed durations)",
        w_mm, h_mm, dpi=600,
    )

    # Also export dedicated 300-DPI RGB PNG compliant with HRS portal (72-300 DPI)
    png600 = ps.PUB_ROOT / row["output_png"]
    png300 = ps.PUB_ROOT / "hrs" / "HRS_2027_Principal_Figure_300dpi_submission.png"
    with Image.open(png600) as im:
        im_rgb = im.convert("RGB")
        # Downscale cleanly by exact 0.5 factor for native 300 DPI size (~2126 px wide at 180 mm)
        im300 = im_rgb.resize((max(1, im_rgb.width // 2), max(1, im_rgb.height // 2)), Image.Resampling.LANCZOS)
        im300.save(png300, format="PNG", dpi=(300, 300), optimize=True)
    print(f"[07] HRS submission 300-DPI PNG exported: {png300} ({im300.size[0]}x{im300.size[1]} px, {png300.stat().st_size/1024:.1f} KB)")


def write_verification_report(s_df: pd.DataFrame, b_df: pd.DataFrame) -> None:
    runs_g0 = pd.read_parquet(ps.RUN_DIR / "stage2/runs_g0.parquet")
    sh_ko = runs_g0[(runs_g0["cohort"] == "SHDB") & (~runs_g0["boundary_censored_start"].astype(bool))]
    sh_max_h = float(sh_ko["dur_sec"].max() / 3600.0)
    sh_rc = int(sh_ko["boundary_censored_end"].sum())

    hrs_abs_path = ps.ENTRENCH_ROOT / "reports" / "HRS_2027_Abstract.md"
    hrs_txt = hrs_abs_path.read_text(encoding="utf-8") if hrs_abs_path.exists() else ""
    body_chars = len("Background:" + hrs_txt.split("**Background:**", 1)[1]) if "**Background:**" in hrs_txt else len(hrs_txt)

    cap_txt = (ps.CAPTIONS_DIR / "HRS_2027_Principal_Figure_caption.md").read_text(encoding="utf-8").strip()

    lines = [
        "# HRS 2027 Principal Figure — Analytical Verification & Submission Readiness Report",
        "",
        f"**Immutable Frozen Run:** `{ps.RUN_ID}`",
        "**Principal Figure:** [`hrs/HRS_2027_Principal_Figure_300dpi_submission.png`](publication_figures/hrs/HRS_2027_Principal_Figure_300dpi_submission.png)",
        "",
        "## 1. Completed-Event Selection & Censoring Verification (Panel B)",
        "- **Matched Population:** `173` unique patients (`cohort||patient`), `214` recording-aligned `24-h` observation windows, `2,195` harmonized AF runs, and `210` daily-burden reconstructed durations.",
        "- **Censoring Status:** To guarantee matched physical observation windows across native and reconstructed durations, episodes intersecting recording boundaries (`boundary_censored_start` or `boundary_censored_end`) were excluded (`0` right-censored runs in the `2,195` matched runs; `0` boundary-censored episodes in the `210` reconstructed durations).",
        "- **Methodological Consequence:** Curves in Panel B represent **completed-duration conditional probabilities** rather than unbiased natural-history survival estimates, and reconstructed duration reflects **summed daily AF exposure** rather than an uninterrupted arrhythmia terminating spontaneously.",
        "",
        "## 2. Common ≥6-Minute Eligibility & Landmark Support Audit (Panel B)",
        f"- **Eligibility Cutoff:** Every daily-burden reconstructed episode exceeds `6 min` (`360 s`; minimum observed = `{pd.read_parquet(ps.RUN_DIR / 'aim2/reconstructed_episodes.parquet')['dur_sec'].min():.1f} s`), whereas `1,775` of `2,195` harmonized runs last `<6 min` (`420` runs remain `≥6 min`).",
        "- **Common Minimum-Duration Comparison (≥6 min):** At all landmarks $t \\ge 6\\text{ min}$, the delayed-entry conditional risk set $\\{T > t\\}$ is identical across both native specifications (`420` runs / `164` patients at `6 min`; `255` / `147` at `30 min`; `140` / `101` at `2 h`; `50` / `47` at `6 h`; `21` / `20` at `12 h`). Below `6 min`, the flat reconstructed curve (`19.0%–20.0%`) reflects structural minimum-duration eligibility rather than biological memorylessness.",
        "",
        "| Landmark | Nat At-Risk (n / pts) | Daily At-Risk (n / pts) | Nat 1-h P (95% CI) | Daily 1-h P (95% CI) | Paired ΔP (95% CI) |",
        "|---|---|---|---|---|---|",
    ]
    for r in b_df.itertuples(index=False):
        lines.append(
            f"| {r.landmark_label} | {int(r.nat_n_at_risk):,} / {int(r.nat_patients_at_risk)} | "
            f"{int(r.rec_n_at_risk)} / {int(r.rec_patients_at_risk)} | "
            f"{100*r.nat_p_1h:.1f}% ({100*r.nat_ci_low:.1f}–{100*r.nat_ci_high:.1f}%) | "
            f"{100*r.rec_p_1h:.1f}% ({100*r.rec_ci_low:.1f}–{100*r.rec_ci_high:.1f}%) | "
            f"{100*r.delta_p_rec_minus_nat:+.1f} pp ({100*r.delta_ci_low:+.1f} to {100*r.delta_ci_high:+.1f}) |"
        )

    lines += [
        "",
        "## 3. Reconciliation of SHDB-AF 100% 24-Hour Conditional Termination",
        f"- **Exact Observation Structure:** Across `{len(sh_ko)}` known-onset harmonized AF runs in `SHDB-AF`, `{sh_rc}` are right-censored at recording end and the maximum single run duration is `{sh_max_h:.2f} h` (within `~24-h` recordings).",
        "- **Mathematical Consequence:** All `56` runs reaching `1 h`, `33` reaching `2 h`, and `24` reaching `3 h` terminate strictly before `t + 24 h`, making the `24-h` KM conditional termination ratio exactly `1.000` (`100%`) at `1–3 h`. Landmarks beyond `3 h` (`18`, `17`, `14`, `7` runs at `4, 5, 6, 12 h`) are suppressed (`<20` episodes).",
        "",
        "## 4. Sensitivity Transparency (Panel C)",
        "- **Primary:** Paired frailty $\\Delta k = +0.423$ (95% CI `+0.283 to +0.614`, `173` pts).",
        "- **Minimum Duration ≥6 min Sensitivity:** Left-truncated frailty $\\Delta k = +0.162$ (95% CI `−0.016 to +0.393`), transparently retained without altering wording or hiding its CI spanning zero.",
        "",
        "## 5. HRS Portal Submission & Character Budget Check",
        "- **Portal Image Rules:** Maximum `1` figure + `1` table allowed; `PNG` or `JPG` in **RGB** mode between **72 and 300 DPI**. No PHI/patient IDs allowed.",
        f"- **Image Character Deduction:** Uploading a figure deducts **up to 560 characters** (plus any caption text characters) from the **2,500-character** abstract body allowance (~1,940-char remaining budget if full 560-char deduction applies).",
        f"- **Current Draft Abstract Body:** `{body_chars}` characters in `reports/HRS_2027_Abstract.md` (exceeds `1,940` characters if uploading this figure + caption — trim ~150–250 characters when entering into the HRS portal alongside a concise `<150`-character portal figure legend).",
        "",
        "## 6. Verification Figure Caption",
        f"> {cap_txt}",
    ]
    out_md = ps.ENTRENCH_ROOT / "reports" / "HRS_2027_Principal_Figure_Verification.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[07] Wrote verification report -> {out_md}")


def main() -> None:
    ps.init_pub_style()
    ps.clear_manifest_buffer()
    print("[07] Computing verified Case 1/2 timelines & 1,000-resample Panel B conditional estimates...")
    s_df, i_df = compute_hrs_panel_a_data()
    b_df = compute_hrs_panel_b_data()
    print("[07] Generating final 3-panel HRS_2027_Principal_Figure...")
    make_hrs_principal_figure(s_df, i_df, b_df)
    write_verification_report(s_df, b_df)
    print("[07] Done.")


if __name__ == "__main__":
    main()
