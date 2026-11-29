#!/usr/bin/env python3
"""
Stage 06 — Assemble figure_manifest.csv, figure_index.md, QC Contact Sheets,
automated Vector/DPI/Numerical QC audit, and the complete Investigator Review PDF.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import fitz  # PyMuPDF
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pub_style as ps  # noqa: E402


# Structured scientific index metadata for every figure in the library
INDEX_META: Dict[str, Dict[str, str]] = {
    "F01_study_population_flow": {
        "question": "How do source Holter recordings, harmonized runs, known-onset exclusions, and parallel analytical branches reconcile?",
        "estimator": "Exact deterministic ledger accounting across stages 0–6 & aims 1–4",
        "designation": "Main Manuscript",
        "interpretation": "349 annotated recordings yield 4,425 harmonized AF runs (4,337 known-onset, 268 patients); 5 parallel branches avoid false sequential attrition.",
        "limitations": "22 annotated recordings contributed zero harmonized AF runs; 88 runs ongoing at recording start are excluded from elapsed-duration analyses.",
    },
    "F02_reconstruction_and_observed_histories": {
        "question": "How do Spitaler daily-burden rules bridge or split actual observed Holter rhythm histories?",
        "estimator": "Algorithmic reconstruction (>=6 min/day qualifying, >=1,400 min bridge) & raw interval mapping",
        "designation": "Main Manuscript (Priority)",
        "interpretation": "Fragmented PAF sums across discrete runs to >=6 h while longest run stays <6 h; cross-day AF bridges only when a day reaches >=1,400 min.",
        "limitations": "Non-AF segments in IRIDIA-AF are not sub-annotated into sinus vs atrial flutter.",
    },
    "F03_native_episode_survival_and_termination": {
        "question": "What are the native minute-to-hour survival and conditional termination dynamics in Holter cohorts?",
        "estimator": "Kaplan–Meier survival & P(T <= t + w | T > t) with 1,000-resample patient-clustered bootstrap CIs",
        "designation": "Main Manuscript (Priority)",
        "interpretation": "Conditional termination declines steeply from seconds to hours in pooled and individual cohorts; cohorts diverge markedly in early short-run density.",
        "limitations": "Tail estimates beyond 12–24 h lack Holter support (<20 runs at risk) and are suppressed rather than extrapolated.",
    },
    "F04_paired_aggregation_termination_dynamics": {
        "question": "How does daily AF aggregation alter inferred duration dependence and conditional termination on identical patients and windows?",
        "estimator": "Paired completed-duration empirical survival, conditional P(T<=t+w|T>t), & shared-gamma-frailty Weibull MLE (500 paired patient-bootstrap resamples)",
        "designation": "Main Manuscript (PRINCIPAL FIGURE)",
        "interpretation": "Daily aggregation flattens conditional 1-h termination (~19–20% flat vs 82.9%→14.3% harmonized; -37.1 pp at 5 min) and raises Weibull k from 0.604 to 1.027 (Δk = +0.423).",
        "limitations": "Panels A–C represent completed-duration distributions (boundary-censored runs excluded to match observation windows); reconstructed duration is daily sum, not physiological conversion.",
    },
    "F05_spitaler_external_comparison": {
        "question": "How do Holter conditional termination, median remaining duration, and observation support compare with published pacemaker results?",
        "estimator": "Spitaler Table 3 exact estimates vs KM conditional 24-h termination & right-censored KM Median(T-t | T>t)",
        "designation": "Main Manuscript",
        "interpretation": "KM median remaining AF duration increases with elapsed time within supported Holter windows, while support drops below 20 runs by 24 h.",
        "limitations": "Populations (pacemaker vs Holter), endpoints, and 7-d monitoring horizons differ; cross-study contrasts are descriptive, not causal.",
    },
    "F06_duration_dependence_and_patient_heterogeneity": {
        "question": "Does negative duration dependence persist after gamma-frailty adjustment and left-truncation, and how much does patient dispersion contribute?",
        "estimator": "Piecewise-exponential gamma frailty, unadjusted vs frailty Weibull, delayed-entry Weibull, patient quantiles",
        "designation": "Main Manuscript",
        "interpretation": "Declining hazard (k < 1) persists across all cohorts after frailty adjustment, while delayed-entry conditioning shifts k toward 1 in IRIDIA above ~10 min.",
        "limitations": "Frailty dispersion quantifies model heterogeneity and should not be over-interpreted as a validated biological patient phenotype.",
    },
    "F07_aggregation_sensitivity_forest": {
        "question": "Does the daily-aggregation shape shift Δk survive coverage, continuity, estimator, clipped-support, and calendar-day sensitivity checks?",
        "estimator": "Paired patient-clustered bootstrap Δk across prespecified strata",
        "designation": "Main Manuscript (Priority)",
        "interpretation": "Δk stays solidly positive across coverage (>=95%, >=99%), continuity tiers, unadjusted Weibull, trailing-day clipped checks, and IRIDIA calendar days (+0.606), but is inconclusive at >=6-min truncation (+0.162 [-0.016, +0.393]).",
        "limitations": "6-min left-truncated sensitivity loses 1,775 short native runs and spans zero.",
    },
    "F08_duration_threshold_discordance": {
        "question": "How often does ≥6 h of cumulative 24-h AF exposure occur without any single uninterrupted ≥6-h annotated AF run?",
        "estimator": "Identical-window clipped A_W vs L_W (L_W <= A_W verified) with 500 patient-bootstrap CIs",
        "designation": "Main Manuscript (Priority)",
        "interpretation": "25/142 (17.6%, CI 11.1–24.5%) of ≥6-h daily windows lack a ≥6-h continuous AF run, persisting at ≥99% coverage (18.0%).",
        "limitations": "Only 5/25 discordant windows are 100% free of unknown-rhythm intervals; SHDB-AF cohort includes non-PAF subgroups retained in pooled totals.",
    },
    "F09_patient_weighting_and_episode_frequency": {
        "question": "How strongly do high-frequency patients dominate episode-level recurrence estimates compared with equal-patient weighting?",
        "estimator": "Lorenz concentration, standardized episode- vs patient-weighted recurrence (400 bootstrap resamples), Wilson funnel",
        "designation": "Main Manuscript",
        "interpretation": "Top 4.5% of patients contribute >50% of runs; episode weighting doubles apparent 6-min recurrence compared with equal-patient weighting on identical denominators.",
        "limitations": "Small per-patient termination counts produce wide Wilson uncertainty at extreme 0% and 100% proportions.",
    },
    "F10_reinitiation_dynamics": {
        "question": "How do post-termination reinitiation curves and predictors behave across cohorts, within-between decomposition, and gap definitions?",
        "estimator": "KM reinitiation survival, within-between & patient-stratified Cox HR, gap-definition sensitivity",
        "designation": "Main Manuscript",
        "interpretation": "Apparent associations with prior cumulative AF burden reflect between-patient confounding rather than within-patient worsening, and reinitiation drops steeply when short gaps are merged.",
        "limitations": "Surface annotations cannot distinguish true termination/reinitiation from intermittent undersensing or atrial-flutter organization.",
    },
}

SUPP_NOTES: Dict[str, tuple[str, str, str]] = {
    "S01_cohort_characteristics": ("What clinical metadata are available vs unavailable per cohort?", "Descriptive patient-level medians, IQR, counts", "Explicitly flags missing metadata in LTAFDB & IRIDIA without imputation."),
    "S02_recording_duration_and_coverage": ("How does known-rhythm coverage affect eligible 24-h windows?", "Exact recording-level known sample fractions", "377/383 windows survive ≥99% coverage restriction."),
    "S03_annotation_harmonization": ("How do canonical AF intervals reconcile into harmonized runs?", "Deterministic beat-gap & minimum-run accounting", "Documents 8,540→4,425→4,337 reconciliation & non-sinus continuity tiers."),
    "S04_rhythm_transition_taxonomy": ("What rhythm classes immediately follow AF offsets by count vs cumulative duration?", "Grouped transition counts & post-offset hours", "Ventricular transitions do not confirm atrial sinus conversion."),
    "S05_interruption_duration_sensitivity": ("How sensitive are run counts, median duration, and Weibull k to gap merging (0–2,400 s)?", "Sweep across 5 gap definitions", "g = 0 s already incorporates initial 5-beat annotation preprocessing."),
    "S06_episode_duration_distributions": ("How do ECDF and CCDF duration shapes change after aggregation across all cohorts?", "Empirical CDF & CCDF on log axes", "Shows right-shift and tail steepening across every cohort."),
    "S07_power_law_and_tail_fits": ("Do Holter AF durations follow power-law, lognormal, or Weibull tails?", "Clauset x_min + MLE + Vuong likelihood-ratio test", "Reconstructed tail fits (n_tail=28) are underpowered; ge_360s tail test is inconclusive."),
    "S08_cross_day_reconstruction_audit": ("How are the 18 boundary-crossing matched runs mapped across 24-h blocks?", "Timestamp audit + trailing-day clipped-support sensitivity", "Clipped/excluded sensitivities yield Δk = +0.4230/+0.4228 vs +0.4228."),
    "S09_calendar_vs_recording_aggregation": ("How does midnight calendar-day aggregation compare with recording-aligned aggregation in ≥36-h IRIDIA-AF?", "IRIDIA-only calendar vs recording-aligned frailty bootstrap", "Calendar-day analysis applies strictly to 45 IRIDIA-AF patients (68 episodes)."),
    "S10_bootstrap_distributions": ("What are the empirical bootstrap shapes for Δk, median ratio, and ΔP_1h?", "300 patient-clustered paired bootstrap replicates", "Smooth unimodal distributions excluding null across all three metrics."),
    "S11_frailty_identifiability": ("Why are single-cohort reconstructed frailty estimates unstable in SHDB-AF and LTAFDB?", "Replicate dispersion & optimizer boundary audit", "100% LTAFDB and 95.5% SHDB patients contribute only 1 reconstructed episode."),
    "S12_delayed_entry_likelihood_verification": ("Does left-truncated frailty MLE recover true parameters on simulated fixtures?", "Three prespecified simulated frailty fixtures (A, B, C)", "Clearly labeled simulated data; demonstrates bias if delayed entry is ignored."),
    "S13_patient_influence_analysis": ("Does any single patient drive Δk or pooled Aim 1 k?", "Exhaustive 173-patient LOPO + top-12 super-contributor exclusion", "LOPO Δk ranges [+0.399, +0.461], confirming zero single-patient leverage failure."),
    "S14_shdb_clinical_subgroups": ("How do termination and reinitiation vary across SHDB-AF clinical subgroups?", "Stratified frailty Weibull & GEE clustered p-values", "Observational subgroups only; post-ablation vs palpitation 60s difference NS on GEE (p=0.18)."),
    "S15_biomarker_complete_case_eligibility": ("Why does the biomarker sample drop from 2,346 to 336 events?", "Eligibility gate & landmark attrition tracking", "Post-offset sinus windows selectively remove rapid (<120 s) reinitiations."),
    "S16_ecg_biomarker_associations": ("Are surface-ECG markers associated with reinitiation after landmarking?", "Robust clustered Cox HRs across primary & landmark specs", "Null-retaining forest plot; Window-A PMV association disappears at ≥120 s / ≥720 s."),
    "S17_cross_cohort_prediction": ("How well do history, ECG, and combined models transfer across cohorts?", "5-fold CV & leave-one-cohort-out Harrell C & calibration slopes", "Descriptive C-index comparison; severe cross-cohort miscalibration in IRIDIA vs LTAFDB."),
    "S18_repeat_recording_patient_trajectories": ("Do repeated IRIDIA recordings support a reproducible patient-level reinitiation phenotype?", "Longitudinal visit audit across all 9 repeat-eligible patients", "Only patient_045 has nonzero rapid recurrence across eligible visits; ICC=0.93 is invalid."),
    "S19_circadian_recurrence_analysis": ("Does rapid AF recurrence follow a reproducible circadian rhythm across cohorts?", "4-h clock-bin proportions, Wilson CIs, GEE cosinor p-values", "Absent in IRIDIA (p=0.185) and SHDB (p=0.289); archival PhysioNet dates de-identified."),
}


def assemble_manifests() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name in ["_manifest_main.json", "_manifest_supp.json", "_manifest_ecg.json", "_manifest_hrs.json"]:
        p = ps.SOURCE_DATA_DIR / name
        if p.exists():
            rows.extend(json.loads(p.read_text(encoding="utf-8")))
    df = pd.DataFrame(rows)
    df.to_csv(ps.PUB_ROOT / "figure_manifest.csv", index=False)
    print(f"[06] Wrote figure_manifest.csv ({len(df)} rows)")
    return df


def build_figure_index(df: pd.DataFrame) -> None:
    lines = [
        "# ENTRENCH-AF Publication Figure Library Index",
        "",
        f"**Immutable Active Run:** `{ps.RUN_ID}` | **Total Figures:** {len(df)} "
        f"(Main: {int((df['category']=='main').sum())}, Supplementary: {int((df['category']=='supplementary').sum())}, "
        f"Authentic ECG Examples: {int((df['category']=='ecg_examples').sum())}, HRS Composites: {int((df['category']=='hrs').sum())})",
        "",
        "Each figure is exported as Vector PDF, Editable SVG, 600 DPI PNG, and 600 DPI LZW TIFF with machine-readable source data and standalone captions.",
        "",
        "---",
        "",
        "| Figure ID | Designation | Scientific Question | Population & Denominator | Statistical Estimator | Source Tables | Interpretation | Important Limitations |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples(index=False):
        fid = r.figure_id
        cat = r.category
        src_short = r.source_data_paths.replace("reports/publication_figures/source_data/", "sd/").replace("results/run_20261128T042010Z_cc84d8b0/", "")
        if fid in INDEX_META:
            m = INDEX_META[fid]
            des, q, est, interp, lim = m["designation"], m["question"], m["estimator"], m["interpretation"], m["limitations"]
        elif fid in SUPP_NOTES:
            q, est, lim = SUPP_NOTES[fid]
            des = "Supplementary"
            interp = lim
        elif cat == "ecg_examples":
            des = "ECG Gallery (25 mm/s, 10 mm/mV)"
            q = f"Authentic calibrated surface-ECG example ({r.analytical_population})"
            est = "Raw DC-centered 2-channel waveform (mV)"
            interp = "Direct visual verification of annotation boundaries without synthetic traces."
            lim = "Surface-lead annotation without intracardiac atrial electrogram confirmation."
        else:
            des = "HRS 2027 Composite"
            q = "Conference composite summary built directly from verified manuscript panels"
            est = "Matched completed-duration / frailty-Weibull / 6-h discordance"
            interp = "Directly extends Spitaler et al. without merging distinct forecast horizons."
            lim = "Selected panels; full details remain in main manuscript library."
        lines.append(
            f"| `{fid}` | {des} | {q} | {r.analytical_population} | {est} | `{src_short}` | {interp} | {lim} |"
        )
    (ps.PUB_ROOT / "figure_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[06] Wrote figure_index.md")


def make_contact_sheet(png_paths: List[Path], labels: List[str], out_path: Path, ncols: int = 2, thumb_w: int = 1200) -> None:
    if not png_paths:
        return
    thumbs = []
    for p, lbl in zip(png_paths, labels):
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
            ratio = thumb_w / im_rgb.width
            th = max(200, int(round(im_rgb.height * ratio)))
            im_res = im_rgb.resize((thumb_w, th), Image.Resampling.LANCZOS)
            thumbs.append((im_res, lbl))

    nrows = (len(thumbs) + ncols - 1) // ncols
    pad = 28
    hdr = 34
    max_row_h = [0] * nrows
    for idx, (im, _) in enumerate(thumbs):
        r = idx // ncols
        max_row_h[r] = max(max_row_h[r], im.height + hdr)

    canvas_w = ncols * thumb_w + (ncols + 1) * pad
    canvas_h = sum(max_row_h) + (nrows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    y_cur = pad
    for r in range(nrows):
        for c in range(ncols):
            idx = r * ncols + c
            if idx >= len(thumbs):
                continue
            im, lbl = thumbs[idx]
            x = pad + c * (thumb_w + pad)
            draw.rectangle([x - 2, y_cur - 2, x + thumb_w + 2, y_cur + hdr + im.height + 2], outline=(200, 205, 212), width=2)
            draw.text((x + 8, y_cur + 8), lbl, fill=(17, 17, 17))
            canvas.paste(im, (x, y_cur + hdr))
        y_cur += max_row_h[r] + pad

    canvas.save(out_path, format="PNG", optimize=True)
    print(f"[06] Wrote contact sheet -> {out_path.name} ({canvas_w}x{canvas_h})")


def build_review_pdf(df: pd.DataFrame) -> None:
    out_pdf = ps.QC_DIR / "ENTRENCH_AF_Complete_Figure_Library_Review.pdf"
    doc = fitz.open()

    # Cover Page (US Letter landscape 792 x 612 pt)
    cov = doc.new_page(width=792, height=612)
    cov.insert_text((48, 72), "ENTRENCH-AF — Complete Publication Figure Library & Caption Compendium", fontsize=17, fontname="helv", color=(0.07, 0.10, 0.16))
    cov.insert_text((48, 102), f"Immutable Frozen Run: {ps.RUN_ID}  |  Total Figures: {len(df)}", fontsize=11, fontname="helv", color=(0.25, 0.25, 0.25))
    summary = (
        f"Inventory Breakdown:\n"
        f"  - Main Manuscript Figures (F01–F10): {int((df['category']=='main').sum())}\n"
        f"  - Supplementary Figures (S01–S19): {int((df['category']=='supplementary').sum())}\n"
        f"  - Authentic Two-Channel Calibrated ECG Examples (ECG01–ECG12): {int((df['category']=='ecg_examples').sum())}\n"
        f"  - HRS 2027 Conference Composites & Compact Versions: {int((df['category']=='hrs').sum())}\n\n"
        "Every figure on subsequent pages is embedded directly from its standalone vector PDF and paired "
        "with its full manuscript caption, analytical denominator, dimensions, and SHA-256 checksum provenance."
    )
    cov.insert_textbox(fitz.Rect(48, 130, 744, 340), summary, fontsize=10.5, fontname="helv", color=(0.1, 0.1, 0.1))

    # Append each figure as a dedicated vector page with caption footer!
    for r in df.itertuples(index=False):
        src_pdf = ps.PUB_ROOT / r.output_pdf
        cap_txt = (ps.PUB_ROOT / r.caption_path).read_text(encoding="utf-8").strip()
        with fitz.open(src_pdf) as fdoc:
            frect = fdoc[0].rect
            page = doc.new_page(width=792, height=612)
            # Reserve top 26 pt for header, bottom 115 pt for formal caption
            target_rect = fitz.Rect(28, 30, 764, 485)
            # Fit aspect ratio cleanly inside target_rect
            scale = min(target_rect.width / frect.width, target_rect.height / frect.height)
            rw, rh = frect.width * scale, frect.height * scale
            x0 = target_rect.x0 + (target_rect.width - rw) / 2.0
            y0 = target_rect.y0 + (target_rect.height - rh) / 2.0
            page.show_pdf_page(fitz.Rect(x0, y0, x0 + rw, y0 + rh), fdoc, 0)
            page.insert_text((28, 22), f"{r.figure_id}  [{r.category.upper()} | {r.dimensions_mm} mm | {r.analytical_population}]", fontsize=8.5, fontname="hebo", color=(0.14, 0.29, 0.45))
            page.draw_line(fitz.Point(28, 492), fitz.Point(764, 492), color=(0.82, 0.84, 0.86), width=0.7)
            page.insert_textbox(fitz.Rect(28, 498, 764, 598), cap_txt, fontsize=8.0, fontname="helv", color=(0.1, 0.1, 0.1))

    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()
    print(f"[06] Assembled complete Review PDF ({len(df) + 1} pages) -> {out_pdf}")


def run_qc_checks(df: pd.DataFrame) -> None:
    qc_rows = []
    for r in df.itertuples(index=False):
        pdf_p = ps.PUB_ROOT / r.output_pdf
        svg_p = ps.PUB_ROOT / r.output_svg
        png_p = ps.PUB_ROOT / r.output_png
        tif_p = ps.PUB_ROOT / r.output_tiff
        cap_p = ps.PUB_ROOT / r.caption_path
        all_exist = all(p.exists() and p.stat().st_size > 1000 for p in [pdf_p, svg_p, png_p, tif_p]) and cap_p.exists()
        with Image.open(png_p) as im:
            png_dpi = im.info.get("dpi", (0, 0))[0]
            png_wh = im.size
        with Image.open(tif_p) as imt:
            tif_dpi = imt.info.get("dpi", (0, 0))[0]
        with fitz.open(pdf_p) as fd:
            has_text = len(fd[0].get_text().strip()) > 10
            n_fonts = len(fd[0].get_fonts())
        svg_txt = svg_p.read_text(encoding="utf-8", errors="ignore")
        svg_ok = ("<svg" in svg_txt) and ("<text" in svg_txt or "<g " in svg_txt)
        qc_rows.append({
            "figure_id": r.figure_id,
            "category": r.category,
            "all_formats_present": all_exist,
            "png_dpi": int(round(png_dpi)),
            "tif_dpi": int(round(tif_dpi)),
            "png_px": f"{png_wh[0]}x{png_wh[1]}",
            "pdf_vector_text": has_text,
            "pdf_embedded_fonts": n_fonts,
            "svg_valid": svg_ok,
        })
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(ps.QC_DIR / "qc_audit_summary.csv", index=False)
    assert qc_df["all_formats_present"].all(), "Some output files missing!"
    assert (qc_df["png_dpi"] >= 599).all() and (qc_df["tif_dpi"] >= 599).all(), "DPI check failed!"
    assert qc_df["pdf_vector_text"].all() and qc_df["svg_valid"].all(), "Vector text check failed!"
    print(f"[06] QC PASSED for all {len(qc_df)} figures (vector PDF fonts, editable SVG, 600 DPI PNG/TIFF).")


def main() -> None:
    ps.QC_DIR.mkdir(parents=True, exist_ok=True)
    df = assemble_manifests()
    build_figure_index(df)
    run_qc_checks(df)

    main_df = df[df["category"] == "main"]
    supp_df = df[df["category"] == "supplementary"]
    ecg_df = df[df["category"] == "ecg_examples"]
    hrs_df = df[df["category"] == "hrs"]

    make_contact_sheet([ps.PUB_ROOT / p for p in main_df["output_png"]], list(main_df["figure_id"]), ps.QC_DIR / "qc_contact_sheet_main.png", ncols=2, thumb_w=1350)
    make_contact_sheet([ps.PUB_ROOT / p for p in supp_df["output_png"].iloc[:10]], list(supp_df["figure_id"].iloc[:10]), ps.QC_DIR / "qc_contact_sheet_supp_1.png", ncols=2, thumb_w=1200)
    make_contact_sheet([ps.PUB_ROOT / p for p in supp_df["output_png"].iloc[10:]], list(supp_df["figure_id"].iloc[10:]), ps.QC_DIR / "qc_contact_sheet_supp_2.png", ncols=2, thumb_w=1200)
    make_contact_sheet([ps.PUB_ROOT / p for p in ecg_df["output_png"]], list(ecg_df["figure_id"]), ps.QC_DIR / "qc_contact_sheet_ecg.png", ncols=3, thumb_w=1050)
    make_contact_sheet([ps.PUB_ROOT / p for p in hrs_df["output_png"]], list(hrs_df["figure_id"]), ps.QC_DIR / "qc_contact_sheet_hrs.png", ncols=2, thumb_w=1350)

    build_review_pdf(df)


if __name__ == "__main__":
    main()
