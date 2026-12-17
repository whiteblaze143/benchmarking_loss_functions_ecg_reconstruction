# HRS 2027 Principal Figure — Analytical Verification & Submission Readiness Report

**Immutable Frozen Run:** `run_20261128T042010Z_cc84d8b0`
**Principal Figure:** [`hrs/HRS_2027_Principal_Figure_300dpi_submission.png`](publication_figures/hrs/HRS_2027_Principal_Figure_300dpi_submission.png)

## 1. Completed-Event Selection & Censoring Verification (Panel B)
- **Matched Population:** `173` unique patients (`cohort||patient`), `214` recording-aligned `24-h` observation windows, `2,195` harmonized AF runs, and `210` daily-burden reconstructed durations.
- **Censoring Status:** To guarantee matched physical observation windows across native and reconstructed durations, episodes intersecting recording boundaries (`boundary_censored_start` or `boundary_censored_end`) were excluded (`0` right-censored runs in the `2,195` matched runs; `0` boundary-censored episodes in the `210` reconstructed durations).
- **Methodological Consequence:** Curves in Panel B represent **completed-duration conditional probabilities** rather than unbiased natural-history survival estimates, and reconstructed duration reflects **summed daily AF exposure** rather than an uninterrupted arrhythmia terminating spontaneously.

## 2. Common ≥6-Minute Eligibility & Landmark Support Audit (Panel B)
- **Eligibility Cutoff:** Every daily-burden reconstructed episode exceeds `6 min` (`360 s`; minimum observed = `403.7 s`), whereas `1,775` of `2,195` harmonized runs last `<6 min` (`420` runs remain `≥6 min`).
- **Common Minimum-Duration Comparison (≥6 min):** At all landmarks $t \ge 6\text{ min}$, the delayed-entry conditional risk set $\{T > t\}$ is identical across both native specifications (`420` runs / `164` patients at `6 min`; `255` / `147` at `30 min`; `140` / `101` at `2 h`; `50` / `47` at `6 h`; `21` / `20` at `12 h`). Below `6 min`, the flat reconstructed curve (`19.0%–20.0%`) reflects structural minimum-duration eligibility rather than biological memorylessness.

| Landmark | Nat At-Risk (n / pts) | Daily At-Risk (n / pts) | Nat 1-h P (95% CI) | Daily 1-h P (95% CI) | Paired ΔP (95% CI) |
|---|---|---|---|---|---|
| 30 s | 1,150 / 173 | 210 / 173 | 82.9% (76.8–87.1%) | 19.0% (13.6–24.5%) | -63.8 pp (-70.3 to -56.5) |
| 5 m | 452 / 165 | 210 / 173 | 57.1% (48.3–64.8%) | 20.0% (14.4–25.7%) | -37.1 pp (-45.7 to -27.8) |
| 6 m | 420 / 164 | 210 / 173 | 53.8% (44.7–62.0%) | 20.0% (14.4–25.7%) | -33.8 pp (-42.5 to -24.1) |
| 30 m | 255 / 147 | 189 / 154 | 36.9% (29.9–44.3%) | 19.0% (13.4–25.0%) | -17.8 pp (-25.6 to -10.7) |
| 2 h | 140 / 101 | 141 / 116 | 32.1% (24.2–40.1%) | 18.4% (12.2–25.4%) | -13.7 pp (-22.0 to -4.9) |
| 6 h | 50 / 47 | 64 / 56 | 18.0% (7.7–29.4%) | 18.8% (9.9–28.4%) | +0.8 pp (-9.5 to +10.3) |
| 12 h | 21 / 20 | 28 / 26 | 14.3% (0.0–28.6%) | 10.7% (0.0–21.4%) | -3.6 pp (-14.7 to +7.4) |

## 3. Reconciliation of SHDB-AF 100% 24-Hour Conditional Termination
- **Exact Observation Structure:** Across `729` known-onset harmonized AF runs in `SHDB-AF`, `0` are right-censored at recording end and the maximum single run duration is `20.97 h` (within `~24-h` recordings).
- **Mathematical Consequence:** All `56` runs reaching `1 h`, `33` reaching `2 h`, and `24` reaching `3 h` terminate strictly before `t + 24 h`, making the `24-h` KM conditional termination ratio exactly `1.000` (`100%`) at `1–3 h`. Landmarks beyond `3 h` (`18`, `17`, `14`, `7` runs at `4, 5, 6, 12 h`) are suppressed (`<20` episodes).

## 4. Sensitivity Transparency (Panel C)
- **Primary:** Paired frailty $\Delta k = +0.423$ (95% CI `+0.283 to +0.614`, `173` pts).
- **Minimum Duration ≥6 min Sensitivity:** Left-truncated frailty $\Delta k = +0.162$ (95% CI `−0.016 to +0.393`), transparently retained without altering wording or hiding its CI spanning zero.

## 5. HRS Portal Submission & Character Budget Check
- **Portal Image Rules:** Maximum `1` figure + `1` table allowed; `PNG` or `JPG` in **RGB** mode between **72 and 300 DPI**. No PHI/patient IDs allowed.
- **Image Character Deduction:** Uploading a figure deducts **up to 560 characters** (plus any caption text characters) from the **2,500-character** abstract body allowance (~1,940-char remaining budget if full 560-char deduction applies).
- **Abstract and Figure 1 budget** The current draft has 1,717 body characters plus its caption (1,841 total, counting plain-text section headings and line breaks; title excluded). Adding the maximum 560-character image deduction gives 2,401 of 2,500 characters. The portal calculates the actual charge, so verify the portal count after upload.
- **Figure 1 author-review export** [Six-hour Holter windows](publication_figures/hrs/HRS_2027_Six_Hour_Windows_Review.png). This is the scatter plot referenced in the current abstract, exported as a 1920 × 1350 RGB PNG at 300 dpi. The panel audit above describes the earlier composite, not this selected abstract figure.
- **Portal caption** Figure 1. Total AF time and longest annotated AF episode in 142 Holter windows with at least 6 hours of AF.

- **Author checks before submission** Disclose AI-assisted language editing as required. Confirm figure-policy eligibility with HRS because figure creation provenance needs author review. Check the author roster, disclosures, and portal preview before submitting by the extended deadline of December 20, 2026 at 11:59 p.m. ET. The HRS presentation page currently lists this extension, while the PDF guidelines retain December 16; verify the portal deadline before submission. [HRS presentation page](https://heartrhythm.com/present) · [Heart Rhythm 2027 abstract guidelines](https://heartrhythm.com/sites/default/files/2026-11/HRS2027%20Abstract%20Submission%20Guidelines%20and%20Checklist.pdf)
- **Covariates** The termination models in this abstract use patient-level frailty and have no explicit age or sex adjustment. The six-hour result is a descriptive comparison of two measurements within the same window.

## 6. Verification Figure Caption
> HRS 2027 Principal Figure. Effects of daily atrial fibrillation (AF) burden aggregation on inferred episode durations and termination dynamics on matched Holter observation support (173 patients; 2,195 harmonized completed runs vs 210 daily-burden reconstructed durations). A, Two actual 24-h IRIDIA-AF Holter windows (Case 1, fragmented paroxysmal AF; Case 2, sustained AF) illustrating annotation-defined timelines alongside aligned cumulative reconstructed duration bars (summed exposure length, not clock-time placement). B, Empirical conditional 1-h completion probability P(T ≤ t + 1 h | T > t) across landmarks from 30 s to 12 h for harmonized AF runs, common minimum ≥6-min harmonized runs (delayed entry, n = 420), and daily-burden summed exposure (minimum daily eligibility ≥6 min; endpoint does not represent physiological spontaneous conversion), with durations and contributing patients at risk and 1,000-resample paired bootstrap 95% CIs. C, Forest plot of paired shared-gamma-frailty Weibull shape difference Δk across primary, alternative estimator, ≥99% coverage, non-sinus continuity, minimum ≥6-min duration (+0.162, 95% CI −0.016 to +0.393), and IRIDIA-AF calendar-day analyses.
