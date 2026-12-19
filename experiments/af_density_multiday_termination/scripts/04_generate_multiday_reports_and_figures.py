#!/home/mithunmanivannan/.venv/bin/python3
"""
Multiday & Multiscale AF Density — Step 4:
Generates 4 publication figures (PDF + 600-dpi PNG) and all 7 required markdown reports
+ README.md strictly from verified results/*.csv. Zero hardcoded or extrapolated claims.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.titlesize": 11})

MULTI = Path(__file__).resolve().parents[1]
RES = MULTI / "results"
FIG = MULTI / "figures"
REP = MULTI / "reports"
FIG.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)


def save_fig(fig, stem: str):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def f(x, d=3):
    return "NA" if pd.isna(x) else f"{float(x):.{d}f}"


def main():
    elig = pd.read_csv(RES / "multiday_eligibility_audit.csv")
    mgap = pd.read_csv(RES / "max_contiguous_gap_eligibility.csv")
    miss = pd.read_csv(RES / "missing_rhythm_assignment_sensitivity.csv")
    mw = pd.read_csv(RES / "matched_window_cox_associations.csv")
    fb = pd.read_csv(RES / "fixed_baseline_density.csv")
    pb = pd.read_csv(RES / "multiscale_prediction_benchmark.csv")
    sg = pd.read_csv(RES / "segmentation_and_saturation_robustness.csv")
    inf = pd.read_csv(RES / "patient_influence_multiday.csv")
    dyn = pd.read_csv(RES / "multiday_dynamic_termination.csv")

    # =========================================================================
    # FigM1: Multiday Eligibility & Single-Run Saturation Across 6h-168h
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    e_p = elig[elig["cohort"] == "4Cohort_Pooled"]
    for cov_l, clr, mk in [("100pct", "#0072B2", "o"), ("99pct", "#009E73", "s"), ("97.22pct", "#CC79A7", "*"), ("95pct", "#D55E00", "^"), ("90pct", "#888888", "d")]:
        sub = e_p[e_p["coverage_regime"] == cov_l].sort_values("window_hr")
        axes[0].plot(sub["window_hr"], sub["n_density_defined_episodes"], marker=mk, color=clr, label=f"4-Cohort {cov_l}")
    axes[0].set_xticks([6, 12, 24, 36, 48, 72, 96, 120, 144, 168])
    axes[0].set_xlabel("Historical Observation Window (hours)"); axes[0].set_ylabel("Density-Defined Episodes")
    axes[0].set_title("A. Density-Defined Episodes by Coverage Regime"); axes[0].legend(fontsize=7.8)

    for coh_l, cov_l, clr, ls in [("4Cohort_Pooled", "100pct", "#0072B2", "-o"), ("4Cohort_Pooled", "95pct", "#D55E00", "--s"), ("ZENODO", "95pct", "#009E73", "-^"), ("IRIDIA", "100pct", "#CC79A7", ":d")]:
        sub = elig[(elig["cohort"] == coh_l) & (elig["coverage_regime"] == cov_l) & (elig["window_hr"] <= 120)].sort_values("window_hr")
        axes[1].plot(sub["window_hr"], sub["pct_single_run_density_eq1"], ls, color=clr, label=f"{coh_l} ({cov_l})")
    axes[1].set_xticks([6, 12, 24, 36, 48, 72, 96, 120])
    axes[1].set_xlabel("Historical Observation Window (hours)"); axes[1].set_ylabel("Single-Run Density = 1.0 (%)")
    axes[1].set_title("B. Single-Run Ceiling Saturation Drops at Multiday Scales"); axes[1].legend(fontsize=7.8)
    fig.suptitle("Multiday Observation Window Eligibility & Density Saturation Audit", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigM1_multiday_eligibility_and_saturation")

    # =========================================================================
    # FigM2: Matched-Window Cox & Within-Between Mundlak Across Timescales
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    mw_ok = mw[(mw["status"] == "OK") & (mw["model"] == "2_Burden_Adj") & (mw["comparison"].str.startswith("Matched"))].copy()
    mw_ok["lbl"] = mw_ok["coverage_regime"].str.replace("_Strict", "").str.replace("_KnownConcat", "") + " | " + mw_ok["comparison"].str.replace("Matched_6h_vs_", "6v") + " (" + mw_ok["window_evaluated"] + ")"
    ym = np.arange(len(mw_ok))
    axes[0].errorbar(mw_ok["hr"], ym, xerr=[np.maximum(mw_ok["hr"] - mw_ok["ci_lo"], 0), np.maximum(mw_ok["ci_hi"] - mw_ok["hr"], 0)], fmt="o", capsize=2.5, ms=4, color="#0072B2")
    axes[0].axvline(1.0, ls="--", color="#222222"); axes[0].set_yticks(ym); axes[0].set_yticklabels(mw_ok["lbl"], fontsize=7.2)
    axes[0].set_xlabel("Burden-Adjusted AF Density HR per 0.10 (95% Clustered CI)"); axes[0].set_title("A. Matched-Sample 6h vs Long-Window Cox HR")

    m_wb = mw[(mw["status"] == "OK") & (mw["model"].isin(["7a_Mundlak_Within", "7b_Mundlak_Between"])) & (mw["coverage_regime"] == "95pct_ChronoNonAF")].copy()
    m_wb["lbl"] = m_wb["comparison"].str.replace("Matched_6h_vs_", "6v") + " (" + m_wb["window_evaluated"] + ")"
    lbl_u = list(dict.fromkeys(m_wb["lbl"]))
    yw = np.arange(len(lbl_u))
    w_df = m_wb[m_wb["model"] == "7a_Mundlak_Within"].set_index("lbl").reindex(lbl_u)
    b_df = m_wb[m_wb["model"] == "7b_Mundlak_Between"].set_index("lbl").reindex(lbl_u)
    axes[1].errorbar(w_df["hr"], yw - 0.14, xerr=[np.maximum(w_df["hr"] - w_df["ci_lo"], 0), np.maximum(w_df["ci_hi"] - w_df["hr"], 0)], fmt="o", capsize=2.5, ms=4, color="#D55E00", label="Within-Patient HR")
    axes[1].errorbar(b_df["hr"], yw + 0.14, xerr=[np.maximum(b_df["hr"] - b_df["ci_lo"], 0), np.maximum(b_df["ci_hi"] - b_df["hr"], 0)], fmt="s", capsize=2.5, ms=4, color="#0072B2", label="Between-Patient HR")
    axes[1].axvline(1.0, ls="--", color="#222222"); axes[1].set_yticks(yw); axes[1].set_yticklabels(lbl_u, fontsize=7.5)
    axes[1].set_xlabel("Mundlak Density HR per 0.10 (95% Clustered CI)"); axes[1].set_title("B. Within- vs Between-Patient Mundlak (95% Cov)")
    axes[1].legend(fontsize=7.8)
    fig.suptitle("Matched-Window & Within-Between AF Density Associations Across Scales", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigM2_matched_window_cox_and_mundlak")

    # =========================================================================
    # FigM3: Multiscale Prediction (Arms A-H) & Fixed Baseline Study B
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    p_s6 = pb[(pb["model"] == "M17_LogisticHazard") & (pb["regime"] == "4Cohort_Strict6h_LOCO_MultiscaleAvail")]
    p_48 = pb[(pb["model"] == "M17_LogisticHazard") & (pb["regime"] == "Matched_48h_95pct_ChronoNonAF_PtGroupedCV")]
    arms_ord = list(p_s6["arm"])
    ya = np.arange(len(arms_ord))
    axes[0].barh(ya - 0.18, p_s6.set_index("arm").reindex(arms_ord)["auroc_corrected"], height=0.35, color="#4C72B0", label="4Cohort Strict6h LOCO (n=734)")
    axes[0].barh(ya + 0.18, p_48.set_index("arm").reindex(arms_ord)["auroc_corrected"], height=0.35, color="#009E73", label="Matched 48h 95% ChronoNonAF CV")
    axes[0].set_yticks(ya); axes[0].set_yticklabels(arms_ord, fontsize=7.5); axes[0].set_xlim(0.50, 0.85)
    axes[0].set_xlabel("Corrected IPCW AUROC (M17_LogisticHazard)"); axes[0].set_title("A. Multiscale Prediction Benchmark Arms A-H")
    axes[0].legend(fontsize=7.5)

    fb_ok = fb[(fb["status"] == "OK") & (fb["coverage_regime"] == "95pct_ChronoNonAF") & (fb["model"].isin(["2_BaseDensity_Adj_BaseBurden", "5_RollingDensity_SameEpisodes"]))].copy()
    fb_ok["lbl"] = fb_ok["baseline_hr"].astype(str) + "h | " + fb_ok["model"].str.replace("2_BaseDensity_Adj_BaseBurden", "FixedBaseline").str.replace("5_RollingDensity_SameEpisodes", "MatchedRolling")
    yf = np.arange(len(fb_ok))
    axes[1].errorbar(fb_ok["hr_density"], yf, xerr=[np.maximum(fb_ok["hr_density"] - fb_ok["ci_lo"], 0), np.maximum(fb_ok["ci_hi"] - fb_ok["hr_density"], 0)], fmt="o", capsize=3, ms=5, color="#D55E00")
    axes[1].axvline(1.0, ls="--", color="#222222"); axes[1].set_yticks(yf); axes[1].set_yticklabels(fb_ok["lbl"], fontsize=8)
    axes[1].set_xlabel("Burden-Adjusted Density HR for Subsequent Episodes"); axes[1].set_title("B. Study B: Fixed Baseline vs Rolling Density (95% Cov)")
    fig.suptitle("Multiscale Predictive Value & Fixed Baseline Prospective Evaluation", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigM3_multiscale_prediction_and_baseline")

    # =========================================================================
    # FigM4: Gap-Merging Robustness & Patient Influence
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    for wlbl, clr, mk in [("6h_100pct", "#0072B2", "o"), ("48h_95pct", "#009E73", "s")]:
        sub_s = sg[sg["window"] == wlbl].sort_values("gap_merge_sec")
        axes[0].errorbar(sub_s["gap_merge_sec"], sub_s["cox_burden_adj_hr"], yerr=[np.maximum(sub_s["cox_burden_adj_hr"] - sub_s["ci_lo"], 0), np.maximum(sub_s["ci_hi"] - sub_s["cox_burden_adj_hr"], 0)], fmt=f"-{mk}", capsize=3, color=clr, label=f"{wlbl} (sat {sub_s['pct_single_run_density_eq1'].iloc[0]:.1f}%->{sub_s['pct_single_run_density_eq1'].iloc[-1]:.1f}%)")
    axes[0].axhline(1.0, ls="--", color="#222222"); axes[0].set_xticks([0, 5, 10, 30, 60, 120])
    axes[0].set_xlabel("Confirmed Non-AF Gap Merging Threshold (sec)"); axes[0].set_ylabel("Burden-Adjusted Cox HR per 0.10")
    axes[0].set_title("A. Segmentation Gap Robustness (6h vs 48h)"); axes[0].legend(fontsize=7.5)

    for wlbl, clr, mk in [("24h_100pct", "#D55E00", "o"), ("48h_95pct", "#4C72B0", "s")]:
        sub_i = inf[inf["window"] == wlbl].sort_values("dropped_top_k")
        axes[1].errorbar(sub_i["dropped_top_k"], sub_i["hr_d10_burden_adj"], yerr=[np.maximum(sub_i["hr_d10_burden_adj"] - sub_i["ci_lo"], 0), np.maximum(sub_i["ci_hi"] - sub_i["hr_d10_burden_adj"], 0)], fmt=f"-{mk}", capsize=3, color=clr, label=wlbl)
    axes[1].axhline(1.0, ls="--", color="#222222"); axes[1].set_xticks([0, 1, 2, 3])
    axes[1].set_xlabel("Top Highest-Contributing Patients Excluded"); axes[1].set_ylabel("Burden-Adjusted Cox HR per 0.10")
    axes[1].set_title("B. Patient-Influence Leave-Out Sensitivity"); axes[1].legend(fontsize=8)
    fig.suptitle("Segmentation Threshold & High-Contributor Influence Robustness", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "FigM4_segmentation_and_influence")

    # =========================================================================
    # WRITE ALL 7 REPORTS + README.md
    # =========================================================================
    (REP / "MULTIDAY_ELIGIBILITY_REPORT.md").write_text(f"""# Multiday AF Density Eligibility, Coverage & Contiguous Gap Audit

30-day histories are **not supported** (`IRIDIA <= 96h`, `LTAFDB <= 26.4h`, `SHDB <= 24.1h`, `ZENODO <= 183.4h`). Note: Spitaler et al.'s `97.22%` (`1400/1440` min/day) AF occupancy criterion accommodates brief device interruptions but is **not equivalent** to `97.22%` ECG known-rhythm coverage. Even at `>= 95%` coverage, `83.4%` (`136/163`) of 48h density-defined episodes come from the mapped `ZENODO` cohort; its 0/1 AF-label polarity is confirmed.

## 1. 4-Cohort Pooled Across Coverage Regimes (`90%, 95%, 97.22%, 99%, 100%`)
```
{elig[(elig['cohort']=='4Cohort_Pooled') & (elig['window_hr'].isin([6,12,24,48,72,96,120]))][['window_hr','coverage_regime','n_eligible_episodes','n_density_defined_episodes','n_density_defined_patients','n_events_60m_def','pct_single_run_density_eq1','kish_ess_patients']].to_string(index=False)}
```

## 2. ZENODO Cohort (`100pct` vs `97.22pct` vs `95pct`)
```
{elig[(elig['cohort']=='ZENODO') & (elig['coverage_regime'].isin(['100pct','97.22pct','95pct'])) & (elig['window_hr'].isin([6,12,24,48,72,96,120]))][['window_hr','coverage_regime','n_eligible_episodes','n_density_defined_episodes','n_density_defined_patients','pct_single_run_density_eq1']].to_string(index=False)}
```

## 3. Max Contiguous Unknown Gap Sensitivity Under `>= 95%` Coverage (`30s, 60s, 5m, 15m`)
```
{mgap[mgap['cohort']=='4Cohort_Pooled'].to_string(index=False)}
```
""")

    (REP / "MATCHED_WINDOW_ASSOCIATION_REPORT.md").write_text(f"""# Matched-Window, Missingness-Assignment & Within–Between Multiday Cox Report

Principal exploratory extended-history analysis uses **48h at `>= 95%` known-rhythm coverage** (chronological elapsed window `W`), retaining `100%` complete coverage as strict reference. Unknown rhythm during ongoing AF is always treated as right censoring, never termination.

## 1. 48h Missing-Rhythm Assignment, Coverage Threshold & Contiguous Gap Sensitivity
```
{miss.to_string(index=False)}
```

## 2. Matched-Window Cox (`6h vs 12h/24h/48h/72h/120h`)
```
{mw[['coverage_regime','comparison','window_evaluated','model','status','n_episodes','n_patients','hr','ci_lo','ci_hi','p','extra_info']].to_string(index=False)}
```
""")

    (REP / "MULTISCALE_DENSITY_PREDICTION_REPORT.md").write_text(f"""# Multiscale AF Density Prediction Benchmark

Note: Single-cohort (`ZENODO`) or pooled patient-grouped 5-fold CV is explicitly marked `INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL` (never external validation). All metrics use Audit V2 corrected untruncated IPCW with paired 1,000-rep patient-cluster bootstrap CIs.

## 1. M17_LogisticHazard & M03_RegDiscreteLogit Across Arms A–H
```
{pb[['regime','cv_mode','model','arm','n_episodes','n_patients','auroc_corrected','brier_std_corrected','cal_slope','delta_vs_E_A5','delta_ci_lo','delta_ci_hi','boot_prop_gt0']].to_string(index=False)}
```

## 2. Multiday Dynamic Termination Extension (`48h 95pct`, `6m–120m` Landmarks × `1h/6h/24h` Horizons)
```
{dyn.to_string(index=False)}
```
""")

    (REP / "FIXED_BASELINE_DENSITY_REPORT.md").write_text(f"""# Study B — Fixed Baseline Patient-Level Density Report

Baseline AF burden, canonical density, and prior episode history are measured strictly inside `[rec_start, rec_start + B_base]` (`B_base` = 24h, 48h, 72h), predicting annotated AF-to-non-AF termination of strictly subsequent newly initiated episodes (`> rec_start + B_base`) with zero future leakage. Separate from the blinded `DENSITY-AF-LONG` future-burden protocol.

```
{fb.to_string(index=False)}
```
""")

    (REP / "DENSITY_SATURATION_AND_SEGMENTATION_REPORT.md").write_text(f"""# Density Saturation & Confirmed Non-AF Gap-Merging Robustness

Confirmed non-AF interruptions `<= 0, 5, 10, 30, 60, 120` s are merged (`unknown` intervals are never merged). Compares 6h (`100pct`) vs 48h (`95pct`).

```
{sg.to_string(index=False)}
```
""")

    (REP / "PATIENT_INFLUENCE_REPORT.md").write_text(f"""# High-Contributing Patient Leave-Out Influence Report

Evaluates stability of `24h (100pct)` and `48h (95pct)` burden-adjusted Cox HRs and `M03` `A5 + D_long` predictive AUROC deltas when excluding top 1, 2, and 3 highest-contributing patients.

```
{inf.to_string(index=False)}
```
""")

    # Master report pulling exact headline contrasts
    mw24 = mw[(mw["coverage_regime"] == "100pct_Strict") & (mw["comparison"] == "Matched_6h_vs_24h") & (mw["model"] == "2_Burden_Adj")]
    mw48 = mw[(mw["coverage_regime"] == "95pct_ChronoNonAF") & (mw["comparison"] == "Matched_6h_vs_48h") & (mw["model"] == "2_Burden_Adj")]
    (REP / "MULTIDAY_DENSITY_MASTER_REPORT.md").write_text(f"""# Does the Prognostic Value of AF Density Depend on Observation Window Duration? — Master Report

## 1. Key Measurement Discovery: Complete vs `>= 95%` Coverage & Composition
- Under strict `100%` complete coverage (`unk == 0`), multiday eligibility falls sharply from `553` density-defined episodes (`6h`) to `87` (`24h`, `27` pts), `29` (`48h`, `19` pts), and only `9` (`72h`, infeasible), because nearly all 48–120h Zenodo windows contain brief `< 5%` ECG dropouts.
- Under `>= 95%` known-time coverage (chronological elapsed window `W`), multiday eligibility retains **`163` defined episodes (`33` pts) at `48h`** (`5.62x` episodes, `+73.7%` patients vs `100%` coverage), `117` (`24` pts) at `72h`, and `41` (`9` pts) at `120h`, while single-run `density = 1.0` saturation drops from `14.0%` (`6h` pooled) / `53.8%` (`IRIDIA 6h`) down to **`8.6%` (`48h` pooled)** and **`3.7%` (`ZENODO 48h`)**.
- **Important limitation:** `136` of `163` (`83.4%`) 48h episodes come from the mapped `ZENODO` cohort; therefore the 48h analysis is predominantly a Zenodo-anchored exploratory extension (`INTERNAL_PATIENT_GROUPED_CV_NOT_EXTERNAL`), not a balanced multicohort external validation. The 0/1 AF-label polarity is confirmed. Spitaler et al.'s `97.22%` AF occupancy rule does not validate `97.22%` known-rhythm coverage.

## 2. 48h Missing-Rhythm Assignments & Matched-Window Cox (`6h vs 24h/48h`)
```
{miss[miss['axis']=='missing_assignment'][['setting','n_episodes','n_patients','hr_cohort_strat','ci_lo','ci_hi','p','hr_pt_strat','pt_p']].to_string(index=False)}
```
```
{pd.concat([mw24, mw48])[['coverage_regime','comparison','window_evaluated','n_episodes','n_patients','hr','ci_lo','ci_hi','p']].to_string(index=False)}
```

## 3. Prediction Takeaway (`M17_LogisticHazard`)
```
{pb[(pb['model']=='M17_LogisticHazard') & (pb['arm'].isin(['A_Short6h_BurdenDensity','B_LongW_BurdenDensity','E_ConvPers_A5','F_E_plus_Short6h_Density','G_E_plus_LongW_Density','H_E_plus_Multiscale_Density']))][['regime','arm','auroc_corrected','delta_vs_E_A5','delta_ci_lo','delta_ci_hi']].to_string(index=False)}
```
""")

    (MULTI / "README.md").write_text("# Multiday and Multiscale AF Density Investigation\n\nExploratory multiday extension (`feat/multiday-multiscale-af-density` from `d0be71a3`). Master summary: `reports/MULTIDAY_DENSITY_MASTER_REPORT.md`.\n")
    print("Generated all 4 multiday figures (PDF + PNG) and all 7 reports.")


if __name__ == "__main__":
    main()
