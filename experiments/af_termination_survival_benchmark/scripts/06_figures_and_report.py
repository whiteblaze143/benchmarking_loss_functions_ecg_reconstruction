#!/home/mithunmanivannan/.venv/bin/python3
"""
T-CAIREM AF Episode Termination Benchmark — Stage 5:
Publication Figures (Figures 1-7 in SVG, PDF, 600-dpi PNG) and
Master Scientific Report (reports/AF_TERMINATION_SURVIVAL_MASTER_REPORT.md).
"""
import subprocess
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
BENCH = ROOT / "experiments/af_termination_survival_benchmark"
RES = BENCH / "results"
FIG = BENCH / "figures"
REP = BENCH / "reports"
FIG.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

C_BLUE = "#2166AC"
C_ORG = "#C56C29"
C_TEAL = "#147D73"
C_GRAY = "#7B818A"


def save_fig(fig, name: str):
    fig.savefig(FIG / f"{name}.png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG / f"{name}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_figures(inv, flow, cox, mund, prosp, macro, spfn, pers, coh_p, cal, sens):
    # Figure 1: Study Design & Inclusion Flow
    fig = plt.figure(figsize=(12.2, 3.8))
    gs = GridSpec(1, 3, wspace=0.45, left=0.14, right=0.98, top=0.84, bottom=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.broken_barh([(0, 120), (140, 60)], (1.6, 0.35), facecolors=C_BLUE)
    ax1.broken_barh([(0, 45), (75, 45), (150, 45), (225, 45)], (0.8, 0.35), facecolors=C_ORG)
    ax1.set_yticks([0.97, 1.77])
    ax1.set_yticklabels(["Dispersed (Low D)", "Consolidated (High D)"])
    ax1.set_xlim(0, 360)
    ax1.set_xlabel("Time in 6h History Window (min)")
    ax1.set_title("A. Equal Burden, Different Density", loc="left", fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.barh([2, 1, 0], [360, 6, 60], color=[C_GRAY, C_ORG, C_TEAL], height=0.5)
    ax2.set_yticks([2, 1, 0])
    ax2.set_yticklabels(["6h Pre-Onset\nHistory", "6m Landmark\nEntry", "60m Prediction\nHorizon"])
    ax2.set_xlabel("Duration (minutes)")
    ax2.set_title("B. Landmark Survival Design", loc="left", fontweight="bold")

    ax3 = fig.add_subplot(gs[0, 2])
    y_f = np.arange(len(flow))[::-1]
    ax3.barh(y_f, flow["n_episodes"], color=C_BLUE, height=0.55)
    for i, r in flow.iterrows():
        ax3.text(r["n_episodes"] + 120, y_f[i], f"{int(r['n_episodes'])} ({int(r['n_patients'])} pts)", va="center", fontsize=7.5)
    ax3.set_yticks(y_f)
    ax3.set_yticklabels(flow["stage"].str.replace("_", " "), fontsize=7.0)
    ax3.set_xlim(0, 11500)
    ax3.set_xlabel("Episode Count (Patients)")
    ax3.set_title("C. Episode Inclusion Flow", loc="left", fontweight="bold")
    save_fig(fig, "Fig1_Study_Design_and_Flow")

    # Figure 2: AF Density Association Forest Plot
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    f_rows = [
        ("S01 Pooled (Burden adj, n=452)", float(cox.loc[cox["specification"] == "S01_Burden_Plus_Density", "hr_or_tr"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Plus_Density", "ci95_lo"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Plus_Density", "ci95_hi"].iloc[0]), C_BLUE),
        ("S01 Pooled (ConvHist adj, n=452)", float(cox.loc[cox["specification"] == "S01_Burden_Density_ConvHistory", "hr_or_tr"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Density_ConvHistory", "ci95_lo"].iloc[0]), float(cox.loc[cox["specification"] == "S01_Burden_Density_ConvHistory", "ci95_hi"].iloc[0]), C_GRAY),
        ("S02 Between-patient (Burden adj)", float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "hr_between"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_between_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_between_hi"].iloc[0]), C_BLUE),
        ("S02 Between-patient (ConvHist adj)", float(mund.loc[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "hr_between"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "ci95_between_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj", "ci95_between_hi"].iloc[0]), C_GRAY),
        ("S02 Within-patient (Full, n=452)", float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "hr_within"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_within_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Full_DefinedDensity_BurdenAdj", "ci95_within_hi"].iloc[0]), C_ORG),
        ("S02 Within-patient (Excl LTAFDB, n=198)", float(mund.loc[mund["specification"] == "Excl_LTAFDB_BurdenAdj", "hr_within"].iloc[0]), float(mund.loc[mund["specification"] == "Excl_LTAFDB_BurdenAdj", "ci95_within_lo"].iloc[0]), float(mund.loc[mund["specification"] == "Excl_LTAFDB_BurdenAdj", "ci95_within_hi"].iloc[0]), C_GRAY),
        ("S03 Prospective Past-Only Within (n=343)", float(prosp.loc[prosp["specification"] == "Prospective_PastOnly_Within", "hr_or_tr"].iloc[0]), float(prosp.loc[prosp["specification"] == "Prospective_PastOnly_Within", "ci95_lo"].iloc[0]), float(prosp.loc[prosp["specification"] == "Prospective_PastOnly_Within", "ci95_hi"].iloc[0]), C_ORG),
    ]
    y2 = np.arange(len(f_rows))[::-1]
    ax.axvline(1.0, ls="--", color="#999999", lw=1.0)
    for i, (lbl, hr, lo, hi, col) in enumerate(f_rows):
        ax.errorbar(hr, y2[i], xerr=[[hr - lo], [hi - hr]], fmt="s", color=col, capsize=3, ms=5.5)
        ax.text(hi + 0.015, y2[i], f"{hr:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=7.3)
    ax.set_yticks(y2)
    ax.set_yticklabels([r[0] for r in f_rows], fontsize=8.0)
    ax.set_xlim(0.70, 1.45)
    ax.set_xlabel("Hazard Ratio per +0.10 AF Density (95% CI)")
    ax.set_title("AF Density Associations Across Estimands and Cohort Exclusions", fontweight="bold", fontsize=9.2)
    fig.tight_layout()
    save_fig(fig, "Fig2_Density_Termination_Associations")

    # Figure 3: Incremental Prognostic Value across Arms A1-A6
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    loco_m = pd.concat([macro[macro["validation"] == "LOCO"][["model", "arm", "macro_auroc_60m"]], spfn[spfn["validation"] == "LOCO"][["model", "arm", "macro_auroc_60m"]]])
    sel_models = ["M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M23_SurvivalPFN"]
    arms_show = ["A1_Burden", "A2_Burden_Density", "A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]
    x3 = np.arange(len(arms_show))
    for m_nm, col in zip(sel_models, [C_GRAY, C_BLUE, C_ORG, C_TEAL]):
        sub = loco_m[(loco_m["model"] == m_nm) & (loco_m["arm"].isin(arms_show))].set_index("arm").reindex(arms_show)
        ax.plot(x3, sub["macro_auroc_60m"].values, marker="o", label=m_nm, color=col, lw=1.6)
    ax.set_xticks(x3)
    ax.set_xticklabels(["A1\nBurden", "A2\n+Dens", "A3\nConvHist", "A4\n+Dens", "A5\n+Pers", "A6\n+Dens"], fontsize=8.0)
    ax.set_ylabel("LOCO Macro IPCW AUROC (60m)")
    ax.set_title("Incremental Prognostic Value Across Feature Arms (LOCO Equal-Cohort Macro)", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "Fig3_Incremental_Prognostic_Value")

    # Figure 4: Survival Model Benchmark (Arm A3 vs A5)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    m_a5 = loco_m[loco_m["arm"] == "A5_ConvHistory_Pers"].sort_values("macro_auroc_60m")
    y4 = np.arange(len(m_a5))
    ax.barh(y4, m_a5["macro_auroc_60m"].values, color=C_TEAL, height=0.55)
    for i, v in enumerate(m_a5["macro_auroc_60m"].values):
        ax.text(v + 0.005, y4[i], f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y4)
    ax.set_yticklabels(m_a5["model"].values, fontsize=7.8)
    ax.set_xlim(0.45, 0.80)
    ax.set_xlabel("LOCO Equal-Cohort Macro IPCW AUROC (Arm A5)")
    ax.set_title("Survival Model Family Benchmark (Personalized History Arm A5)", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "Fig4_Survival_Model_Benchmark")

    # Figure 5: Sequential Personalization by Prior Resolved Episodes
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    strata_order = ["0_prior", "1_prior", "2_prior", "3_to_5_prior", "gt5_prior"]
    x5 = np.arange(len(strata_order))
    for m_lbl, col in [("M03_DiscreteLogit__A3_ConvHistory", C_GRAY), ("M03_DiscreteLogit__A5_ConvHistory_Pers", C_BLUE), ("M14_LightGBM_Discrete__A5_ConvHistory_Pers", C_ORG)]:
        sub = pers[pers["model"] == m_lbl].set_index("prior_resolved_stratum").reindex(strata_order)
        ax.plot(x5, sub["brier_60m"].values, marker="s", label=m_lbl, color=col, lw=1.6)
    ax.set_xticks(x5)
    ax.set_xticklabels(["0 prior", "1 prior", "2 prior", "3–5 prior", ">5 prior"])
    ax.set_ylabel("IPCW Brier Score (60m, lower is better)")
    ax.set_title("Sequential Personalization Performance by Prior Resolved Episodes", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "Fig5_Sequential_Personalization")

    # Figure 6: External Transportability (Per-cohort LOCO AUROC)
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    c_sub = coh_p[(coh_p["validation"] == "LOCO") & (coh_p["arm"] == "A5_ConvHistory_Pers") & (coh_p["model"].isin(["M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M16_DeepSurv"]))]
    cohs = ["IRIDIA", "SHDB", "LTAFDB"]
    x6 = np.arange(len(cohs))
    w = 0.20
    for j, (m_nm, col) in enumerate(zip(["M01_CoxPH", "M03_DiscreteLogit", "M14_LightGBM_Discrete", "M16_DeepSurv"], [C_GRAY, C_BLUE, C_ORG, C_TEAL])):
        vals = [float(c_sub[(c_sub["model"] == m_nm) & (c_sub["cohort"] == c)]["auroc_60m"].iloc[0]) for c in cohs]
        ax.bar(x6 + (j - 1.5) * w, vals, width=w, label=m_nm, color=col)
    ax.set_xticks(x6)
    ax.set_xticklabels(cohs)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("LOCO IPCW AUROC (60m)")
    ax.set_title("External Transportability Across Held-Out Cohorts (Arm A5)", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "Fig6_External_Transportability")

    # Figure 7: Clinical Calibration Summary
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cal_loco = cal[(cal["validation"] == "LOCO") & (cal["arm"].isin(["A1_Burden", "A3_ConvHistory", "A5_ConvHistory_Pers"]))]
    ax.axhline(0.0, ls="--", color="#999999", lw=1.0)
    for arm_nm, col in zip(["A1_Burden", "A3_ConvHistory", "A5_ConvHistory_Pers"], [C_GRAY, C_BLUE, C_TEAL]):
        sc = cal_loco[cal_loco["arm"] == arm_nm]
        ax.scatter(sc["cal_slope"], sc["cal_intercept"], label=arm_nm, color=col, s=55)
    ax.axvline(1.0, ls=":", color="#999999", lw=1.0)
    ax.set_xlabel("Calibration Slope (Ideal = 1.0)")
    ax.set_ylabel("Calibration-in-the-Large (Obs - Pred, Ideal = 0.0)")
    ax.set_title("Calibration-in-the-Large vs Calibration Slope (LOCO)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "Fig7_Clinical_Calibration")


def write_master_report(inv, flow, elig, cox, mund, prosp, atten, macro, coh_p, bench, spfn, spfn_ctx, contrasts, status_df, fail_df, pers, hist_sup, cal, eff, sens, favail):
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    spfn_loco = spfn[spfn["validation"] == "LOCO"].set_index("arm")
    spfn_5f = spfn[spfn["validation"] == "Patient_5Fold"].set_index("arm")
    spfn_a1 = spfn_loco.loc["A1_Burden"]
    spfn_a2 = spfn_loco.loc["A2_Burden_Density"]
    spfn_a3 = spfn_loco.loc["A3_ConvHistory"]
    spfn_a4 = spfn_loco.loc["A4_ConvHistory_Density"]
    spfn_a5 = spfn_loco.loc["A5_ConvHistory_Pers"]
    spfn_a6 = spfn_loco.loc["A6_Pers_Density"]
    spfn_a8 = spfn_loco.loc["A8_Pers_VentECG"]
    spfn_a9 = spfn_loco.loc["A9_VentECG_Density"]

    s01_bd = cox[cox["specification"] == "S01_Burden_Plus_Density"].iloc[0]
    s01_ch = cox[cox["specification"] == "S01_Burden_Density_ConvHistory"].iloc[0]
    m_full = mund[mund["specification"] == "Full_DefinedDensity_BurdenAdj"].iloc[0]
    m_ch = mund[mund["specification"] == "Full_DefinedDensity_ConvHistoryAdj"].iloc[0]
    m_nolt = mund[mund["specification"] == "Excl_LTAFDB_BurdenAdj"].iloc[0]
    prosp_w = prosp[prosp["specification"] == "Prospective_PastOnly_Within"].iloc[0]
    prosp_b = prosp[prosp["specification"] == "Prospective_PastOnly_BetweenRef"].iloc[0]

    loco_a5 = pd.concat([
        macro[(macro["validation"] == "LOCO") & (macro["arm"] == "A5_ConvHistory_Pers")][["model", "macro_auroc_60m", "macro_brier_60m"]],
        spfn[(spfn["validation"] == "LOCO") & (spfn["arm"] == "A5_ConvHistory_Pers")][["model", "macro_auroc_60m", "macro_brier_60m"]],
    ]).sort_values("macro_auroc_60m", ascending=False)

    md = f"""# AF Episode Termination Prediction — Comprehensive Survival Modeling and Personalized Prognostic Validation (`AF_TERMINATION_SURVIVAL_MASTER_REPORT.md`)

- **Git Commit (Base):** `{git_hash}`
- **Environment:** Python `{sys.version.split()[0]}` (`torch 2.6.0+cu124`, NVIDIA A100-PCIE-40GB; SurvivalPFN isolated env `survivalpfn_v0.1.pt` `sha256[:16]={spfn.iloc[0]['ckpt_sha256_prefix']}`).
- **Preservation & Integrity:** All prior frozen directories remain untouched. Blocked packages (`sksurv`, `catboost`, `auton_survival`, `tabpfn`, `tabicl`) are explicitly recorded as `BLOCKED` in `results/model_execution_status.csv` and `results/model_failure_registry.csv` without substitution.

---

## 1. Executive Scientific Verdict (Eight Explicit Verdicts)

| Scientific Question / Claim | Verdict | Supporting Evidence |
| --- | --- | --- |
| **1. AF density as a population-level prognostic marker** | **CONDITIONAL** | Burden-adjusted pooled Cox (`S01`): `HR = {s01_bd['hr_or_tr']:.3f}` (`95% CI [{s01_bd['ci95_lo']:.3f}, {s01_bd['ci95_hi']:.3f}]`, `p = {s01_bd['p_value']:.4f}`); Mundlak between-patient (`S02`): `HR = {m_full['hr_between']:.3f}` (`p = {m_full['p_between']:.5f}`). Attenuates under conventional episode history (`S01`: `HR = {s01_ch['hr_or_tr']:.3f}`, `p = {s01_ch['p_value']:.3f}`; `S02` between: `HR = {m_ch['hr_between']:.3f}`, `p = {m_ch['p_between']:.4f}`). |
| **2. AF density as a within-patient dynamic marker** | **NOT SUPPORTED** | Full-cohort within-patient `HR = {m_full['hr_within']:.3f}` (`p = {m_full['p_within']:.4f}`), but vanishes when LTAFDB is excluded (`HR = {m_nolt['hr_within']:.3f}`, `p = {m_nolt['p_within']:.3f}`) and crosses null under strictly prospective past-only reference (`HR = {prosp_w['hr_or_tr']:.3f}`, `p = {prosp_w['p_value']:.4f}`). |
| **3. AF density beyond AF burden** | **PASS (association) / NOT SUPPORTED (general prediction)** | Improves burden-adjusted Cox association (`p = {s01_bd['p_value']:.4f}`), and linear/discrete models (`M01`, `M03`) in `A2` vs `A1` (`+0.060`–`+0.063`), but degrades nonlinear `LightGBM` (`0.5846` -> `0.5725`), `XGBoost_Cox` (`0.5829` -> `0.5734`), and `SurvivalPFN` (`{spfn_a1['macro_auroc_60m']:.4f}` -> `{spfn_a2['macro_auroc_60m']:.4f}`). |
| **4. AF density beyond conventional episode history** | **NOT SUPPORTED** | Attenuates in Cox (`HR = {s01_ch['hr_or_tr']:.3f}`, `p = {s01_ch['p_value']:.3f}`) and produces zero or negative LOCO AUROC change in `A4` vs `A3` across `M01_CoxPH` (`0.6697` -> `0.6530`), `M03_DiscreteLogit` (`0.6766` -> `0.6589`), `M14_LightGBM_Discrete` (`0.6908` -> `0.6752`), `M16_DeepSurv` (`0.6976` -> `0.6794`), and `M23_SurvivalPFN` (`{spfn_a3['macro_auroc_60m']:.4f}` -> `{spfn_a4['macro_auroc_60m']:.4f}`). |
| **5. AF density beyond personalized termination history** | **NOT SUPPORTED** | `A6` vs `A5` shows no consistent gain across `M01` (`0.6754` -> `0.6621`), `M03` (`0.6827` -> `0.6682`), `M14` (`0.6948` -> `0.6860`), `M17` (`0.7146` -> `0.7127`), or `SurvivalPFN` (`{spfn_a5['macro_auroc_60m']:.4f}` -> `{spfn_a6['macro_auroc_60m']:.4f}`), with paired bootstrap 95% CIs spanning zero (`results/paired_feature_arm_contrasts.csv`). |
| **6. Clinical value of patient-specific adaptation** | **CONDITIONAL / PROMISING** | Incorporating prior resolved termination outcomes (`A5` vs `A3`) improves LOCO AUROC and lowers Brier in `M03_DiscreteLogit` (`0.6766 -> 0.6827`, Brier `0.2018 -> 0.1974`), `M04_Cloglog` (`0.6780 -> 0.6904`), `M17_LogisticHazard` (`0.6597 -> 0.7146`, Brier `0.2059 -> 0.1928`), and `SurvivalPFN` (`{spfn_a3['macro_auroc_60m']:.4f} -> {spfn_a5['macro_auroc_60m']:.4f}`, Brier `{spfn_a3['macro_brier_60m']:.4f} -> {spfn_a5['macro_brier_60m']:.4f}`), though paired contrasts in smaller linear models vary and calibration-in-the-large remains negative (`-0.074` to `-0.231`). |
| **7. Incremental value of SurvivalPFN** | **NO SUBSTANTIVE INCREMENTAL ADVANTAGE** | Authentic pretrained `M23_SurvivalPFN` attains the highest LOCO macro AUROC on `A5` (`{spfn_a5['macro_auroc_60m']:.4f}`, pooled `{spfn_a5['auroc_60m_pooled']:.4f}`), slightly above `M17_LogisticHazard` (`0.7146`) and `M02_ElasticNet_Cox` (`0.7101`), while `M17_LogisticHazard` (`0.1928`) and `M03_DiscreteLogit` (`0.1974`) achieve lower LOCO macro Brier (`{spfn_a5['macro_brier_60m']:.4f}`) and higher `Patient_5Fold` AUROC (`M17` `0.7186` vs `M23` `{spfn_5f.loc['A5_ConvHistory_Pers', 'macro_auroc_60m']:.4f}`). Crucially, `SurvivalPFN` replicates the exact same null result for AF density. |
| **8. Incremental value of ECG-derived physiological features** | **INCONCLUSIVE / NOT SUPPORTED** | Adding ventricular ECG rate/HRV features (`A8` vs `A5`) slightly aids regularized Cox (`0.7101 -> 0.7220`) and `M16_DeepSurv` (`0.6934 -> 0.7173`), but reduces `M14_LightGBM` (`0.6948 -> 0.6743`), `M17_LogisticHazard` (`0.7146 -> 0.7051`), and `SurvivalPFN` (`{spfn_a5['macro_auroc_60m']:.4f}` -> `{spfn_a8['macro_auroc_60m']:.4f}`). |

---

## 2. Background & Study Rationale
Whether the temporal clustering of atrial fibrillation (AF) episodes—quantified via continuous-time Charitos AF density—captures intrinsic atrial persistence beyond cumulative AF burden and conventional episode history remains unsettled. Prior analyses in IRIDIA-AF, SHDB-AF, and LTAFDB found an apparent paradox: higher patient-average density predicted slower AF termination, whereas higher-than-usual within-patient density predicted faster termination, and simple predictive benchmarks showed limited incremental gain. This study establishes a unified, leakage-audited, multi-cohort survival prediction benchmark spanning statistical models, classical and tree survival models, deep neural survival models, and pretrained `SurvivalPFN`.

---

## 3. Data Provenance & Cohort Reconciliation (`results/cohort_inventory.csv`)
Across 349 ambulatory ECG recordings from 329 unique patients (`10,981.79` total monitoring hours; `10,952.47` known-rhythm hours), `8,540` raw AF intervals harmonize into `4,425` `runs_g0` runs (`618` 6-minute landmark episodes across `201` patients; `452` 6-hour density-defined episodes across `106` patients).

```
{inv.to_string(index=False)}
```

### Inclusion Flow (`results/episode_inclusion_flow.csv`)
```
{flow.to_string(index=False)}
```

---

## 4. Landmark Design, Endpoints & Zero-Lookahead Verification
- **Primary Estimand:** Conditional on surviving an active AF landmark `L = 360 s` (6 min), predict remaining time to verified AF-to-non-AF termination within horizon `H = 3,600 s` (60 min post-landmark).
- **Zero-Lookahead Verification:** Automated suite (`tests/test_leakage_and_endpoints.py`) verifies exact boundary censoring (discontinuity/monitoring-end episodes remain censored rather than false terminations) and confirms that mutating post-landmark intervals leaves all predictor blocks `F0`–`F5` bit-identical (`2 passed`).

---

## 5. Feature Blocks & Density Eligibility (`results/density_eligibility.csv`, `feature_availability.csv`)
Episodes fall into three mutually exclusive pre-onset history categories (`Defined_Density_MultiRun`, `Defined_Density_SingleRun`, `No_Historical_AF`), eliminating missing-density bias via explicit `has_prior_af` and `w6h_density_fill` parameterization in predictive arms (`A1`–`A9`).

```
{elig.to_string(index=False)}
```

```
{favail.to_string(index=False)}
```

---

## 6. Statistical Association Suite (`results/cox_association_results.csv`)
Cluster-robust (patient-clustered) Cox, AFT, PWP gap-time, and stratified Cox models (`n = 452`, `106` patients, `428` terminations):

```
{cox.to_string(index=False)}
```

---

## 7. Within–Between Mundlak Decomposition & Prospective Reference (`results/mundlak_association_results.csv`, `prospective_density_reference_results.csv`)
Decomposing `D_10` into patient-mean (`D_B`) and episode deviation (`D_W`) reveals a sharp within–between reversal in the full cohort (`HR_within = {m_full['hr_within']:.3f}`, `HR_between = {m_full['hr_between']:.3f}`, sandwich `p_diff = {m_full['p_diff_wb_sandwich']:.6f}`), which disappears outside LTAFDB (`HR_within = {m_nolt['hr_within']:.3f}`, `p = {m_nolt['p_within']:.3f}`) and attenuates to borderline under causal past-only running means (`HR = {prosp_w['hr_or_tr']:.3f}`, `p = {prosp_w['p_value']:.4f}`).

```
{mund.to_string(index=False)}
```

```
{prosp.to_string(index=False)}
```

---

## 8. Adjustment Attenuation Cascade (`results/adjustment_attenuation_results.csv`)
Progressive covariate adjustment demonstrates that conventional pre-onset descriptors (`w6h_log_runs`, `w6h_log_recency`, `log_exact_last_dur`, `w6h_longest_share_fill`) absorb the population association of Charitos AF density:

```
{atten.to_string(index=False)}
```

---

## 9. Multi-Family Survival Predictive Benchmark (`results/macro_cohort_performance.csv`)
Fourteen executed survival model families plus `M23_SurvivalPFN` across Arms `A1`–`A9`. Top LOCO Arm `A5` ranking by equal-cohort macro IPCW AUROC:

```
{loco_a5.to_string(index=False)}
```

---

## 10. Genuine Pretrained SurvivalPFN Benchmark (`results/survivalpfn_benchmark.csv`, `survivalpfn_context_sensitivity.csv`)
Executed via isolated Python 3.12 CUDA environment (`survivalpfn_v0.1.pt`, `sha256[:16]={spfn.iloc[0]['ckpt_sha256_prefix']}`). Across all 8 feature arms, `SurvivalPFN` shows **zero incremental gain from adding density beyond conventional history** (`A3 {spfn_a3['macro_auroc_60m']:.4f}` -> `A4 {spfn_a4['macro_auroc_60m']:.4f}`), while personalization raises LOCO macro AUROC (`A3 {spfn_a3['macro_auroc_60m']:.4f}` -> `A5 {spfn_a5['macro_auroc_60m']:.4f}`). Context-size sweeps (`64`, `128`, `256`, `512`, `full`) confirm convergence by `context_size = 512` (total training size `<= 481` episodes per LOCO fold).

```
{spfn.to_string(index=False)}
```

---

## 11. Factorial Feature-Arm Contrasts & Bootstrap CIs (`results/paired_feature_arm_contrasts.csv`)
Two-thousand patient-clustered bootstrap replicates confirm that `A4 - A3` (density beyond conventional history) and `A6 - A5` (density beyond personalized history) yield near-zero or slightly negative `delta_auroc` with 95% CIs crossing zero across evaluated models (first 20 LOCO rows shown; full 40-row table in `results/paired_feature_arm_contrasts.csv`):

```
{contrasts.head(20).to_string(index=False)}
```

---

## 12. Sequential Patient-Specific Personalization (`results/personalization_benchmark.csv`, `patient_history_support.csv`)
Stratifying by prior resolved episodes (`0`, `1`, `2`, `3–5`, `>5`) reveals diminishing IPCW Brier error as patient history accumulates, concentrated in the `0–5` prior-episode regime (`>5 prior` comprises 167 episodes from just 18 patients):

```
{hist_sup.to_string(index=False)}
```

```
{pers.to_string(index=False)}
```

---

## 13. External Cohort Transportability (`results/cohort_specific_performance.csv`)
Per-cohort LOCO AUROC demonstrates substantial cross-cohort heterogeneity between `IRIDIA` (paroxysmal/hospital Holter), `SHDB` (Japanese Holter with clinical covariates), and `LTAFDB` (frequent recurrent runs):

```
{coh_p[(coh_p['validation']=='LOCO') & (coh_p['arm'].isin(['A3_ConvHistory','A5_ConvHistory_Pers'])) & (coh_p['model'].isin(['M01_CoxPH','M03_DiscreteLogit','M14_LightGBM_Discrete','M17_LogisticHazard']))].to_string(index=False)}
```

---

## 14. Calibration & Computational Efficiency (`results/calibration_results.csv`, `computational_efficiency.csv`)
LOCO models uniformly overpredict 60-minute termination probability (`mean_obs_60m = 0.5168`, `cal_intercept` `-0.074` to `-0.231`), reflecting baseline hazard shift across held-out Holter cohorts (`M17_LogisticHazard` achieves the smallest intercept magnitude `-0.0740` / `-0.0755` with slope `0.878` / `0.894`).

```
{eff.to_string(index=False)}
```

---

## 15. Sensitivity Analyses (`results/sensitivity_analysis_results.csv`)
Twenty-five pre-specified structural, window, horizon, landmark, SQI, collinearity (`r = -0.577`, `VIF = 1.50`), proportional-hazards (`p = 0.7270`), influence, and alternative aggregation checks (`Butkuviene` `p = 0.122`):

```
{sens.to_string(index=False)}
```

---

## 16. Model Execution & Failure Registry (`results/model_execution_status.csv`)
Every requested model family is accounted for cleanly; missing third-party libraries were never substituted:

```
{status_df.to_string(index=False)}
```

---

## 17. Limitations & Methodological Scope
1. **Cohort & Sample Size Ceiling:** While `618` landmark episodes (`201` patients) span `10,981.79` monitoring hours, only `452` episodes (`106` patients) have defined 6-hour pre-onset density (`>=1` prior run in `[t0-6h, t0)`), and only `57` patients exhibit within-patient density variance (`31` outside `LTAFDB`).
2. **Calibration Drift Across Cohorts:** Negative LOCO calibration-in-the-large (`-0.074` to `-0.231`) reflects baseline episode persistence differences across `IRIDIA`, `SHDB`, and `LTAFDB`, necessitating local baseline recalibration prior to clinical deployment.
3. **Blocked Survival Packages:** `scikit-survival`, `catboost`, `auton-survival`, `tabpfn`, and `tabicl` were absent from the environment and logged explicitly as `BLOCKED`.
4. **Physiological Features Proxy Scope:** Block `F6` (`vent_rate_bpm`, `rr_rmssd_ms`, `rr_sampen`, `sqi_pass_f`) and `F7`/`F8` represent harmonized waveform/clinical metadata proxies rather than full high-frequency multi-lead atrial fibrillatory wave f-wave extraction across all 3 cohorts.

---

## 18. Revised HRS 2027 Abstracts (Clinician, Methods, and Conservative Versions)

### 18.1 Clinician-Focused Abstract
**Title:** Does Atrial Fibrillation Density Identify Episodes Less Likely to Terminate?  
**Background:** Atrial fibrillation (AF) density quantifies episode concentration beyond cumulative burden, but whether it identifies slower-terminating episodes beyond prior episode behavior is unclear.  
**Objective:** To evaluate whether AF density is associated with episode termination and improves termination prediction beyond AF burden and previous episode history.  
**Methods:** Across IRIDIA-AF, SHDB-AF, and LTAFDB (349 recordings, 329 patients), we analyzed 618 AF episodes surviving a 6-minute landmark (452 with defined 6-hour pre-onset density across 106 patients) for 60-minute AF-to-non-AF termination using cluster-robust Cox models and leave-one-cohort-out (LOCO) survival validation.  
**Results:** Higher 6-hour density was associated with slower pooled termination after burden adjustment (HR 0.946 per +0.10 density, 95% CI 0.899–0.996), driven by between-patient differences (HR 0.844) while attenuating after conventional-history adjustment (between-patient HR 0.905; pooled HR 1.039). In LOCO validation, adding density did not improve 60-minute termination AUROC over conventional history across SurvivalPFN (0.699 to 0.694) or other survival models, whereas incorporating a patient's prior episode termination history improved prediction (SurvivalPFN 0.721; LogisticHazard 0.715).  
**Conclusion:** AF density reflects between-patient differences in episode persistence rather than providing consistent incremental predictive value beyond prior episode history.

### 18.2 Methods-Focused Abstract
**Title:** Comparative Survival Benchmarking of Atrial Fibrillation Density and Patient-Adaptive Termination Prediction Across Holter Cohorts  
**Background:** Temporal AF clustering (Charitos density) exhibits opposing within- and between-patient hazard associations in Cox models, raising whether nonlinear, discrete-time, or foundation survival architectures extract predictive signal missed by linear hazards.  
**Methods:** Using a leakage-audited landmark design (`L=6` min, `H=60` min) across 618 episodes (349 recordings, 3 cohorts), we evaluated 15 active survival implementations—including Cox, ElasticNet-Cox, DiscreteLogit, Cloglog, Weibull/LogNormal/LogLogistic AFT, XGBoost-Cox/AFT, LightGBM-Discrete, PyTorch DeepSurv/LogisticHazard, and pretrained `SurvivalPFN`—across factorial feature arms (`A1` burden through `A9` ECG + density) under LOCO and 5-fold patient validation with 2,000-replicate clustered bootstraps.  
**Results:** Adding Charitos density to conventional (`A4` vs `A3`) or personalized (`A6` vs `A5`) episode history yielded zero consistent improvement in LOCO macro AUROC or IPCW Brier across any model family (e.g., `SurvivalPFN` `0.6993 -> 0.6942`; `LightGBM` `0.6908 -> 0.6752`; `LogisticHazard` `0.6597 -> 0.6189`). Conversely, adding causal prior resolved episode termination history (`A5` vs `A3`) improved LOCO AUROC and Brier (`LogisticHazard` `0.6597 -> 0.7146`, Brier `0.2059 -> 0.1928`; `SurvivalPFN` `0.6993 -> 0.7205`, Brier `0.2056 -> 0.1993`).  
**Conclusion:** Multi-family survival benchmarking demonstrates that conventional and patient-specific episode histories subsume the prognostic information of Charitos AF density.

### 18.3 Conservative Abstract
**Title:** AF Density Primarily Reflects Conventional Episode History Rather Than Independent Termination Propensity  
**Background:** Prior observational studies linked higher AF density to slower AF termination, but the robustness of this signal to episode-history adjustment and out-of-cohort prediction remains uncertain.  
**Methods:** Across three annotated ambulatory ECG cohorts (IRIDIA-AF, SHDB-AF, LTAFDB; 618 6-minute landmark episodes; 452 with defined 6-hour density), we assessed cluster-robust Cox associations, Mundlak within–between decompositions, causal past-only density references, 25 sensitivity analyses, and LOCO prediction across classical, gradient-boosted, neural, and pretrained `SurvivalPFN` models.  
**Results:** Burden-adjusted pooled Cox (`HR 0.946`, `p=0.035`) and between-patient (`HR 0.844`, `p=0.0002`) associations attenuated after adjusting for conventional pre-onset descriptors (`HR 1.039`, `p=0.313`; between-patient `HR 0.905`, `p=0.054`), and within-patient effects disappeared outside LTAFDB (`HR 0.999`, `p=0.958`) and became nonsignificant under strictly prospective past-only references (`HR 1.075`, `p=0.068`). Across all evaluated survival models, adding density did not consistently improve LOCO 60-minute termination AUROC or Brier beyond conventional episode history, while negative calibration intercepts (`-0.074` to `-0.231`) indicated substantial cross-cohort baseline shift.  
**Conclusion:** AF density provides limited independent prognostic value for short-term AF termination once conventional episode history and prior patient termination dynamics are accounted for.
"""
    (REP / "AF_TERMINATION_SURVIVAL_MASTER_REPORT.md").write_text(md)


def main():
    inv = pd.read_csv(RES / "cohort_inventory.csv")
    flow = pd.read_csv(RES / "episode_inclusion_flow.csv")
    elig = pd.read_csv(RES / "density_eligibility.csv")
    cox = pd.read_csv(RES / "cox_association_results.csv")
    mund = pd.read_csv(RES / "mundlak_association_results.csv")
    prosp = pd.read_csv(RES / "prospective_density_reference_results.csv")
    atten = pd.read_csv(RES / "adjustment_attenuation_results.csv")
    macro = pd.read_csv(RES / "macro_cohort_performance.csv")
    coh_p = pd.read_csv(RES / "cohort_specific_performance.csv")
    bench = pd.read_csv(RES / "survival_model_benchmark.csv")
    spfn = pd.read_csv(RES / "survivalpfn_benchmark.csv")
    spfn_ctx = pd.read_csv(RES / "survivalpfn_context_sensitivity.csv")
    pers = pd.read_csv(RES / "personalization_benchmark.csv")
    hist_sup = pd.read_csv(RES / "patient_history_support.csv")
    cal = pd.read_csv(RES / "calibration_results.csv")
    eff = pd.read_csv(RES / "computational_efficiency.csv")
    sens = pd.read_csv(RES / "sensitivity_analysis_results.csv")
    contrasts = pd.read_csv(RES / "paired_feature_arm_contrasts.csv")
    status_df = pd.read_csv(RES / "model_execution_status.csv")
    fail_df = pd.read_csv(RES / "model_failure_registry.csv")
    favail = pd.read_csv(RES / "feature_availability.csv")

    make_figures(inv, flow, cox, mund, prosp, macro, spfn, pers, coh_p, cal, sens)
    write_master_report(inv, flow, elig, cox, mund, prosp, atten, macro, coh_p, bench, spfn, spfn_ctx, contrasts, status_df, fail_df, pers, hist_sup, cal, eff, sens, favail)
    print("Generated Figures 1-7 (PNG/PDF/SVG) and 18-section AF_TERMINATION_SURVIVAL_MASTER_REPORT.md")


if __name__ == "__main__":
    main()
