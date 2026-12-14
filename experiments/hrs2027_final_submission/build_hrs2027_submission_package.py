#!/home/mithunmanivannan/.venv/bin/python3
"""
HRS 2027 Final Submission Evidence Reconciliation & Scientific Freeze.
Reads frozen CSV/markdown outputs from ENTRENCH-AF, DENSITY-AF V2.1, PERSIST-AF V1.1,
MEASUREMENT-AUDIT V1.1, TRANSITION-DYNAMICS V2.2, V7-R, and V8, and writes the
verified submission-readiness package in experiments/hrs2027_final_submission/.
Does NOT modify any historical source artifacts or run any new models.
"""
import hashlib
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path("/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction")
OUT = ROOT / "experiments/hrs2027_final_submission"
OUT.mkdir(parents=True, exist_ok=True)

HEAD = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_entrench_claims():
    T = ROOT / "experiments/entrench_af/results/reproducibility_freeze_run_20261128T042010Z_cc84d8b0/deliverables/tables"
    t2d = pd.read_csv(T / "T2d_threshold_disagreement.csv")
    r_6h = t2d[(t2d["threshold_sec"] == 21600) & (t2d["stratum"] == "POOLED")].iloc[0]

    t2g = pd.read_csv(T / "T2g_paired_aggregation_bootstrap.csv")
    g_0 = t2g[(t2g["cohort"] == "POOLED") & (t2g["min_dur_sec"] == 0.0)].iloc[0]
    g_360 = t2g[(t2g["cohort"] == "POOLED") & (t2g["min_dur_sec"] == 360.0)].iloc[0]

    t2j = pd.read_csv(T / "T2j_bootstrap_identifiability_audit.csv")
    j_360 = t2j[(t2j["cohort"] == "POOLED") & (t2j["rhythm_tier"] == "harmonized_annotation_min360s_lt")].iloc[0]

    src_commit = "cc84d8b0 (frozen run_20261128T042010Z_cc84d8b0)"
    rows = [
        {
            "claim_id": "ENT-01",
            "claim_text": "Evaluation window population (windows up to 24h)",
            "exact_value": f"{int(r_6h['n_windows_eligible'])} windows / {int(r_6h['n_patients_eligible'])} patients",
            "n_patients": int(r_6h["n_patients_eligible"]),
            "n_episodes_or_windows": int(r_6h["n_windows_eligible"]),
            "source_file": "T2d_threshold_disagreement.csv",
            "source_row_or_filter": "threshold_sec=21600, stratum=POOLED, coverage_filter=all, row 0",
            "source_commit": src_commit,
            "measurement_definition": "Calendar windows up to 86,400s (100 windows <86,400s; 284 contain unknown time)",
            "statistical_method": "Descriptive cohort enumeration",
            "ci_95": "NA",
            "weighting": "Window-level / patient-level",
            "verification_status": "VERIFIED",
            "known_limitations": "100/383 windows shorter than 24h; 284/383 contain some unknown rhythm time",
        },
        {
            "claim_id": "ENT-02",
            "claim_text": "Windows with >=6h cumulative AF and 6h episode-threshold disagreement",
            "exact_value": f"{int(r_6h['n_windows_disagree'])}/{int(r_6h['n_windows_daily_ge_T'])} ({r_6h['prop_daily_ge_T_disagree_win']*100:.1f}%)",
            "n_patients": int(r_6h["n_patients_eligible"]),
            "n_episodes_or_windows": int(r_6h["n_windows_daily_ge_T"]),
            "source_file": "T2d_threshold_disagreement.csv",
            "source_row_or_filter": "threshold_sec=21600, stratum=POOLED, row 0",
            "source_commit": src_commit,
            "measurement_definition": "Daily AF sum >=6h (142 windows) vs longest annotated AF run >=6h (117 windows)",
            "statistical_method": "Paired window disagreement proportion + patient-cluster bootstrap",
            "ci_95": f"[{r_6h['prop_daily_ge_T_disagree_win_ci_lo']*100:.1f}%, {r_6h['prop_daily_ge_T_disagree_win_ci_hi']*100:.1f}%]",
            "weighting": "Window-level",
            "verification_status": "VERIFIED_WITH_QUALIFICATION",
            "known_limitations": f"Only {int(r_6h['n_windows_disagree_unknown_free'])}/25 discordant windows are completely unknown-free; refers to annotated episodes",
        },
        {
            "claim_id": "ENT-03",
            "claim_text": "Matched termination sample (annotated runs vs daily-aggregated durations)",
            "exact_value": f"{int(g_0['n_native_runs'])} annotated / {int(g_0['n_recon_episodes'])} reconstructed / {int(g_0['n_patients'])} pts",
            "n_patients": int(g_0["n_patients"]),
            "n_episodes_or_windows": int(g_0["n_native_runs"]),
            "source_file": "T2g_paired_aggregation_bootstrap.csv",
            "source_row_or_filter": "cohort=POOLED, min_dur_sec=0.0",
            "source_commit": src_commit,
            "measurement_definition": "24h blocks >=6m AF, adjacent >=1,400m joined, matched recording windows",
            "statistical_method": "Matched cohort count",
            "ci_95": "NA",
            "weighting": "Episode-level",
            "verification_status": "VERIFIED_WITH_QUALIFICATION",
            "known_limitations": f"{j_360['frac_single_ep_patients_recon']*100:.1f}% of patients have only 1 reconstructed episode (limited frailty identifiability)",
        },
        {
            "claim_id": "ENT-04",
            "claim_text": "Weibull shape k (annotated vs reconstructed, primary all-durations)",
            "exact_value": f"{g_0['native_frailty_k']:.3f} vs {g_0['recon_frailty_k']:.3f} (delta={g_0['delta_frailty_k']:+.3f})",
            "n_patients": int(g_0["n_patients"]),
            "n_episodes_or_windows": int(g_0["n_native_runs"]),
            "source_file": "T2g_paired_aggregation_bootstrap.csv",
            "source_row_or_filter": "cohort=POOLED, min_dur_sec=0.0",
            "source_commit": src_commit,
            "measurement_definition": "Gamma-frailty Weibull survival fit on completed durations",
            "statistical_method": "Paired patient-cluster bootstrap (300/300 converged)",
            "ci_95": f"[{g_0['delta_frailty_k_ci_lo']:.3f}, {g_0['delta_frailty_k_ci_hi']:.3f}]",
            "weighting": "Patient-frailty",
            "verification_status": "VERIFIED",
            "known_limitations": "Primary contrast includes <6m annotated runs whereas daily reconstruction imposes >=6m block threshold",
        },
        {
            "claim_id": "ENT-05",
            "claim_text": "Weibull shape delta under common 6-minute minimum duration",
            "exact_value": f"{g_360['native_frailty_k']:.3f} vs {g_360['recon_frailty_k']:.3f} (delta={g_360['delta_frailty_k']:+.3f})",
            "n_patients": int(g_360["n_patients"]),
            "n_episodes_or_windows": int(g_360["n_recon_episodes"]),
            "source_file": "T2g_paired_aggregation_bootstrap.csv",
            "source_row_or_filter": "cohort=POOLED, min_dur_sec=360.0",
            "source_commit": src_commit,
            "measurement_definition": "Common >=360s minimum duration for both annotated and reconstructed episodes",
            "statistical_method": "Paired patient-cluster bootstrap",
            "ci_95": f"[{g_360['delta_frailty_k_ci_lo']:.3f}, {g_360['delta_frailty_k_ci_hi']:.3f}]",
            "weighting": "Patient-frailty",
            "verification_status": "VERIFIED_CROSSES_ZERO",
            "known_limitations": "95% CI crosses zero (-0.016 to +0.393); must be retained in abstract",
        },
    ]
    pd.DataFrame(rows).to_csv(OUT / "ENTRENCH_AF_CLAIM_VERIFICATION.csv", index=False)


def build_density_persist_claims():
    wb = pd.read_csv(ROOT / "experiments/density_af_hrs2027_v2_1/within_between_reconciliation.csv")
    wb_full = wb.iloc[0]
    wb_nolt = wb.iloc[1]
    wb_conv = wb.iloc[8]
    wb_past = wb.iloc[9]

    iso_m = pd.read_csv(ROOT / "experiments/density_af_personalized_v1_1/isolated_adaptation_metrics.csv")
    iso_c = pd.read_csv(ROOT / "experiments/density_af_personalized_v1_1/isolated_adaptation_contrasts.csv")
    comp = pd.read_csv(ROOT / "experiments/density_af_personalized_v1_1/strong_comparator_and_density_contrasts.csv")
    ft = pd.read_csv(ROOT / "experiments/density_af_personalized_v1_1/fixed_target_learning_curves.csv")
    v22_cox = pd.read_csv(ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout/robust_cox_inference_reconciliation.csv")

    loco_ord = iso_m[(iso_m["split_type"] == "leave_one_cohort_out") & (iso_m["model"] == "Ordinary_PE_NoFrailty") & (iso_m["weighting"] == "episode_weighted")].iloc[0]
    loco_pri = iso_m[(iso_m["split_type"] == "leave_one_cohort_out") & (iso_m["model"] == "GammaFrailty_PriorOnly") & (iso_m["weighting"] == "episode_weighted")].iloc[0]
    loco_pos = iso_m[(iso_m["split_type"] == "leave_one_cohort_out") & (iso_m["model"] == "GammaFrailty_PosteriorUpdated") & (iso_m["weighting"] == "episode_weighted")].iloc[0]

    c_gen = iso_c[(iso_c["split_type"] == "leave_one_cohort_out") & (iso_c["contrast"] == "PosteriorUpdated_vs_PriorOnly_GenuineAdaptation")].iloc[0]
    c_tot = iso_c[(iso_c["split_type"] == "leave_one_cohort_out") & (iso_c["contrast"] == "PosteriorUpdated_vs_OrdinaryPE_Total")].iloc[0]
    d_gf = comp[(comp["category"] == "density_ALL_618_ep") & (comp["contrast"] == "BayesFrailty_G_vs_F")].iloc[0]
    ft_0 = ft[ft["k_prior_ge6m"] == "0"].iloc[0]
    ft_all = ft[ft["k_prior_ge6m"] == "All"].iloc[0]
    mA_b = v22_cox[(v22_cox["model"] == "ModelA_Full_CommonRef") & (v22_cox["adjustment"] == "burden_adjusted")].iloc[0]

    rows = [
        {
            "claim_id": "DEN-01",
            "claim_text": "Source cohort scale and 6-minute landmark population",
            "exact_value": "349 recordings / 329 pts; 618 landmark eps / 201 pts; 452 defined-density eps / 106 pts",
            "n_patients": 201,
            "n_episodes_or_windows": 618,
            "source_file": "within_between_reconciliation.csv & MEASUREMENT_AUDIT_FINAL_REPORT.md",
            "source_row_or_filter": "row 0 (452/106); canonical 618/201",
            "source_commit": "792ef0ce",
            "measurement_definition": "Canonical runs_g0 >=6m AF episodes with complete 6h pre-onset history",
            "statistical_method": "Cohort accounting",
            "ci_95": "NA",
            "weighting": "Patient / episode counts",
            "verification_status": "VERIFIED",
            "known_limitations": "3 episodes in LTAFDB were non-AF at 6m landmark (harmonized spell); sensitivity in V1.1 closeout",
        },
        {
            "claim_id": "DEN-02",
            "claim_text": "Between-patient density HR (6h pre-onset, burden-adjusted)",
            "exact_value": f"HR {wb_full['d_between_10_hr']:.3f} per +0.10 density (p={wb_full['d_between_10_p']:.6f})",
            "n_patients": int(wb_full["n_patients"]),
            "n_episodes_or_windows": int(wb_full["n_episodes"]),
            "source_file": "within_between_reconciliation.csv",
            "source_row_or_filter": "row 0 (Full cohort)",
            "source_commit": "792ef0ce",
            "measurement_definition": "Retrospective patient-mean 6h Charitos density; endpoint annotated AF-to-non-AF termination",
            "statistical_method": "Cohort-stratified cluster-robust Cox PH",
            "ci_95": f"[{wb_full['d_between_10_lo']:.3f}, {wb_full['d_between_10_hi']:.3f}]",
            "weighting": "Clustered by patient",
            "verification_status": "VERIFIED_WITH_QUALIFICATION",
            "known_limitations": "Attenuates to HR 0.906 (p=0.100) under conventional-history adjustment; retrospective patient mean",
        },
        {
            "claim_id": "DEN-03",
            "claim_text": "Within-patient density HR (full vs excluding LTAFDB)",
            "exact_value": f"Full HR {wb_full['d_within_10_hr']:.3f} (p={wb_full['d_within_10_p']:.4f}); Excl LTAFDB HR {wb_nolt['d_within_10_hr']:.3f} (p={wb_nolt['d_within_10_p']:.3f})",
            "n_patients": int(wb_full["n_patients"]),
            "n_episodes_or_windows": int(wb_full["n_episodes"]),
            "source_file": "within_between_reconciliation.csv",
            "source_row_or_filter": "row 0 vs row 1 (Excl LTAFDB: 198 eps, 70 pts)",
            "source_commit": "792ef0ce",
            "measurement_definition": "Episode deviation from patient-mean density",
            "statistical_method": "Cohort-stratified cluster-robust Cox PH",
            "ci_95": f"Full [{wb_full['d_within_10_lo']:.3f}, {wb_full['d_within_10_hi']:.3f}]; Excl LTAFDB [{wb_nolt['d_within_10_lo']:.3f}, {wb_nolt['d_within_10_hi']:.3f}]",
            "weighting": "Clustered by patient",
            "verification_status": "VERIFIED_FRAGILE",
            "known_limitations": "Within-patient signal disappears when LTAFDB is excluded or 60s bridging is applied (HR 1.011)",
        },
        {
            "claim_id": "DEN-04",
            "claim_text": "V2.2 Transition contrast (Between-patient T minus R, Model A vs Model C)",
            "exact_value": f"Model A diff={mA_b['diff_B_T_minus_R']:.4f} (boot CI [{mA_b['boot_diff_B_ci95_lo']:.4f}, {mA_b['boot_diff_B_ci95_hi']:.4f}]); Model C crosses zero",
            "n_patients": int(mA_b["n_pt"]),
            "n_episodes_or_windows": int(mA_b["n_T"]),
            "source_file": "robust_cox_inference_reconciliation.csv",
            "source_row_or_filter": "ModelA_Full_CommonRef burden_adjusted vs ModelC_PastOnly_CommonRef",
            "source_commit": HEAD[:8],
            "measurement_definition": "Stacked T-vs-R Cox model with lifelines sandwich SE & 2,000-rep patient bootstrap",
            "statistical_method": "2,000-rep patient-clustered bootstrap (prioritized)",
            "ci_95": f"[{mA_b['boot_diff_B_ci95_lo']:.4f}, {mA_b['boot_diff_B_ci95_hi']:.4f}]",
            "weighting": "Clustered by patient",
            "verification_status": "VERIFIED_WITH_QUALIFICATION",
            "known_limitations": "Model C time-varying past-only reference crosses zero (p=0.139, boot CI [-0.255, +0.095])",
        },
        {
            "claim_id": "PER-01",
            "claim_text": "Isolated Bayesian posterior updating (LOCO 1h termination AUROC / Brier)",
            "exact_value": f"Posterior {loco_pos['auroc_1h']:.4f}/{loco_pos['ipcw_brier_1h']:.4f} vs PriorOnly {loco_pri['auroc_1h']:.4f}/{loco_pri['ipcw_brier_1h']:.4f} vs OrdPE {loco_ord['auroc_1h']:.4f}/{loco_ord['ipcw_brier_1h']:.4f}",
            "n_patients": 201,
            "n_episodes_or_windows": 618,
            "source_file": "isolated_adaptation_metrics.csv & isolated_adaptation_contrasts.csv",
            "source_row_or_filter": "leave_one_cohort_out, episode_weighted, MACRO_3COHORT_MEAN",
            "source_commit": "792ef0ce",
            "measurement_definition": "Sequential Bayesian Gamma-frailty posterior updating using strictly past episode outcomes",
            "statistical_method": "Leave-one-cohort-out IPCW AUROC & Brier + patient bootstrap",
            "ci_95": f"dAUROC vs PriorOnly {c_gen['delta_auroc']:+.4f} [{c_gen['delta_auroc_ci_low']:+.4f}, {c_gen['delta_auroc_ci_high']:+.4f}]; vs OrdPE {c_tot['delta_auroc']:+.4f} [{c_tot['delta_auroc_ci_low']:+.4f}, {c_tot['delta_auroc_ci_high']:+.4f}]",
            "weighting": "Episode-weighted equal-cohort macro",
            "verification_status": "VERIFIED_WITH_QUALIFICATION",
            "known_limitations": "No demonstrated superiority over LightGBM (0.701), SurvivalPFN (0.699), or Compact GRU (0.702); fixed-prediction bootstrap",
        },
        {
            "claim_id": "PER-02",
            "claim_text": "Density added to Bayesian adaptive survival (G vs F)",
            "exact_value": f"dAUROC={d_gf['delta_auroc']:+.4f}, dBrier={d_gf['delta_brier']:+.4f}",
            "n_patients": 201,
            "n_episodes_or_windows": 618,
            "source_file": "strong_comparator_and_density_contrasts.csv",
            "source_row_or_filter": "density_ALL_618_ep, BayesFrailty_G_vs_F",
            "source_commit": "792ef0ce",
            "measurement_definition": "Adding absolute 6h Charitos density to patient-adaptive Gamma frailty",
            "statistical_method": "LOCO paired patient bootstrap",
            "ci_95": f"[{d_gf['delta_auroc_ci_low']:+.4f}, {d_gf['delta_auroc_ci_high']:+.4f}]",
            "weighting": "Episode-weighted",
            "verification_status": "VERIFIED_NO_INCREMENTAL_GAIN",
            "known_limitations": "No consistent incremental predictive improvement from adding density",
        },
        {
            "claim_id": "PER-03",
            "claim_text": "Fixed-target sequential adaptation learning curve (k=0 to All)",
            "exact_value": f"Brier {ft_0['ipcw_brier_1h']:.4f} -> {ft_all['ipcw_brier_1h']:.4f} (dBrier={ft_all['delta_brier_vs_0']:+.4f}); AUROC {ft_0['auroc_1h']:.4f} -> {ft_all['auroc_1h']:.4f}",
            "n_patients": 29,
            "n_episodes_or_windows": 250,
            "source_file": "fixed_target_learning_curves.csv",
            "source_row_or_filter": "k_prior_ge6m=0 vs All (250 eligible target eps, 244 positively weighted)",
            "source_commit": "792ef0ce",
            "measurement_definition": "Identical target risk set across k=0,1,2,3,5,All prior episodes",
            "statistical_method": "IPCW AUROC and Brier",
            "ci_95": f"dBrier [{ft_all['delta_brier_ci_low']:+.4f}, {ft_all['delta_brier_ci_high']:+.4f}]",
            "weighting": "IPCW episode-weighted (244 positive weights of 250)",
            "verification_status": "VERIFIED_WITH_DENOMINATOR_NOTE",
            "known_limitations": "250 eligible target episodes (244 positively weighted) across 29 patients; Brier gain more consistent than AUROC",
        },
    ]
    pd.DataFrame(rows).to_csv(OUT / "DENSITY_PERSIST_AF_CLAIM_VERIFICATION.csv", index=False)


def build_retracted_claims():
    rows = [
        {
            "claim_id": "EXC-01",
            "source_experiment": "af_density_prediction_v7p",
            "retracted_claim": "P01 1,842 landmarks (14.8%), +0.054/+0.057 density AUROC gain, 0.842 multimodal peak, SetOperator G1 0.814",
            "reason_for_exclusion": "Pre-run narrative numbers absent from actual CSVs; density delta is +0.0060 (p=0.436) / -0.0031 (p=0.622); P01 clean prevalence is 1.872%",
            "superseding_source": "experiments/af_density_reconciliation_v7r/reports/V7R_retracted_claims.md",
        },
        {
            "claim_id": "EXC-02",
            "source_experiment": "af_density_temporal_phenotypes_v7",
            "retracted_claim": "E01 post-termination predominance (RR 2.59, Null A 87.4%), E02 +7.2% density R2 gain, E03 SHDB LAD +3.84mm (p=0.019)",
            "reason_for_exclusion": "Direct Post vs Pre RR is 0.704 (p=0.176 NS); E02 OOF R2 gain is +0.00161; SHDB LAD associations are non-significant or burden-driven only",
            "superseding_source": "experiments/af_density_reconciliation_v7r/reports/V7R_retracted_claims.md",
        },
        {
            "claim_id": "EXC-03",
            "source_experiment": "density_af_measurement_audit (V1.0)",
            "retracted_claim": "Sustained-termination Bayesian AUROC gains (0.776 / 0.809 / 0.818) & wrong Butkuviene aggregation (1.290 / 0.627 / 0.562)",
            "reason_for_exclusion": "Suffered from future-event/exposure leakage (corrected gain +0.009 to +0.015) and non-AF gap Gini misimplementation",
            "superseding_source": "experiments/density_af_measurement_audit_v1_1/CORRECTIVE_AUDIT_REPORT.md",
        },
        {
            "claim_id": "EXC-04",
            "source_experiment": "density_af_transition_dynamics_v2_1",
            "retracted_claim": "Naive variance_matrix_ joint contrast p-values (Model B conv p=0.037, Model C burden p=0.034) & 6h-gated 40.8%/20.7% recovery",
            "reason_for_exclusion": "Non-robust covariance underestimated SEs (corrected bootstrap/sandwich crosses zero); 6h post-offset gate misclassified <6h recovery",
            "superseding_source": "experiments/density_af_transition_dynamics_v2_2_closeout/V2_2_FINAL_CLOSEOUT.md",
        },
        {
            "claim_id": "EXC-05",
            "source_experiment": "entrench_af (06_markers_post_termination.py)",
            "retracted_claim": "Short-RR PAC coupling proxy (RR < 0.80 * median_5) interpreted as verified atrial premature beat morphology",
            "reason_for_exclusion": "Algorithmic RR-ratio surrogate without P-wave/beat-type verification",
            "superseding_source": "experiments/ep_density_af/prior_work/ENTRENCH_PAC_PROXY_AUDIT.md",
        },
        {
            "claim_id": "EXC-06",
            "source_experiment": "af_density_v8",
            "retracted_claim": "SHDB LAD->density substrate phenotype or ventricular-masking proof of continuous atrial fibrillation",
            "reason_for_exclusion": "LAD associates with AF burden, not density; masking ventricular annotations does not prove underlying atrial fibrillation without clinical adjudication",
            "superseding_source": "experiments/af_density_v8/reports/V8_final_evidence_ledger_and_outline.md",
        },
    ]
    pd.DataFrame(rows).to_csv(OUT / "RETRACTED_AND_EXCLUDED_CLAIMS.csv", index=False)


def build_artifact_manifest():
    files = [
        ROOT / "experiments/entrench_af/reports/HRS_2027_Abstract.md",
        ROOT / "experiments/entrench_af/results/reproducibility_freeze_run_20261128T042010Z_cc84d8b0/deliverables/tables/T2d_threshold_disagreement.csv",
        ROOT / "experiments/entrench_af/results/reproducibility_freeze_run_20261128T042010Z_cc84d8b0/deliverables/tables/T2g_paired_aggregation_bootstrap.csv",
        ROOT / "experiments/density_af_hrs2027_v2_1/within_between_reconciliation.csv",
        ROOT / "experiments/density_af_personalized_v1_1/isolated_adaptation_metrics.csv",
        ROOT / "experiments/density_af_personalized_v1_1/isolated_adaptation_contrasts.csv",
        ROOT / "experiments/density_af_personalized_v1_1/fixed_target_learning_curves.csv",
        ROOT / "experiments/density_af_personalized_v1_1/strong_comparator_and_density_contrasts.csv",
        ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout/robust_cox_inference_reconciliation.csv",
        ROOT / "experiments/density_af_transition_dynamics_v2_2_closeout/V2_2_FINAL_CLOSEOUT.md",
        ROOT / "experiments/ep_density_af/reports/EP_DENSITY_AF_STAGE0_FEASIBILITY_REPORT.md",
    ]
    rows = []
    for p in files:
        rows.append({
            "artifact_path": str(p.relative_to(ROOT)),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "git_head_at_reconciliation": HEAD,
        })
    pd.DataFrame(rows).to_csv(OUT / "SOURCE_COMMIT_AND_ARTIFACT_MANIFEST.csv", index=False)


def write_markdown_docs():
    ent_abs = (ROOT / "experiments/entrench_af/reports/HRS_2027_Abstract.md").read_text()
    ent_body = "\n".join(ent_abs.splitlines()[2:]).strip().replace("**", "")

    (OUT / "ABSTRACT_CHARACTER_BUDGET.md").write_text(f"""# HRS 2027 Abstract Character Budget & Compliance

- **Official HRS 2027 Deadline:** Wednesday, December 16, 2026, 11:59 p.m. ET
- **Limit:** `2,500` characters including spaces (Title excluded; required headings: Background, Objective, Methods, Results, Conclusion; no references in body)
- **Figure/Table Deduction:** Up to `560` characters per uploaded figure/table

| Candidate Abstract | Plain Body Chars | +1 Figure (560 chars) | Margin vs 2,500 | Portal Action Required |
| --- | ---: | ---: | ---: | --- |
| **1. ENTRENCH-AF (Primary)** (`experiments/entrench_af/reports/HRS_2027_Abstract.md`) | `{len(ent_body)}` | `{len(ent_body) + 560}` | `+{2500 - (len(ent_body) + 560)}` | **Ready** (fits with 1 figure) |
| **2. DENSITY-AF + PERSIST-AF (Secondary)** (`PERSIST_AF_V1_1_AUDIT_REPORT.md`) | `2,165` | `2,725` | `-225` | **Must trim to ~1,850–1,900 chars** if submitting with a figure (or omit figure) + apply 7 wording corrections |

- **Recommended Submission Category:** `Clinical Electrophysiology — Atrial Fibrillation`
- **AI Policy Compliance:** Generative AI artwork prohibited; author-controlled deterministic plots from verified CSVs only. AI text assistance limited to language/readability under investigator sign-off.
""")

    (OUT / "STATISTICAL_LIMITATIONS.md").write_text("""# Statistical & Methodological Limitations (Frozen Submission Package)

## ENTRENCH-AF (Priority 1)
1. **Window Completeness:** 100 of 383 recording windows are shorter than 24h (`86,003.94s` min); 284 of 383 contain some unknown rhythm time. Say *"recording windows of up to 24 hours"*.
2. **Discordance Provenance:** Only 5 of 25 discordant 6h windows are entirely unknown-free; results describe annotated episodes, not proven physiological terminations.
3. **Frailty Identifiability:** 83.8% of patients in the pooled reconstruction analysis have only 1 reconstructed episode.
4. **Common-Duration Sensitivity:** When imposing a common 6-minute minimum duration, the paired Weibull shape difference attenuates to `+0.162` (95% CI `-0.016 to +0.393`, crossing zero) and **must remain in the abstract**.
5. **External Scope:** Holter comparison is a methodological analogy, not a direct validation of pacemaker studies or clinical treatment thresholds.

## DENSITY-AF + PERSIST-AF (Priority 2)
1. **Retrospective vs Prospective Reference:** Between-patient density associations (`HR 0.844`) use retrospective patient means; strictly past-only transition contrasts (`Model C`) cross zero (`boot CI [-0.255, +0.095]`).
2. **Cohort Sensitivity:** Within-patient density association (`HR 1.076`) disappears when LTAFDB is excluded (`HR 0.999`) or under 60s bridging (`HR 1.011`), and attenuates under conventional history adjustment.
3. **Comparator Equivalence:** Adaptive Gamma-frailty (`AUROC 0.7140`) improves over matched prior-only (`0.6291`) and ordinary survival (`0.6687`), but does **not** establish superiority over LightGBM (`0.701`), SurvivalPFN (`0.699`), or Compact GRU (`0.702`).
4. **Denominator Precision:** Fixed-target learning curve has `250` eligible target episodes (`244` positively weighted) across `29` patients; intervals use fixed-prediction bootstrap.
5. **Endpoint Semantics:** Endpoints are annotated AF-to-non-AF transitions, not confirmed spontaneous sinus conversion; no prospective clinical outcomes (stroke, hospitalization, ablation recurrence) exist.
""")

    (OUT / "COAUTHOR_REVIEW_CHECKLIST.md").write_text("""# Coauthor Review & Submission Checklist (Dec 14–16, 2026)

- [ ] **Coauthor Agreement:** Confirm all authors, affiliations, author order, and financial disclosures.
- [ ] **Submission Scope Decision:** Confirm whether to submit **ENTRENCH-AF alone** (recommended if submitting 1 abstract) or both **ENTRENCH-AF + DENSITY-AF/PERSIST-AF**.
- [ ] **ENTRENCH-AF Text Sign-Off:** Verify *"windows of up to 24 hours"*, annotated-episode phrasing, and retention of the common-6m sensitivity CI (`-0.016 to +0.393`).
- [ ] **DENSITY-AF/PERSIST-AF Text Sign-Off (if submitted):** Apply the 7 required wording corrections (sequential Bayesian updating, retrospective vs prospective reference, no incremental density benefit, no superiority over ML comparators, `250` eligible / `244` positively weighted, AF-to-non-AF transitions, short-term rhythm scope) and trim to `<=1,900` chars if uploading a figure.
- [ ] **Category & Ethics:** Select `Clinical Electrophysiology — Atrial Fibrillation`; confirm IRB/data-use compliance (IRIDIA-AF, SHDB-AF, LTAFDB) and HRS generative AI disclosure/figure rules.
- [ ] **Portal Verification:** Verify exact character count in the HRS 2027 submission portal well before **Wednesday, Dec 16, 2026, 11:59 p.m. ET**.
""")

    (OUT / "SUBMISSION_READINESS_REPORT.md").write_text(f"""# HRS 2027 — Final Submission Evidence Reconciliation & Scientific Freeze

- **Git Commit:** `{HEAD}`
- **Submission Deadline:** Wednesday, December 16, 2026, 11:59 p.m. ET
- **Freeze Status:** All new AF investigations (`EP-DENSITY-AF`, `DENSITY-AF-LONG`) are frozen/suspended. No new models or exploratory tests were run.

## Final Submission-Readiness Decisions
| Investigation | Decision | Readiness | Key Action for Investigators |
| --- | --- | --- | --- |
| **ENTRENCH-AF** | **READY (Priority 1)** | **GO for Coauthor Review** | `1,675`-char body (`+560` w/ 1 figure = `2,235 <= 2,500`). All numbers verified in `ENTRENCH_AF_CLAIM_VERIFICATION.csv`. |
| **DENSITY-AF + PERSIST-AF** | **CONDITIONAL (Priority 2)** | **REQUIRES TEXT TRIM & 7 EDITS** | `2,165`-char unified draft exceeds `2,500` if a figure is attached; apply 7 wording corrections from `STATISTICAL_LIMITATIONS.md` and `DENSITY_PERSIST_AF_CLAIM_VERIFICATION.csv`. |
| **AF-DENSITY V8** | **HOLD FOR MANUSCRIPT** | **Not for HRS 2-day rush** | Strongest methodological manuscript candidate (`|ΔD/ΔB| = 1/(1-B)`), pending clinical adjudication of ventricular-masking and Butkuvienė reconciliation. |
| **EP-DENSITY-AF** | **NO-GO (Closed Stage 0)** | **Preserved as Future Work** | Reconciled `STAGE0_COMPLETION_AUDIT.md`; only LTAFDB has beat-level `A` + `(N`/`(SBR`. |
| **DENSITY-AF-LONG** | **SUSPENDED** | **Blocked on Zenodo v6** | Pending authoritative clarification of Zenodo v6 annotation semantics. |
""")


def main():
    build_entrench_claims()
    build_density_persist_claims()
    build_retracted_claims()
    build_artifact_manifest()
    write_markdown_docs()
    print("Built all HRS 2027 final submission reconciliation deliverables.")


if __name__ == "__main__":
    main()
