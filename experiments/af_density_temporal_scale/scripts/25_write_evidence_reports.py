"""Write reproducible evidence summaries from completed aggregate outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'experiments/af_density_temporal_scale';R=BASE/'results';D=BASE/'reports';D.mkdir(exist_ok=True)


def table(df,cols,decimals=3):
    x=df[cols].copy()
    def render(v,col):
        if pd.isna(v):return '—'
        if isinstance(v,(float,np.floating)) and (col.startswith('n_') or col in {'episodes','patients','events','controls','censored','density_defined','W_min','L_min','H_min','selected_W_min'}) and float(v).is_integer():return str(int(v))
        if isinstance(v,(float,np.floating)):return f'{v:.{decimals}f}'
        return str(v)
    head='| '+' | '.join(cols)+' |';sep='| '+' | '.join(['---']*len(cols))+' |'
    return '\n'.join([head,sep]+['| '+' | '.join(render(v,c) for c,v in zip(cols,row))+' |' for row in x.itertuples(index=False,name=None)])


def read(name):return pd.read_csv(R/name)


def main():
    e=read('timeframe_eligibility_summary.csv');m=read('measurement_audit.csv');a=read('timeframe_associations_cox.csv')
    wb=read('patient_stratified_robustness.csv');p=read('timeframe_prediction_m03_m17.csv');direct=read('direct_window_coefficient_contrasts.csv')
    matched=read('matched_window_prediction.csv');nested=read('nested_loco_selection.csv');multi=read('multiscale_prediction.csv')
    zen=read('zenodo_internal_multiday.csv');inf=read('patient_influence.csv');km=read('landmark_kaplan_meier.csv')
    assoc=read('natural_matched_associations.csv');gaps=read('coverage_assignment_sensitivity.csv');bridge=read('agreement_bridging_sensitivity.csv')
    tri=read('three_holter_window_validation.csv');refit=read('refit_prediction_bootstrap.csv') if (R/'refit_prediction_bootstrap.csv').exists() else pd.DataFrame()
    refit48=read('refit_48h_zenodo.csv') if (R/'refit_48h_zenodo.csv').exists() else pd.DataFrame()
    header='Exploratory, retrospective analyses. Reference: W=6 h before onset, L=6 min, H=60 min. Rhythm labels use the confirmed mapping 0=non-AF and 1=AF. Statistical intervals are marginal and not adjusted for the many comparisons.\n\n'
    x=e[(e.coverage=='strict100')&(e.L_min==6)&(e.H_min==60)].groupby('W_min',as_index=False).agg(episodes=('n_eligible_episodes','sum'),patients=('n_patients','sum'),density_defined=('n_density_defined','sum'),events=('n_events_H','sum'),controls=('n_controls_resolved','sum'),censored=('n_censored_before_H','sum'))
    # Patient IDs are cohort-prefixed, so these per-cohort patient counts are additive.
    elig='# Historical-window eligibility\n\n'+header+table(x,['W_min','episodes','patients','density_defined','events','controls','censored'])+'\n\n'
    elig+='The 15-minute window is a measurement check only. Density is undefined at zero or complete AF burden and is never recoded as zero in the new paired density comparisons. A single AF run can yield the ceiling value of 1. The coverage table contains 95%, 97.22%, 99%, and complete observed-rhythm thresholds; the last three threshold levels do not replace the original annotations. See `measurement_audit.csv` for recordings, within-cohort density and burden quartiles, ceiling, prior-run counts, patient concentration and correlations.\n\n'
    short=m[(m.coverage=='strict100')&(m.W_min==15)]
    elig+='At 15 minutes, prior runs and ceiling values are distributed as follows:\n\n'+table(short,['cohort','n_patients','n_episodes','n_density_defined','n_prior_runs_zero','n_single_run','n_one_run_ceiling','n_density_ceiling'])+'\n\n'
    elig+='`coverage_assignment_sensitivity.csv` compares unknown-as-non-AF, unknown-as-AF, and concatenated known time with 60-second and 300-second maximum-gap restrictions. These assignments are sensitivity analyses, not automatic upper and lower bounds for density. `agreement_bridging_sensitivity.csv` separately treats an unknown gap as its neighboring rhythm only when both immediate observed neighbors agree and the gap is at most 60 or 300 seconds. Bridging can change the eligible population and is not a direct replacement for observed labels.\n'
    (D/'HISTORICAL_WINDOW_ELIGIBILITY_REPORT.md').write_text(elig)

    dr=direct[(direct.coverage=='strict100')&(direct.W_min.isin([60,120,180,720,1440,2880]))]
    ar=assoc[(assoc.coverage=='strict100')&(assoc.population.isin(['natural','matched_to_6h']))]
    text='# Historical-window associations\n\n'+header+'Each model uses only past rhythm history and caps follow-up at 60 minutes. A hazard ratio (HR) below 1 means a lower instantaneous termination rate, per 0.10 higher density. Natural and matched population estimates are listed in `natural_matched_associations.csv`; cohort-specific burden-only, density-only, combined, prior-duration/recovery-adjusted, and conventional-history-adjusted models are in `timeframe_associations_cox.csv`. The five nested B0–B4 specifications, fitted on the same density-defined sample for a given window, are in `matched_nested_cox.csv`.\n\n'
    text+='Joint models on the same episodes include both window burdens and both density values. The table reports the direct difference between the two density log-HRs, with 300 patient-resampled model refits:\n\n'+table(dr,['W_min','n_episodes','n_patients','n_events','corr_density','hr_6h','hr_alt','log_hr_difference_alt_minus_6h','difference_ci_lo','difference_ci_hi','status'])+'\n\n'
    text+='The 1–3-hour coefficients were lower than the 6-hour coefficients in these joint, burden-adjusted models. This association does not establish a causal mechanism or improved prediction. The contrasts were selected as part of a large exploratory family, and the reported intervals do not correct for multiplicity. Long-window samples are selective and much smaller.\n'
    ng=read('nonaf_gap_merging.csv')
    ng=ng[(ng.W_min==360)&(ng.coverage=='strict100')&(ng.subset=='all')]
    text+='\nAs a separate sensitivity, confirmed non-AF interruptions up to the listed duration were merged into the adjacent AF runs. Unknown gaps were never merged by this rule. Counts and estimates at the 6-hour reference window were:\n\n'+table(ng,['gap_sec','n_episodes','n_patients','n_events','hr_density10','lo_density10','hi_density10','status'])+'\n\n'
    text+='Gap merging changes episode boundaries and eligibility. These rows therefore describe changing analysis populations; differences between them cannot be attributed solely to a change in the fitted coefficient. Selected 1-, 3-, 6- and 48-hour results and cohort exclusions are in `nonaf_gap_merging.csv`.\n'
    (D/'HISTORICAL_WINDOW_ASSOCIATION_REPORT.md').write_text(text)

    six=wb[(wb.coverage=='strict100')&(wb.W_min==360)&(wb.model.isin(['mundlak_burden_adjusted','patient_stratified']))]
    text='# Within-patient and between-patient associations\n\n'+header+'The within-person term compares an episode with that patient’s mean density over eligible episodes. The between-person term compares patient means. Means here are retrospective descriptive variables; they are not prediction inputs. The patient-stratified model uses patients with repeated episodes, a density change and an event.\n\n'+table(six,['subset','model','n_episodes','n_patients','n_informative_strata','hr_density_within','lo_density_within','hi_density_within','hr_density_mean','lo_density_mean','hi_density_mean','hr_density','lo_density','hi_density','status'])+'\n\n'
    text+='At six hours the all-cohort burden-adjusted within-patient HR is 1.076 (95% CI 1.008–1.149), while the between-patient HR is 0.818 (0.738–0.906). The within-patient estimate moves toward 1 after removing LTAFDB. Zenodo alone has only 11 density-defined patients in this reference sample, so its estimates are exploratory. Results across all windows, history-adjusted variants, and subsets are in `patient_stratified_robustness.csv`.\n'
    (D/'TEMPORAL_SCALE_WITHIN_BETWEEN_REPORT.md').write_text(text)

    pp=p[(p.coverage=='strict100')&(p.L_min==6)&(p.H_min==60)&(p.arm=='A6_Pers_Density')].sort_values(['W_min','model'])
    text='# Historical-window prediction\n\n'+header+'M03 is regularized discrete logistic survival regression; M17 is a neural logistic-hazard model. A5 uses conventional AF history and prior termination outcomes. A6 adds density. Both arms are evaluated on exactly the same density-defined episodes. ΔAUROC is A6 minus A5; the fixed-prediction intervals resample patients and recompute censoring weights, but do not refit the models. A pooled AUROC weights cohorts by their events and controls and is not the equal-cohort macro-average.\n\n'+table(pp,['W_min','model','n_episodes','n_patients','n_events_H','auroc_ipcw','macro_auroc_four_cohorts','patient_weighted_auroc','delta_auc_A6_minus_A5','delta_auc_ci_lo','delta_auc_ci_hi'])+'\n\n'
    text+='Brier score compares predicted probabilities with outcomes; a negative change favors adding density. These patient-bootstrap intervals also condition on the fitted predictions.\n\n'+table(pp,['W_min','model','delta_brier_A6_minus_A5','delta_brier_ci_lo','delta_brier_ci_hi'])+'\n\n'
    text+='`matched_window_prediction.csv` contains matched pairwise and common 1/2/3/6/12-hour populations, burden-only and conventional-history arms, and comparisons with the 6-hour conventional baseline held fixed while alternative burden and density are added. `three_holter_window_validation.csv` reports each original Holter cohort held out after training on the other two, plus Zenodo held out after training on all three. Paired AUROC and Brier intervals for these held-out comparisons are in `three_holter_paired_uncertainty.csv`; their bootstraps hold predictions fixed and resample patients within each cohort. Per-cohort calibration intercepts and slopes are in `heldout_cohort_calibration.csv`. The four-cohort model additionally uses exploratory leave-one-cohort-out evaluation. The alternative horizon at 24 hours has zero observed controls in the strict density-defined set, so AUROC is unsupported.\n\n'
    th=read('three_holter_macro.csv')
    th=th[(th.W_min==360)&(th.coverage=='strict100')&th.arm.isin(['A5_ConvHistory_Pers','A6_Pers_Density'])]
    text+='At the 6-hour reference window, the three-Holter equal-cohort macro AUROC is:\n\n'+table(th,['model','arm','n_episodes','n_patients','n_valid_cohorts','macro_auroc_three_holter','macro_brier_three_holter'])+'\n\n'
    pairs=read('three_holter_paired_uncertainty.csv')
    pairs=pairs[(pairs.W_min==360)&(pairs.coverage=='strict100')&pairs.contrast.str.startswith('A6_Pers_Density')]
    text+='The matched A6-minus-A5 changes at six hours, with patient-bootstrap intervals on fixed predictions, are:\n\n'+table(pairs,['model','population','n_episodes','n_patients','delta_auc','auc_ci_lo','auc_ci_hi','delta_brier','brier_ci_lo','brier_ci_hi','n_boot_valid'])+'\n\n'
    cal=read('heldout_cohort_calibration.csv')
    cal=cal[(cal.W_min==360)&(cal.coverage=='strict100')&(cal.arm=='A6_Pers_Density')]
    text+='For context, the six-hour density-augmented models have the following held-out calibration estimates. Values are exploratory and can be unstable in small cohorts.\n\n'+table(cal,['model','heldout_cohort','n_episodes','n_patients','calibration_intercept','calibration_slope','status'])+'\n\n'
    if len(refit):
        text+='Patient-bootstrap intervals with model refitting on matched 1h/3h versus 6h comparisons are below. The difference compares the AUROC gain from adding density at the alternative window with the gain at 6h. These intervals address training variability as well as patient resampling. Only 100 draws were used, so interval endpoints are approximate.\n\n'+table(refit,['W_min','model','n_episodes','n_patients','n_boot_valid','delta_difference_median','delta_difference_ci_lo','delta_difference_ci_hi'])+'\n\n'
    if len(refit48):
        text+='The analogous 48h-versus-6h Zenodo-only patient-grouped refitting comparison follows. It uses 121 episodes from 13 patients and 100 draws.\n\n'+table(refit48,['model','n_episodes','n_patients','n_boot_valid','delta_difference_median','delta_difference_ci_lo','delta_difference_ci_hi'])+'\n'
    (D/'HISTORICAL_WINDOW_PREDICTION_REPORT.md').write_text(text)

    lm=e[(e.coverage=='strict100')&(e.W_min==360)&(e.H_min==60)].groupby('L_min',as_index=False).agg(episodes=('n_eligible_episodes','sum'),patients=('n_patients','sum'),events=('n_events_H','sum'),controls=('n_controls_resolved','sum'),censored=('n_censored_before_H','sum'))
    pl=p[(p.coverage=='strict100')&(p.W_min==360)&(p.H_min==60)&(p.arm=='A6_Pers_Density')].sort_values(['L_min','model'])
    text='# Alternative episode landmarks\n\n'+header+'Each landmark was rebuilt from the rhythm annotations, so earlier landmarks include episodes that ended before six minutes. Counts refer to all eligible episodes; density comparisons use the smaller density-defined sample.\n\n'+table(lm,['L_min','episodes','patients','events','controls','censored'])+'\n\n'+table(pl,['L_min','model','n_episodes','n_patients','delta_auc_A6_minus_A5','delta_auc_ci_lo','delta_auc_ci_hi'])+'\n\n'
    text+='Changing the landmark changes the population. These contrasts do not track an individual patient through successive episode durations. Cohort-specific conditional Kaplan–Meier estimates appear in `landmark_kaplan_meier.csv`; its conventional intervals do not account for repeated episodes. A separate density-by-current-duration interaction model remains a distinct analysis.\n'
    dyn=R/'dynamic_density_interaction.csv'
    if dyn.exists():
        dynrows=pd.read_csv(dyn)
        text+='\nA secondary time-varying Cox model updates elapsed-time terms only at predetermined interval starts. It starts at one minute and caps follow-up at 24 hours. The interaction HR is for a 0.10 density increase multiplied by one unit of log(1 + elapsed minutes / 6). Intervals use 100 patient-level bootstrap refits.\n\n'+table(dynrows,['coverage','n_episodes','n_patients','n_events_by_24h','interaction_hr','interaction_hr_ci_lo','interaction_hr_ci_hi','bootstrap_valid','status'])+'\n'
    (D/'ALTERNATIVE_LANDMARK_REPORT.md').write_text(text)

    hh=e[(e.coverage=='strict100')&(e.W_min==360)&(e.L_min==6)].groupby('H_min',as_index=False).agg(episodes=('n_eligible_episodes','sum'),events=('n_events_H','sum'),controls=('n_controls_resolved','sum'),censored=('n_censored_before_H','sum'))
    ph=p[(p.coverage=='strict100')&(p.W_min==360)&(p.L_min==6)&(p.arm=='A6_Pers_Density')].sort_values(['H_min','model'])
    text='# Alternative prediction horizons\n\n'+header+table(hh,['H_min','episodes','events','controls','censored'])+'\n\n'+table(ph,['H_min','model','n_episodes','n_patients','n_events_H','delta_auc_A6_minus_A5','delta_auc_ci_lo','delta_auc_ci_hi'])+'\n\n'
    text+='The numbers of cases, controls and censored observations change with H. Prior outcome features and censoring weights were rebuilt at each horizon. In the strict 24-hour density-defined sample all 553 episodes are observed to terminate by H or are censored before H; there are no resolved controls and AUROC is undefined. Longer-horizon results cannot be compared as if the outcome definition or event prevalence were fixed.\n'
    (D/'ALTERNATIVE_PREDICTION_HORIZON_REPORT.md').write_text(text)

    mm=multi[(multi.coverage=='coverage95')&(multi.arm=='plus_all_densities')]
    text='# Multiscale density\n\n'+header+'Models compare conventional history plus matched window burdens against the same baseline plus the listed density measures. Multi-day models below use internal patient-grouped Zenodo validation.\n\n'+table(mm,['scale_set','validation','model','n_episodes','n_patients','pooled_auroc','delta_auc','delta_ci_lo','delta_ci_hi'])+'\n\n'
    text+='Several small Zenodo-only comparisons have positive fixed-prediction increments, including 3h/24h and 6h/48h. Their patient counts are 12–13, their validation is internal, and model-refitting uncertainty can be wider than intervals conditional on fixed predictions. Results vary by model and scale; they do not establish a generalizable multiscale benefit. The five-scale 95%-coverage Zenodo sample has 109 episodes from 11 patients. Pairwise and five-scale Cox models are in `multiscale_associations.csv`.\n'
    (D/'MULTISCALE_DENSITY_REPORT.md').write_text(text)

    text='# Training-selected historical window\n\n'+header+'The five candidates were 1, 2, 3, 6 and 12 hours. Each outer cohort was held out while a patient-grouped inner split selected W using training data only. The common eligible population contains 502 episodes from 172 patients; it is not restricted to density-defined windows because this selection compares the A5 history model.\n\n'+table(nested,['model','held_out_cohort','selected_W_min','n_episodes','n_patients','selected_auroc','fixed6h_auroc','delta_auroc','delta_ci_lo','delta_ci_hi'])+'\n\n'
    text+='Macro intervals resample patients within each cohort and recompute the censoring weights while holding predictions fixed. The selected window did not improve equal-cohort macro AUROC over fixed six-hour history for either model; both intervals include zero. This does not identify a biologically optimal window.\n'
    (D/'NESTED_WINDOW_SELECTION_REPORT.md').write_text(text)

    old=pd.read_csv(ROOT/'experiments/af_termination_four_cohort_extension/results/zenodo_external_validation.csv')
    corrected=pd.read_csv(ROOT/'experiments/af_termination_four_cohort_audit_v2/results/corrected_primary_predictive_results.csv')
    names=['M01_CoxPH','M03_RegDiscreteLogit','M06_WeibullAFT','M12_XGBoost_Cox','M14_LightGBM_Discrete','M16_DeepSurv','M17_LogisticHazard','M23_SurvivalPFN']
    old=old[(old.eval_regime=='zen_strict_gap10s')&old.model.isin(names)&old.arm.isin(['A5_ConvHistory_Pers','A6_Pers_Density'])]
    corrected=corrected[(corrected.benchmark=='Zenodo_External_Strict')&corrected.model.isin(names)&corrected.arm.isin(['A5_ConvHistory_Pers','A6_Pers_Density'])]
    corrected=corrected.merge(old[['model','arm','n_events_60m','harrell_c_index','ibs_5m_60m']],on=['model','arm'],how='left',validate='one_to_one')
    text='# Zenodo held-out survival model results\n\n'+header+'These are the previously completed reference-setting results: the original three Holter cohorts trained the model and Zenodo was held out. There were 116 Zenodo episodes from 16 patients, with 84 terminations by 60 minutes. A5 is conventional history plus prior outcomes; A6 adds density. AUROC measures discrimination; Brier measures probability error, with lower values better. The AUROC, Brier and bootstrap intervals below use the corrected untruncated censoring weights; Harrell C-index and integrated Brier score are from the original model evaluation. Patient bootstrap intervals are wide.\n\n'+table(corrected,['model','arm','n_episodes','n_patients','n_events_60m','auroc_corrected','levelB_auroc_ci_lo','levelB_auroc_ci_hi','brier_std_corrected','harrell_c_index','ibs_5m_60m'])+'\n\n'
    text+='SurvivalPFN A5 achieved AUROC 0.806 (95% patient-bootstrap CI 0.665–0.966) on Zenodo; adding density gave 0.788. This pair does not demonstrate an improvement from density. The earlier A6 implementation encoded undefined density with a zero-filled feature; the new paired analyses restrict both arms to density-defined episodes. Zenodo outcomes had already been examined, so these are retrospective held-out results. SurvivalPFN was not refit for every alternative timeframe; the new sweeps use M03 and M17.\n'
    (D/'ZENODO_SURVIVAL_MODEL_RESULTS.md').write_text(text)

    text='# HRS 2027 interpretation update\n\n'+header+'''1. **Was six hours unnecessarily restrictive?** Not established. Shorter windows increase the eligible population and reveal different associations; longer windows substantially reduce it. The nested held-out-cohort selection did not improve average prediction over six hours.
2. **Does shorter-window density add information?** The direct 1–3-hour density coefficients differed from the 6-hour coefficient in burden-adjusted joint models. This is an exploratory association. The main matched M03/M17 predictions do not show a consistent gain from adding density beyond history.
3. **Does longer-window density add information?** Some internal Zenodo multiscale contrasts are positive, with only 11–13 patients. They need independent validation and model-refitting uncertainty before claiming a reproducible gain.
4. **Between-patient or within-patient?** The six-hour burden-adjusted model shows opposite within- and between-patient estimates; the within estimate moves toward no association when LTAFDB is removed. These results are descriptive and do not establish a mechanism.
5. **Longer-lasting current episodes?** No consistent prediction gain from density was found across the landmark comparisons; later landmarks contain fewer episodes and different patients. The secondary time-varying interaction had HR 0.971 (95% patient-bootstrap interval 0.934–1.003) per 0.10 density increase and unit increase in log(1 + elapsed minutes/6), consistent with no clear interaction in this exploratory model.
6. **Longer prediction horizons?** No consistent improvement appears through the supported horizons. The strict density-defined 24-hour analysis has no resolved controls, so AUROC cannot be estimated.
7. **Beyond conventional history?** Across the main matched comparisons the density increment is generally small and varies by model and window; small internal multiday findings are an exception requiring replication.
8. **Which findings are independently supported?** Shorter windows have four-cohort coverage, while multi-day matched models are dominated by Zenodo and small patient counts. Held-out Zenodo outcomes have been examined previously, so they are retrospective held-out results. The direction and strength of within-patient associations depend partly on LTAFDB.
9. **Should the current HRS abstract change?** The existing abstract studies daily AF burden, reconstructed durations and annotated continuous episodes; it does not present density prediction. These exploratory density analyses do not justify replacing its primary findings or adding an unsupported density claim. A separate density abstract could report the matched denominator, validation design, and exploratory status.

The current HRS abstract and its primary figures require their own final submission-format and provenance check. This extension is not a replacement for that primary analysis.
'''
    (D/'HRS_2027_INTERPRETATION_UPDATE.md').write_text(text)

    matrix='# Temporal-scale master evidence matrix\n\n'+header+'| Question | Main evidence | Key qualification |\n| --- | --- | --- |\n'
    matrix+='| Window eligibility and density saturation | `measurement_audit.csv`; Figure T1 | Longer windows select fewer patients; 15 min is feasibility only. |\n'
    matrix+='| Density association by window | `natural_matched_associations.csv`, `direct_window_coefficient_contrasts.csv`; T2 | Refit bootstrap is exploratory and unadjusted for multiplicity. |\n'
    matrix+='| Within/between and patient influence | `patient_stratified_robustness.csv`, `patient_influence.csv`; T3, T7 | Retrospective means; LTAFDB and small Zenodo subsets affect interpretation. |\n'
    matrix+='| Incremental prediction | `timeframe_prediction_m03_m17.csv`, `matched_window_prediction.csv`, `three_holter_paired_uncertainty.csv`; T4 | Fixed-prediction intervals are not full training uncertainty. |\n'
    matrix+='| Landmark and horizon | `landmark_kaplan_meier.csv`, `dynamic_density_interaction.csv`, `timeframe_prediction_m03_m17.csv`; T5–T6 | Different risk sets at landmarks; zero controls at strict density-defined H=24h. |\n'
    matrix+='| Multiscale | `multiscale_associations.csv`, `multiscale_prediction.csv`, `zenodo_internal_multiday.csv` | Multiday findings depend on small internal Zenodo samples. |\n'
    matrix+='| Nested window selection | `nested_loco_selection.csv` | 502 episodes/172 patients; selection uses training folds only. |\n'
    matrix+='| Coverage and missing rhythm | `coverage_assignment_sensitivity.csv`, `agreement_bridging_sensitivity.csv`, `nonaf_gap_merging.csv` | Alternate assignments and bridging are sensitivity assumptions; gap merging uses confirmed non-AF only. |\n'
    matrix+='| Refit uncertainty | `refit_prediction_bootstrap.csv`, `refit_48h_zenodo.csv` | Limited bootstrap replication; inspect valid draw counts. |\n'
    matrix+='| SurvivalPFN and other existing models | [Zenodo model results](ZENODO_SURVIVAL_MODEL_RESULTS.md) | Reference setup only; Zenodo outcomes were examined previously. |\n'
    matrix+='\nSee [HRS interpretation update](HRS_2027_INTERPRETATION_UPDATE.md) for answers to the nine study questions, and [risk-set integrity audit](DATA_INTEGRITY_AUDIT.md) for structural checks.\n'
    (D/'TEMPORAL_SCALE_MASTER_EVIDENCE_MATRIX.md').write_text(matrix)
    (D/'TEMPORAL_SCALE_MASTER_REPORT.md').write_text('# Temporal-scale master report\n\n'+header+'Start with the [evidence matrix](TEMPORAL_SCALE_MASTER_EVIDENCE_MATRIX.md) and [HRS interpretation](HRS_2027_INTERPRETATION_UPDATE.md). Detailed reports in this directory cover eligibility, associations, within/between analysis, prediction, landmarks, horizons, multiscale models, and nested selection.\n')
    print('Wrote evidence matrix and requested reports')


if __name__=='__main__':main()
