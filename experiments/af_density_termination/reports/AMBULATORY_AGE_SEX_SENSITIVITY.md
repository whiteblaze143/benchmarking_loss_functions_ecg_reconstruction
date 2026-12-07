# Age and sex in the ambulatory AF analysis

The original ambulatory onset models included prior AF burden, episode count and time since the last episode. Some models also included the duration of the last completed episode or other duration summaries. They had no age or sex terms.

## What was rerun

Age at the recording and recorded sex could be verified for 86 patients and 691 onset episodes with a defined six-hour history. IRIDIA-AF contributed 44 patients and 140 episodes. SHDB-AF contributed 42 patients and 551 episodes. LTAFDB had no verified demographic linkage and was excluded from this sensitivity. Its exclusion changes the training sample relative to the original three-cohort analysis.

For each held-out cohort, models with and without age and sex used the same episodes and trained on the other cohort. Age was continuous, measured per decade. Prognostic scores use inverse probability of censoring weights. The 95% CIs use 500 paired patient bootstrap draws with model refitting. Subgroup scores use the same held-out predictions and slice by age, recorded sex, and, in SHDB-AF, AF type and ablation history. Each reported subgroup needed at least 10 observed episodes and five patients on each side of the endpoint. This is an exploratory analysis.

## One-hour termination from onset

Brier score measures probability error. A negative change means the added feature improved predictions.

| Feature added | Held-out cohort | Patients | Brier change before age/sex | Brier change with age/sex (95% CI) |
|---|---|---:|---:|---:|
| Density to AF history | IRIDIA-AF | 44 | +0.003 | +0.002 (−0.005 to +0.014) |
| Density to AF history | SHDB-AF | 42 | +0.018 | +0.021 (−0.042 to +0.232) |
| Last completed episode duration, given history and availability | IRIDIA-AF | 44 | −0.027 | −0.026 (−0.061 to +0.016) |
| Last completed episode duration, given history and availability | SHDB-AF | 42 | −0.005 | −0.005 (−0.019 to +0.066) |

The original last-duration specification includes an indicator for whether a prior completed episode was available. After adjustment, a sensitivity restricted to episodes with a completed prior episode gave Brier changes of −0.020 in IRIDIA-AF and −0.005 in SHDB-AF. The intervals spanned zero in both versions. Adding density after the last duration provided no clear gain. The 6-minute, 30-minute and 2-hour results and the one-hour prediction from the 30-minute landmark also showed no clear Brier improvement from density after age and sex adjustment. The 6-hour outcome had too few ongoing episodes for held-out evaluation.

For the time-to-termination Cox model, a 0.10 increase in density gave a hazard ratio of 1.035 (95% CI 0.918 to 1.167) before adjustment and 1.009 (0.909 to 1.119) after adjustment. The density-by-age interaction was 0.987 (0.934 to 1.043) per decade and the density-by-recorded-sex interaction was 1.103 (0.958 to 1.271) for female relative to male. The corresponding adjusted density estimate among episodes still in AF after 30 minutes was 0.957 (0.852 to 1.076) across 109 episodes in 60 patients. Models stratified by cohort and clustered uncertainty by patient.

## Subgroups and other endpoints

The age- and sex-adjusted one-hour Brier interval for adding density spanned zero in every supported subgroup. Female and male groups were estimable in both cohorts, as were ages 65–74 and 75 or older. The under-65 groups had 7 and 4 known ongoing episodes in IRIDIA-AF and SHDB-AF. The SHDB-AF persistent AF and prior-ablation groups had 2 and 4, respectively. The SHDB-AF paroxysmal AF and no-prior-ablation groups were estimable. These subgroup scores and the interaction intervals leave room for effects of practical size.

| Exploratory endpoint | Patients | Ratio before age/sex | Ratio with age/sex (95% CI) |
|---|---:|---:|---:|
| Termination in the hour after the 30-minute landmark, using pre-onset density | 59 | 0.95 | 0.94 (0.72 to 1.22) |
| Same endpoint using recent density | 148 | 0.85 | 0.84 (0.70 to 1.01) |
| Recurrence in 6 minutes after an annotated AF exit | 139 | 1.41 | 1.41 (1.25 to 1.58) |
| Recurrence in 6 minutes after documented sinus rhythm | 49 | 1.38 | 1.39 (1.21 to 1.60) |
| Annotated AF exits per AF hour in the same six-hour window | 185 | 0.74 | 0.73 (0.67 to 0.80) |
| Documented sinus transitions per AF hour in the same window | 63 | 0.72 | 0.71 (0.62 to 0.80) |

Ratios are odds ratios for fixed-horizon outcomes and rate ratios for same-window counts, per 0.10 higher density. Same-window counts are descriptive. Each endpoint has its own eligible population. The pre-onset and recent landmark rows use their respective eligibility sets.

## Matched lookback windows

The adjusted Brier intervals for adding density all spanned zero in the matched 1-, 3-, 12- and 18-hour comparisons with six hours. The 24-hour cross-cohort comparison had 44 eligible episodes in 13 IRIDIA-AF patients and one episode in SHDB-AF, which could not support a cross-cohort age- and sex-adjusted fit. Lookback intervals quantify the within-window Brier change when adding density. At 6 minutes, 30 minutes and 2 hours, none of the supported matched 12- or 18-hour comparisons had an adjusted Brier interval that excluded zero. At the 6-hour horizon, all of these matched samples fell below the outcome support threshold.

Within IRIDIA-AF, we also held out one patient at a time for the matched 24-hour analysis using the original penalized model. Among 44 episodes in 13 patients, switching from 6 to 24 hours changed adjusted Brier score by +0.009 (95% CI −0.143 to +0.149) for history alone and −0.011 (−0.153 to +0.129) for history plus density. At the 30-minute landmark, only 438 of 500 refits were usable, so confidence intervals were suppressed.

Some sparse bootstrap fits produced separation or numerical warnings. The main and matched lookback tables carry the number of usable draws per metric. The one-hour overall Brier contrasts retained 500 of 500 draws in both cohorts.

## Alternative rhythm definitions

In the six-hour models, the adjusted hazard ratio per 0.10 higher density was 1.015 (95% CI 0.915 to 1.125) using source annotations, 1.001 (0.903 to 1.110) when bridging non-sinus interruptions, and 1.002 (0.900 to 1.115) for documented sinus transitions in SHDB-AF. One of the extended-window Cox comparisons had a nominal interval above 1. For the 12-hour history with delayed entry at 30 seconds, the hazard ratio was 1.106 (1.009 to 1.212) among 61 patients. This was one of several exploratory comparisons and the analysis used no multiplicity correction.

## Full results

- [Prediction metrics](../tables/ambulatory_demographics_main_metrics.csv) and [subgroup denominators](../tables/ambulatory_demographics_main_support.csv)
- [Original prior-episode specifications](../tables/ambulatory_demographics_full_prior_metrics.csv) and [subgroup denominators](../tables/ambulatory_demographics_full_prior_support.csv)
- [Cox associations and interactions](../tables/ambulatory_demographics_cox.csv)
- [Matched lookback prediction metrics](../tables/ambulatory_demographics_windows_metrics.csv), [support](../tables/ambulatory_demographics_windows_support.csv) and [Cox associations](../tables/ambulatory_demographics_windows_cox.csv)
- [Within-IRIDIA-AF 24-hour sensitivity](../tables/ambulatory_demographics_24h_iridia.csv)
- [Other prediction horizons on matched extended histories](../tables/ambulatory_demographics_other_horizons_metrics.csv) and [support](../tables/ambulatory_demographics_other_horizons_support.csv)
- [Alternate rhythm definitions and delayed-entry Cox models](../tables/ambulatory_demographics_rhythm_cox.csv)
- [Exploratory fixed-horizon and count models by subgroup](../tables/ambulatory_demographics_exploratory.csv)

## Reproduce

Run from the repository root in the existing ambulatory analysis environment.

```sh
python experiments/af_density_termination/ambulatory_demographic_sensitivity.py main
python experiments/af_density_termination/ambulatory_demographic_sensitivity.py windows
python experiments/af_density_termination/ambulatory_demographic_sensitivity.py other_horizons
python experiments/af_density_termination/ambulatory_demographic_sensitivity.py full_prior
python experiments/af_density_termination/ambulatory_demographic_endpoints.py
python experiments/af_density_termination/ambulatory_demographic_rhythm.py
python experiments/af_density_termination/ambulatory_24h_iridia_sensitivity.py --demographics
```
