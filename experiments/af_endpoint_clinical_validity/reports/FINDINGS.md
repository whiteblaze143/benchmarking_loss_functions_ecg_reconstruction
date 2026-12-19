# AF density and clinically meaningful termination: exploratory findings

## Most defensible conclusion

In these annotated ambulatory ECG datasets, the apparent association between preceding AF density and subsequent AF cessation varies with the endpoint definition and the episodes eligible for analysis. The direct paired comparisons are imprecise. Individual termination history may help rank outcomes in some cohorts, but adding density did not improve held-out prediction consistently. These results do not establish that density measures remodeling, causes persistence, or predicts an individual patient's clinical course. A qualified clinician has not yet adjudicated the new waveform sample.

The analyses use AF density on a 0–1 scale; the hazard ratios (HRs) below are per 0.10 increase in historical density, adjusted for AF burden and stratified by cohort. An HR below 1 denotes a lower modeled rate of the specified annotated event. All new analyses are exploratory and intervals are 500-patient bootstrap intervals, not multiplicity-adjusted.

## Definitions

For the original index episode, six hours of known rhythm must precede onset; the episode must be ongoing at six minutes. A prior non-AF annotation is not necessarily sinus rhythm.

1. **Any transition:** event at the first annotated non-AF transition after the six-minute landmark.
2. **Sustained 30 seconds, fixed history:** the same index onset and original history; event time is the first non-AF transition subsequently observed for at least 30 seconds. A short interruption followed by AF continues follow-up. If unknown rhythm or the recording boundary interrupts confirmation, censor at the candidate transition. Confirmation occurs 30 seconds after its recorded event time.
3. **Reconstructed history and sustained 30 seconds:** non-AF intervals strictly shorter than 30 seconds and bounded by AF are joined to the adjacent AF runs. The filled interval counts as AF for historical burden and density. Onsets and eligibility are re-extracted, and a separate 30-second confirmation is required for termination. Unknown intervals are never bridged. A gap exactly 30 seconds is a qualifying non-AF interval, not bridged.

Reconstructed episode identity can depend on rhythm observed after an interruption, so this is a retrospective phenotype. A real-time predictor needs an explicitly prospective episode-identification rule. Fixed-history and reconstructed endpoints differ in what is held constant.

## How many episodes survived matching?

| Population | Original eligible episodes / patients | Original density defined | Reconstructed eligible | Reconstructed density defined | Shared onsets with both densities defined |
|---|---:|---:|---:|---:|---:|
| Holter | 618 / 201 | 452 / 106 | 418 / 191 | 252 / 93 | 187 / 78 |
| Vilnius | 116 / 16 | 101 / 11 | 91 / 16 | 73 / 8 | 59 / 8 |

Matching requires the same cohort, recording and exact original/reconstructed onset. A matched population is a selected subset; it does not recover information from episodes whose reconstructed onset changed. In the shared-onset population, the fixed-history and reconstructed 30-second event times and statuses were exactly the same. Historical density changed for 81 of 187 Holter episodes and 37 of 59 Vilnius episodes. The 30-second event time or event status changed relative to any transition for 25 of those 187 Holter episodes and 12 of 59 Vilnius episodes.

## Matched associations: same episodes and patients

| Definition and historical exposure | Holter HR (95% patient-bootstrap interval), 187 episodes / 78 patients | Vilnius HR, 59 episodes / 8 patients |
|---|---:|---:|
| Any transition; original history | 0.894 (0.827–0.981) | 0.918 (0.639–1.168) |
| Sustained 30 seconds; original history | 0.914 (0.837–1.039) | 0.884 (0.548–1.122) |
| Sustained 30 seconds; reconstructed history | 0.903 (0.829–1.021) | 0.883 (0.559–1.119) |

For Holter, the paired change in log-HR from any transition to 30-second cessation was +0.022 (−0.020 to +0.087); the paired change from original to reconstructed history with the endpoint held fixed was −0.012 (−0.037 to +0.013). Both intervals include no difference. It is incorrect to infer a statistically established difference just because one separate HR interval excludes 1 and another does not. Vilnius matched analyses include only eight patients and are unstable.

For context, in all 452 original density-defined Holter episodes, the prior audit estimated 0.946 (0.902–1.004) for any transition and 1.005 (0.903–1.147) for the sustained endpoint. The larger apparent shift in that population and the smaller shift on shared onsets are not contradictory: matching excluded many episodes affected by merging. In the full original density-defined population, time or event status changed for 0/80 IRIDIA, 190/254 LTAFDB, 39/118 SHDB and 30/101 Vilnius episodes. Cohort composition, recording and annotation differences remain possible explanations, not established causes. See [cohort changes](../results/endpoint_change_by_cohort.csv), [paired estimates](../results/matched_paired_contrasts.csv), and the [figure](endpoint_comparison.png).

## Within and between patients

A descriptive Cox decomposition uses each patient's retrospective mean density and each episode's deviation from that mean. Those means include later observations and are not predictors available in real time. For matched Holter episodes with a fixed-history sustained endpoint, the between-patient HR was 0.867 (0.697–1.032) and within-patient HR was 1.002 (0.930–1.136). After reconstructing history, the corresponding HRs were 0.847 (0.662–1.012) and 0.994 (0.927–1.113). Of 78 patients, 34 had measurable within-person density variation; 20 had both a termination and a known non-termination by one hour. These estimates do not establish an effect of changing density within a patient. Vilnius has five patients with variation and only three with both outcome types, so its decomposition is particularly unstable. [All estimates](../results/matched_associations.csv); [support](../results/within_patient_support.csv).

## Prediction after revising the endpoint and prior outcomes

We fitted the existing logistic-hazard model with training-only preprocessing, holding out each Holter cohort in turn and training on all Holter cohorts before retrospective Vilnius assessment. The comparison uses all eligible episodes, including episodes with no prior AF; density is represented with the existing zero-burden indicator. Prior individual-history counts use previously observed reconstructed AF episodes, a confirmed 30-second non-AF termination when confirmation was available before the prediction time, and a non-termination only after the relevant one-hour horizon and the confirmation buffer had elapsed. Unresolved prior outcomes are not called non-terminations. Prediction starts six minutes after the index onset; the one-hour horizon ends at minute 66. A candidate transition just before the horizon needs subsequent observation through as late as minute 66:30 to confirm the outcome. Assigning event time to confirmation rather than onset did not change the one-hour event count in these samples, but this is not general proof of equivalence.

| Held-out cohort; fixed-onset 30-second outcome | Episodes / patients | Conventional-history AUROC | + individual history | + density | Brier, individual history / + density |
|---|---:|---:|---:|---:|---:|
| IRIDIA | 226 / 121 | 0.623 | 0.681 | 0.636 | 0.232 / 0.243 |
| LTAFDB | 255 / 37 | 0.694 | 0.692 | 0.547 | 0.202 / 0.310 |
| SHDB | 137 / 43 | 0.618 | 0.684 | 0.700 | 0.240 / 0.241 |
| Vilnius, retrospective external assessment | 116 / 16 | 0.740 | 0.755 | 0.710 | 0.206 / 0.216 |

AUROC measures ranking; lower Brier score is better. In Vilnius, the fixed-prediction patient-bootstrap change from adding density to individual history was −0.044 (−0.074 to +0.018). This interval resamples held-out patients but does not include model-training uncertainty, and the dataset is small. Calibration estimates, paired changes and the separate reconstructed-episode and shared-onset results are in [prediction_held_out.csv](../results/prediction_held_out.csv); cohort and population changes mean the reconstructed and original rows are not direct population-matched model comparisons. The reconstructed-episode prediction experiment is retrospective, given how merged episodes are identified. These results do not establish a deployable predictor.

## ECG adjudication and limitations

A deterministic, stratified blinded sample was prepared from actual local ECG waveforms: 44 cases across the four cohorts, with 10 seconds before and 70 seconds after each marker. The packet includes 36 changed or unchanged endpoint cases and eight stable-rhythm controls; distinct patients were selected where possible. Markers are blinded as candidates, not asserted to be true transitions. The images and reviewer form are in the private `blinded_review_v2` directory; the patient-linked key is outside that directory. The sample was selected for comparison, so it does not estimate population-level annotation accuracy. **No qualified clinician has completed the review yet.** Until then, the clinical validity of brief transitions and any claim that a particular endpoint is the clinical reference standard remain unresolved. The confirmed AF annotation mapping is 0 = non-AF, 1 = AF.

Censoring at an unconfirmed candidate can depend on subsequent rhythm and recording end; the non-informative censoring assumptions needed for the survival and IPCW analyses have not been established. Additional limitations include exploratory choices made after prior results were known, repeated episodes per patient, cohort differences, potential unmeasured confounding, fixed-prediction rather than full-refitting bootstrap uncertainty for prediction, and the limited overlap of patients and recordings across definitions. The work does not infer causation or a biological mechanism.

## Verification and decision

The original any-transition reconstruction exactly matched event time and event status for all 734 original eligible Holter and Vilnius episodes. On the matched populations, independent lifelines Cox fits agreed with the accelerated point estimates to within 3.9×10⁻⁷. Twelve targeted and inherited tests passed, including exact 30-second boundaries, unknown rhythm, censoring and temporal prior-outcome checks. These checks verify the specified computation, not clinical rhythm correctness. Full details and aggregate result files are in the project directory; all patient-level data remain local. A separate read-only reviewer challenged the code and interpretation; clinical waveform review remains pending and an external independent statistical review is still needed.

The working study should emphasize **endpoint and population dependence of AF-density associations**, with a null-compatible within-patient and incremental prediction result. Preserve the matched analysis and all denominator changes. The proposed clinical reference endpoint remains provisional pending blinded expert review.
