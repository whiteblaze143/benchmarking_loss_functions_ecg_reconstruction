# Can longer AF episodes precede longer conversion intervals?

**Verdict.** The frozen data support a waveform feasibility pilot. The strongest starting question is whether, within the same patient, longer known-onset AF episodes are followed by longer ventricular intervals at conversion to sinus rhythm. The readiness of an atrial recovery endpoint depends on whether atrial activity is readable at the transition.

## How many patients can contribute?

I audited the frozen [termination event table](../results/run_20261128T042010Z_cc84d8b0/stage4/events_g0.parquet). The original pool contains 2,346 annotation-defined terminations from 257 patients. Excluding unknown-onset episodes leaves 2,280 events from 229 patients. Of these, 146 patients have at least two events and 130 have at least a twofold duration range. The twofold range is a descriptive feasibility check.

| Cohort | Known-onset terminations | Known-onset terminations labeled sinus or sinus bradycardia | Patients with at least 2 such events | Patients with at least a 2-fold duration range within one recording |
|---|---:|---:|---:|---:|
| SHDB-AF | 458 | 432 | 37 | 33 |
| LTAFDB | 1,508 | 1,156 | 41 | 40 |
| IRIDIA-AF | 314 | Unspecified non-AF after all 314 | Requires waveform review | Requires waveform review |
| Total | 2,280 | 1,588 | 78 | 73 |

The 1,588 candidates come from 109 patients. The counts precede waveform and beat review. LTAFDB contributes 437 eligible events labeled sinus bradycardia. A sensitivity analysis using the strict normal-rhythm label leaves 1,151 events and 70 patients with a twofold duration range within one recording. Make the broader sinus definition primary if reviewers can confirm rhythm reliably, since excluding bradycardia could remove part of the phenomenon being studied.

## What would count as a valid measurement?

- Use the QRS-to-QRS interval straddling the ECG-reviewed AF-to-sinus transition, measured in milliseconds. Verify the transition and both QRS complexes on the waveform. An annotation can land on a beat or differ from the actual rhythm boundary, so use it to retrieve the strip.
- Mark episodes as confirmed AF-to-sinus, another rhythm transition, or indeterminate. Explicitly flag junctional or ventricular escape, pacing, possible AV block, ectopy, continued AF or flutter, missed detections and artifact. An escape beat may end the ventricular pause before sinus activity resumes. Keep the ventricular interval and return of sinus atrial activity as distinct measurements.
- Use a continuous interval as the primary endpoint. Record the return of a clearly identifiable sinus P wave separately where possible. A surface ECG conversion interval is an observed ventricular measure. A diagnosis of sinus node dysfunction or a formal sinus node recovery time requires additional evidence.
- Begin with paired shorter and longer episodes in SHDB-AF and LTAFDB. Include typical and apparently long intervals, and have reviewers assess the strips without knowing the preceding episode duration. Record the readable fraction, disagreements and reasons for exclusion by cohort and duration. Use IRIDIA-AF as an extension if reviewers can reliably resolve its unspecified non-AF label. Preserve pairs at the patient level in the feasibility summary.

## If the pilot works

Estimate the within-patient change in conversion RR per doubling of AF duration using a patient fixed-effect model and patient-clustered uncertainty. Show cohort-specific estimates, a same-recording sensitivity analysis and a patient-level check to see whether frequent converters dominate the result. Consider pre-conversion ventricular rate and time of day as secondary adjustments and specify the role of each before modeling. Report any difference in eligibility by episode length. Use strips to explain the measurement and patient-level pairs to show how much information the study actually has.

## What prior studies leave open

Hocini and colleagues followed patients selected for prolonged termination pauses after ablation. RACE V described bradyarrhythmias detected on continuous monitoring in paroxysmal AF. The candidate contribution here is an episode-level, within-person estimate linking known AF duration to a waveform-reviewed conversion interval in ambulatory recordings. A focused search for prior studies pairing repeated spontaneous conversions within individuals is still needed before making a novelty claim. [Hocini et al.](https://pubmed.ncbi.nlm.nih.gov/12952840/) · [RACE V](https://pmc.ncbi.nlm.nih.gov/articles/PMC10423524/)

## How I’d put it to Chris

> We have 78 patients with at least two known-onset AF episodes ending in a rhythm labeled sinus or sinus bradycardia. In 73, the episode lengths differ by at least twofold within the same Holter. I’d start by asking whether those pairs give us readable, reproducible conversion intervals. If they do, we can test whether longer AF in the same person is followed by a longer interval, and use the ECG to work out which long intervals actually reflect delayed sinus resumption.
