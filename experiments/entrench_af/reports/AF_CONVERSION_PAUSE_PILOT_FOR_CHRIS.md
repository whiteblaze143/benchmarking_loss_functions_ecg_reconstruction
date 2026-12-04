# Proposal for Chris · AF duration and the conversion interval

## What I’d say

> Chris, I want to test whether the same patient has a longer ventricular pause when a longer AF episode ends. We have 73 patients with at least a twofold difference in AF episode duration between candidate conversions in the same Holter. I’d start with 40 ECG strips from 20 patients. Could we agree on how to mark the conversion interval and review the first few strips together?

## The exact question

Among patients with repeated, known-onset AF episodes ending in ECG-confirmed sinus rhythm during the same Holter recording, how much does the ventricular conversion interval change, in milliseconds, per doubling of preceding AF episode duration?

The hypothesis is a positive within-patient association. This is a retrospective paired ECG study. The first batch tests whether the interval can be measured reproducibly.

## The first experiment

1. **Select 20 patients and 40 strips.** Randomly select 10 eligible patients from SHDB-AF and 10 from LTAFDB using a recorded seed. For each patient, choose one recording with a twofold or larger duration contrast and select its shortest and longest qualifying known-onset AF episodes. Select pairs before viewing intervals or waveforms. Keep failed or unreadable strips in the pilot denominator. The audit found 33 candidate patients in SHDB-AF and 40 in LTAFDB.
2. **Prepare ECG strips.** Show all available leads from 15 seconds before to 15 seconds after the annotated boundary. Extend a strip if needed to establish the rhythm. Hide episode duration, pair identity and cohort from the reviewers where practical. Shuffle the strips. An annotation locates the transition for review.
3. **Measure one primary endpoint.** On confirmed direct AF-to-sinus conversions, mark the last QRS during AF and the first sinus-conducted QRS after conversion. The difference is the conversion RR interval in milliseconds. Require a convincing rhythm transition and readable complexes. Flag intervening escape or ectopic beats, pacing, possible AV block, other atrial rhythms and artifact. Keep those cases in the eligibility tally and describe separately. Where the tracing permits, document the first identifiable sinus P wave and its relation to the QRS as a secondary observation.
4. **Use two independent reviewers.** Ask each reviewer to record the rhythm before and after, the two QRS timestamps, eligibility and a reason when indeterminate. Record agreement before consensus. Resolve differing rhythm classifications or interval differences over 50 ms by joint review or a third reader.
5. **Make the expansion decision on measurement quality.** Proposed working targets for Chris to approve are at least 14 of 20 patients retaining both readable and eligible conversions, with at least 6 of 10 from each cohort, and at least 90% of strips that both reviewers deem eligible agreeing within 50 ms. Report counts, timing differences and reasons for exclusion. If the targets are missed, identify whether boundary labels, signal quality or rhythm ambiguity drove the losses before expanding. These are practical pilot targets, not power or clinical cutoffs.

## What we’d do if the pilot works

Apply the locked review rules across the eligible two-cohort pool. Analyze all usable events from patients with repeated conversions using a model with recording fixed effects, log₂ episode duration and patient-clustered confidence intervals. Recording fixed effects restrict the estimate to comparisons within the same Holter and patient. Report the coefficient in ms per doubling and its 95% confidence interval. Show cohort-specific estimates and a one-pair-per-patient sensitivity analysis so frequent converters cannot dominate that check. Estimate whether the remaining sample can answer the question with useful precision before treating the association as a definitive result.

Keep interpretation at the level of **ventricular timing at conversion**. Review of atrial activity can support delayed sinus resumption in individual examples. The design estimates an association among observable direct conversions. Within-person analysis still leaves time-varying influences such as medication timing, sleep and pre-conversion ventricular rate.

**The decision to ask Chris for.** “Does this definition capture the transition you’d want measured, and can we agree on the strip-review rules before I draw the 20 pairs?”

[Feasibility audit and cohort counts](AF_CONVERSION_PAUSE_FEASIBILITY.md)
