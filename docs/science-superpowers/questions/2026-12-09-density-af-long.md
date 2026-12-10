# DENSITY-AF-LONG — Multi-day prognostic validity of AF temporal organization

**Date:** 2026-12-09  
**Version:** Research framing v1.0  
**Status:** Research question approved in discussion; written framing awaiting investigator review. Not a final statistical analysis plan or preregistration.  
**Prior research repository snapshot:** 976dbcded11a06f839e9e718da5efd070965e6ac  
**New data source:** Bacevičius et al., Zenodo v6 (2026-11-03), https://doi.org/10.5281/zenodo.23921320.

## Research question

Among patients with intermittent atrial fibrillation (AF) during extended ambulatory ECG monitoring, is AF density measured during the initial 48 hours associated with cumulative AF exposure over the subsequent 48 hours, conditional on preceding AF burden and rhythm state at the 48-hour landmark?

## Background and motivation

The earlier DENSITY-AF and PERSIST-AF studies in IRIDIA-AF, SHDB-AF and LTAFDB examined short-term episode termination and recurrent exposure. They found measurement-timescale dependence, different retrospective within- and between-patient associations, and no consistent incremental predictive benefit from density beyond conventional rhythm history. These previously observed results motivate, but do not confirm, the present hypothesis. The new cohort offers independent patients and longer monitoring, not clinical outcome follow-up. The scientific decision is whether density merits further investigation as a multi-day rhythm-prognostic measure beyond cumulative AF duration and current rhythm state.

## Hypotheses

- H0: The adjusted difference in future 48-hour AF burden per 0.10 higher historical density is zero.
- H1: The adjusted difference is nonzero (two-sided). The previous termination findings do not justify a directional hypothesis for total future exposure.
- Secondary competing explanation: Any burden-adjusted association may attenuate after adding parsimonious conventional episode-history measures. This is not a causal mediation test.
- Secondary prediction question: Does adding historical density improve patient-independent prediction of future AF exposure over the same model without density? Association and incremental predictive performance are distinct claims.

## Population and unit of analysis

The source comprises 39 patients monitored for approximately 5–8 days (261 patient-days reported by the dataset authors). Reference ECG AF annotations are manually refined in v6. The actual eligible patient count, exposure variability, data coverage and outcome support are unknown and have not been inspected for this framing.

One predetermined observation per independent patient. Time zero is the start of the reference ECG recording. Exposure window [0,48 h); outcome window [48,96 h). No window selection based on future outcomes. No overlap in occupied time. Episodes spanning the landmark contribute only their clipped occupancy to each window. Landmark rhythm is the state observable immediately before the landmark, using information available by that time; exact boundary conventions will be frozen during analysis design.

Primary association population: both windows fully observed with known rhythm, landmark state known, and strictly partial AF occupancy in the exposure window (0 < B < 1). No requirement for future AF, future termination, or future recurrence. Historical zero-AF and continuous-AF patients will be described separately; their density is undefined and will not be assigned arbitrary numerical values. All-eligible burden-only forecasts may be reported separately.

## Key variables and primary estimand

- Historical burden B_minus: reference-annotated occupied AF seconds in [0,48 h) divided by 172800 seconds.
- Historical density D_minus: continuous-time Charitos density computed on that same historical window, using a verified implementation and explicit source annotation semantics.
- Landmark rhythm S: AF versus known non-AF immediately before the 48-hour landmark.
- Outcome B_plus: 100 times reference-annotated AF seconds in [48,96 h) divided by 172800 seconds; units are percentage points of the full outcome window, from 0 to 100.
- Primary estimand: adjusted absolute difference in B_plus (percentage points) per 0.10 higher D_minus, conditional on B_minus and S, in the eligible defined-density population. Multiplying the estimate by 28.8 converts percentage points to minutes of future AF.
- Proposed working model: B_plus = intercept + beta_B * B_minus + beta_D * (D_minus/0.10) + beta_S * S + error. Beta_D is the coefficient of interest. Estimator, uncertainty, diagnostics and bounded-outcome sensitivities remain to be specified before outcome access.
- Secondary covariates: historical AF episode count and duration summaries available by the landmark; exact definitions and complexity limits to be fixed in the SAP. Episodes unfinished at the landmark must not use future durations.
- Clinical metadata (age, sex, comorbidities, medication) provide descriptive context; no routine high-dimensional adjustment in the primary model.
- Secondary descriptive decomposition: future occupied AF attributable to the episode ongoing at the landmark versus later episodes. No causal interpretation.
- Missing observation: unknown ECG time, noise or absent R peaks are not automatically non-AF. Preserve original calendar time and NaN-filled gaps; do not concatenate observed segments. Source annotation validity rules and missingness sensitivity analyses will be prespecified before outcome inspection.

## What counts as an answer

A meaningfully sized, precise adjusted density association supports additional conditional prognostic information about future rhythm exposure, not a causal effect or clinical outcome prediction. Incremental predictive benefit requires paired patient-independent performance comparison against an identical base model without density. Compare historical burden carry-forward, burden plus landmark state, and that model plus density; conventional-history models with and without density are secondary if supported by sample size. Use common eligible patients in paired comparisons; any evaluation within the new cohort is internal validation, not external validation of a 48-hour model.

A near-zero estimate with sufficiently narrow uncertainty can support limited incremental association under this design only if a defensible effect margin is set before analysis. No established clinical minimally important 48-hour burden difference is assumed. A nonsignificant result with wide intervals is inconclusive. Inadequate eligibility, support, or identifiability is a feasibility failure, not evidence against the hypothesis. Do not replace the primary horizon, select subgroups, or modify hypotheses based on outcome results.

## Scope and exclusions

This is one multi-day prognostic association investigation, with constrained secondary predictive evaluation. No new neural models, post hoc horizon search, causal inference, stroke prediction, anticoagulation guidance, treatment efficacy, ablation recurrence, long-term clinical progression, atrial remodeling claims, or assumptions about spontaneous versus treatment-mediated conversion. Temporal reproducibility of density is a separate research question. PPG-derived rhythm detection is outside the scope; use reference ECG annotations only.

## Open questions for prior-work survey and SAP

1. Has density been tested against future non-overlapping multi-day AF burden, including on earlier versions of this dataset?
2. What is known about mathematical coupling of burden, density, episode architecture and landmark rhythm?
3. What published definitions and evidence support the proposed horizon and any meaningful effect margin?
4. Which small-sample regression, uncertainty and internal-validation methods are appropriate with at most 39 patients?
5. How should reference annotation gaps, unknown rhythm, censored episodes and near-saturated density be handled without outcome-driven choices?
6. Does prior work establish a simple persistence forecast as a suitable comparator?

## Governance and self-review

The question, exposure and outcome windows, primary population, unit, two-sided hypothesis and primary adjustment set were approved in discussion. This document records those decisions. Clarifications of half-open time windows, landmark availability and outcome units make the approved estimand operational; final boundary conventions are subject to investigator review.

Self-review: variables are explicitly defined; the null is falsifiable; the patient is the independent unit; association and prediction are separated; unsupported clinical claims and the separate reproducibility study are excluded. Maximum nominal sample size is not treated as achieved eligibility or statistical power. No new patient-level Zenodo outcomes were accessed, downloaded, profiled or modeled in preparing this document.

Next gate: investigator reviews this written framing. Only after approval, survey prior work, then design and preregister the statistical analysis, including feasibility/precision thresholds, missingness rules and all decision criteria. Do not inspect new outcome data before those steps are complete.
