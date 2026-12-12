# EP-DENSITY-AF Stage 0 — interim decision report

**Readiness: NO-GO for a patient-level analysis at present.** This is an unfinished source and novelty audit, not a certificate that the full Stage 0 work is complete. LTAFDB is a candidate for further annotation qualification. The other two cohorts have not been shown to supply both verified ectopic beat labels and five minutes of confirmed sinus-context observation. The question may warrant a narrower single-source methods investigation, but two-cohort replication, usable patients and the reliability of sparse-event clustering have not been established. The investigator's approval is required before any outcome-blind feasibility stage.

## Evidence and decisions to date

| Requirement | Current decision | Basis and remaining uncertainty |
| --- | --- | --- |
| Verified atrial/supraventricular ectopy | UNRESOLVED | LTAFDB `.atr` includes `A` and was manually reviewed after automatic processing; post-transition accuracy is not independently established. BUT PDB includes selected expert P-wave annotations but inherits original beat types and is not an independent cohort. SHDB and IRIDIA ectopic morphology support remains unverified. |
| Confirmed sinus identification | UNRESOLVED | IRIDIA identifies the first post-AF sinus beat but not necessarily five continuous minutes. SHDB's unlabeled `(N` includes more than sinus. LTAFDB rhythm labels require source-specific window review. |
| Physiological specificity | LIMITED | The `A` class can be atrial-specific in the native reference; generic S can include nodal origin. No clinical morphology verification has been performed here. |
| Mathematical validity | PASS for specified graph/null | Expectation and variance were independently tested on short enumerated sequences; global and block-conditioned nulls differ. Clinical validity and appropriate exchangeability are not established. |
| Synthetic reliability | LIMITED | Exact null spread and fixed synthetic perturbations show strong K dependence; no validated clinical annotation-error or repeatability model. |
| Internal novelty | LIMITED / still being audited | Existing PMV, recovery and ENTRENCH post-termination short-RR clustering are close. The latter is not verified PAC morphology. No exhaustive codebase review yet. |
| External novelty | LIMITED / still being audited | PAC timing, PAC clusters and AF have been studied. The exact historical-density-to-verified-post-termination-pair estimand has not been established as novel. |
| Patient support | UNKNOWN | Published cohort sizes are not eligible counts. No new patient-level eligibility calculations were performed. |
| Independent replication | LIMITED | Only LTAFDB is currently a candidate reference beat-type source; no second cohort has been qualified. |
| Readiness for final framing | NO-GO | Source-specific beat accuracy, the atrial-bigeminy window rule, useful patient support and clinically defensible measurement precision remain unresolved. |

## Statistic and provisional count recommendation

For 300 beats and lag five, the exact count-preserving null SD of the pair fraction is approximately 0.056 for five ectopic beats, 0.026 for ten, and 0.012 for twenty. With two events, one missed label makes the statistic undefined. A **K≥20 planning sensitivity** would meet an illustrative maximum null SD of 0.02 across the tested 100–750-beat grid; it is not an approved eligibility threshold, clinical standard, repeatability estimate or sufficient condition for valid inference. Its acceptance requires a justified precision goal, real annotation validation and consideration of changing rates and missing beats. See `feasibility/ANALYTIC_NULL_REVIEW.md` and `feasibility/SYNTHETIC_ERROR_REVIEW.md`.

The recommended candidate primary is excess five-beat pair fraction in one uninterrupted valid window, where global and block-conditioned expectations agree. A global count-preserving null redistributes target beats among blocks; a block-count-conditioned null instead fixes each block's target count. They answer different questions and neither handles within-block nonstationarity automatically. Fixed lag in beats also varies in elapsed time with heart rate. Excess clustering does not establish triggered activity or self-excitation.

## Prior work and strongest counterargument

P-wave morphology after AF termination, AF-density-related rhythm recovery, and RR dynamics have already been studied internally. A code-level review found that ENTRENCH-AF also used a post-termination repetitive short-RR proxy. That proxy is not verified PAC morphology and filtered intervals may compress position. Externally, post-cardioversion PAC coupling and supraventricular runs, PAC patterns in paced patients, and ambulatory PAC clusters have been studied. Tieleman and Hobbs provide close precedents for post-cardioversion coupling; Chong evaluated run frequency and duration. Waktare described isolated ectopics, bigeminy, couplets and runs before AF onset, and Lin reported ectopic foci emerging early after cardioversion. A December 2026 van Vreeswijk preprint reports ectopic characteristics associated with later AF after frequency adjustment; it is not peer reviewed and studies a different endpoint. None establishes that the proposed count-conditioned clustering question is novel. See the internal and external ledgers for explicit sources. These facts narrow the potential contribution; the precise proposed pre-onset density and post-termination count-conditioned PAC estimand has not been established as novel.

The strongest argument against proceeding is the combination of **only one currently plausible beat-classified cohort**, uncertain five-minute sinus coverage and PAC label sensitivity, and sparse PAC counts. A large number of ECG beats cannot compensate for few independent patients or an unreliable outcome. Treating a short RR as an atrial ectopic beat would not resolve that problem and is prohibited. The ventricular RR fallback overlaps previous RR physiology and entropy studies and should not be started without investigator approval.

## Status and remaining work

The source capability matrix, codebook, provisional windows, causal and selection considerations, synthetic results and draft outcome-blind protocol are in this directory. Exact initial base commit is `provenance/BASE_COMMIT.txt`. The prior source-label alert is in `provenance/SHDB_SINUS_LABEL_ALERT.md`; no frozen prior analysis was modified.

The internal overlap ledger and external literature review remain incomplete. The synthetic grid does not establish clinical precision; K≥20 is an illustrative convention only. A deliberately clustered synthetic error experiment shows that one false label can materially change the measurement, while realistic error rates and clinical repeatability remain unknown. The Stage 0 deliverable has not met its requirement-by-requirement completion audit; do not initiate the proposed feasibility analysis or patient association model on the basis of this interim report. No real density–ectopy association or patient-level clustering outcome was produced in this investigation.

**Deviation:** A two-sided binomial diagnostic was inadvertently calculated on the synthetic N=300 K=2 random-placement draw. It used no patient data and was not used for a scientific claim or threshold selection. The directive prohibited significance testing; the exact-null comparison and retained simulation results are reported descriptively instead.
