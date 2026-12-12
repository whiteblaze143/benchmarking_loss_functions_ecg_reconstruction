# Internal overlap audit — interim

The adjacent work already covers historical density versus AF termination and rhythm recovery, and a separate project covers P-wave morphology after termination. Existing work also tests whether supraventricular and ventricular ectopy confound ventricular RR irregularity. These findings make a generic claim that post-AF electrophysiology or AF density is unexplored untenable.

The specific combination of prior-onset AF density and subsequent count-conditioned, verified ectopic pair organization has not been found in the reports examined so far. This is a preliminary search observation, not proof of novelty. `INTERNAL_RESEARCH_OVERLAP_LEDGER.csv` records the twenty investigations and feature groups; source_commit is the repository base inspected, not necessarily the original training or analysis commit. Values labeled reported are prior report claims, not independently recalculated results. Additional V7 investigations and AFR/ventricular feature registries still require individual review.

Most important caution: `SHDB_SINUS_LABEL_ALERT.md` documents a possible conflict between source-specific `(N` semantics and a previous pooled confirmed-sinus mapping. Until traced, do not use a prior pooled confirmed-sinus number as evidence for this proposed study's qualifying population.

Code-level follow-up found a prior post-termination repetitive short-RR proxy in ENTRENCH-AF. It is a direct temporal-pattern precedent but does not establish atrial beat morphology; see `ENTRENCH_PAC_PROXY_AUDIT.md`.

The targeted RR and atrial-fibrillatory-rate follow-up in `RR_AND_AFR_FEATURE_OVERLAP_AUDIT.md` documents an existing three-interval RR turning-point feature, an AFR technical validation and its conflicting sample counts. This strengthens the fallback overlap assessment without establishing that the exact lag-two conditional statistic was studied.

The ledger now separately records the main ambulatory termination, PERSIST-AF, PERSIST-AF V1.1 and measurement-audit reports. `PRIOR_RUN_PROVENANCE_NOTES.md` distinguishes the inspected snapshot from recorded input runs and file-history commits; historical execution commits remain incompletely resolved.
