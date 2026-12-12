# Internal overlap audit — interim

The adjacent work already covers historical density versus AF termination and rhythm recovery, and a separate project covers P-wave morphology after termination. Existing work also tests whether supraventricular and ventricular ectopy confound ventricular RR irregularity. These findings make a generic claim that post-AF electrophysiology or AF density is unexplored untenable.

The specific combination of prior-onset AF density and subsequent count-conditioned, verified ectopic pair organization has not been found in the reports examined so far. This is a preliminary search observation, not proof of novelty. `INTERNAL_RESEARCH_OVERLAP_LEDGER.csv` records the twenty-two investigations and feature groups; source_commit is the repository base inspected, not necessarily the original training or analysis commit. Values labeled reported are prior report claims, not independently recalculated results. Additional V7 investigations and AFR/ventricular feature registries still require individual review.

Most important caution: `SHDB_SINUS_LABEL_ALERT.md` documents a possible conflict between source-specific `(N` semantics and a previous pooled confirmed-sinus mapping. Until traced, do not use a prior pooled confirmed-sinus number as evidence for this proposed study's qualifying population.

Code-level follow-up found a prior post-termination repetitive short-RR proxy in ENTRENCH-AF. It is a direct temporal-pattern precedent but does not establish atrial beat morphology; see `ENTRENCH_PAC_PROXY_AUDIT.md`.

The targeted RR and atrial-fibrillatory-rate follow-up in `RR_AND_AFR_FEATURE_OVERLAP_AUDIT.md` documents an existing three-interval RR turning-point feature, an AFR technical validation and its conflicting sample counts. This strengthens the fallback overlap assessment without establishing that the exact lag-two conditional statistic was studied.

The ledger now separately records the main ambulatory termination, PERSIST-AF, PERSIST-AF V1.1 and measurement-audit reports. `PRIOR_RUN_PROVENANCE_NOTES.md` distinguishes the inspected snapshot from recorded input runs and file-history commits; historical execution commits remain incompletely resolved.

## Search coverage and retracted prior claims

`REPOSITORY_SEARCH_INDEX.csv` records path-level hits for 22 requested term patterns across `experiments/`, top-level `reports/` and `scripts/`, restricted to Python and Markdown and excluding experiment `results/`, directories named `publication_figures` and this investigation; the top-level report and script search excludes `results/`. It is a search index, not evidence that each match was individually audited; binary artifacts, notebooks, other file types, untracked sources and excluded result directories can contain additional work. The generic phrase “serial dependence” also finds unrelated projects. The search adds the AF-DENSITY V4 competing-rhythm detection benchmark to the ledger; that task does not assess the proposed ectopic endpoint.

The prior V7 E01 study examined brief **AF episode** clustering around termination, not PAC-pair clustering. Its original master report contained post-termination predominance and null-model claims that are explicitly retracted in `reports/V7R_retracted_claims.md`. Do not cite the original claim as established. The reconciliation document itself is an existing audit, not a new independent replay performed here. The distinction is relevant because older reports use “clustering” for several different events and time scales.
