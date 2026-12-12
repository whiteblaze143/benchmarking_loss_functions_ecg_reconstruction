# Prior run and source provenance notes

The overlap ledger's `source_commit` column records the repository snapshot inspected for this audit (`b59d2b8e`), **not** the asserted commit at which every historical result was produced. This choice makes the inspected files reproducible but does not recover prior execution lineage. The older analysis results were not rerun here.

- `experiments/af_density_termination/reports/AF_DENSITY_AND_TERMINATION_END_TO_END.md` identifies frozen ENTRENCH input run `run_20261128T042010Z_cc84d8b0`. That suffix is the upstream input run's recorded identifier, not proof of the termination report's executing code revision. Git history identifies `16bb3468` as the last commit affecting this report in the inspected history; this is a file-history fact, not necessarily its run commit.
- `experiments/entrench_af/reports/CLAIM_REGISTRY.md` records run `run_20261128T042010Z_cc84d8b0`, a `Git` field of `a8c7df29`, and a definitions hash. These distinct strings must not be silently equated. The stored run provenance and commit relationship need reconciliation before using either as an exact execution commit.
- PERSIST-AF's `PERSIST_AF_METHODS_PROVENANCE.md` describes a posterior update using prior observed episodes; its report was last changed by commit `273a1e13` according to Git history. The document does not itself establish that this was the executing commit. V1.1 compares posterior updates with a prior-only model on matched targets in its report; those result claims have not been reproduced here.
- `experiments/density_af_measurement_audit/MEASUREMENT_METHODS_PROVENANCE.md` lists SHDB rhythm labels that go beyond those described in the current SHDB source documentation. In particular, source `(N` is a residual unlabeled category, not confirmed sinus; a consolidated list in an earlier report does not establish which SHDB records contain which native labels. See `../provenance/SHDB_SINUS_LABEL_ALERT.md`.

A future definitive audit should match each result to contemporaneous run metadata, scripts and input hashes rather than infer execution provenance from the latest commit modifying a report. No patient-level outputs were opened to create these notes.

## Input identity check

Without decoding patient rows, SHA-256 of the following files under `experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0/` matched all three values in `experiments/af_density_termination/quality_control/input_hashes.json`:

| Relative path | SHA-256 |
| --- | --- |
| `stage1/beat_summary.parquet` | `e1fd5889e02ab4b795010619ec75df609d91de7cdadfb75bbd186ae0414cb1f8` |
| `stage1/rhythm_intervals.parquet` | `9cf970ebfe27b4d61013f834e64350b9ad1856fac9589646f7ab281852430471` |
| `stage2/runs_g0.parquet` | `922242f60fd745d6f5ddeb1fd7df241eefb401e1aa880bbfd9fe0cf55c988700` |

The current `experiments/entrench_af/config/cohorts.yaml` and the source copy archived under `results/reproducibility_freeze_run_20261128T042010Z_cc84d8b0/source/config/cohorts.yaml` both hash to `b1aea38362ce4fa26408638b69fcdd8d3694a590502e54016ca888bcef3404ef`. The configured upstream v5 rhythm manifest hashes to `275a9a9f2241f99e440c41a0e1fcad6030e8fbde361c3896c8e3f2dd8aab5624` at this audit; no independent recorded comparison for that manifest was established. Configured paths name IRIDIA `v1.0.1`, LTAFDB `1.0.0` and an SHDB directory with no version in its name; paths alone do not verify release identity. Both `cc84d8b0` and the registry's `a8c7df29` resolve to actual Git commits, but that fact does not establish which code state executed the run. Matching input hashes establishes byte identity, not accuracy, patient eligibility, source provenance or independent clinical validation.
