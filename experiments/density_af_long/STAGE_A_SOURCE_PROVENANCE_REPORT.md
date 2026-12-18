# Stage A source provenance — in progress

**Decision: not qualified for Stage B or clinical analysis.** This is a partial technical package, not a study qualification certificate. Amendment 1 permits restricted provenance inspection while synthetic work continues. It does not release eligibility analysis, historical density distributions, future outcomes, or clinical models.

## Source integrity and access

Zenodo record [23921320](https://zenodo.org/records/23921320) is pinned. The December 11 full rehash reported `expected=41 checked=41 rehash=True failures=0`: 39 exact ECG files, `subject_info.xlsx`, and `LICENSE.txt` matched release sizes and MD5 checksums. SHA-256 was also calculated from file bytes. Fresh official metadata and per-file hashes are in `/data/mithunmanivannan/datasets/zenodo_23921320/provenance/`; no raw files or patient-level metadata are included in this repository.

On December 17, the investigator-supplied plain-text clinical-characteristics and medication table was read at the investigator's request to retain it for later study work. Its row-level values were not analyzed for this source-provenance task. The raw workbook, ECG MAT files, and reference annotation arrays were not opened during this audit. This is exposure to clinical metadata and must be reflected in any statement about blinding; it does not authorize outcome analysis. The event is recorded in [ACQUISITION_DEVIATION_LOG.md](ACQUISITION_DEVIATION_LOG.md).

The license file is CC BY-NC-SA 4.0: noncommercial use, attribution when sharing, and share-alike conditions on adapted material. It does not itself grant privacy or institutional ethics clearance. The source reports research ethics approval and participant consent; the investigator must determine local institutional requirements and applicability to this study.

## Structure and source limitations

All 39 files were inventoried as MATLAB v7.3/HDF5. The field registry describes the observed structure and limits of inference. The individual inventory is local only at `/data/mithunmanivannan/datasets/zenodo_23921320/provenance/SOURCE_STRUCTURE_INVENTORY.csv`. Public metadata establish nominal 500 Hz, NaN-filled gaps between joined ECG recordings, and possible ECG noise or electrode-contact loss. The AF-label polarity is empirically confirmed as 0=non-AF/1=AF and is used in the mapped analyses. Separate timing, quality, and rhythm-taxonomy details are recorded in the [source annotation requirements](SOURCE_ANNOTATION_REQUIREMENTS.md); these do not change the confirmed polarity.

`scripts/08_zenodo_v6_adapter.py` refuses real-record conversion for the confirmatory SAP. The synthetic fixture converter tests an artificial fixture; the real-record AF-label polarity is established by the separate viability audit. Task 4 (a reviewed real-record adapter) and the confirmatory source-provenance release gate remain incomplete.

## Synthetic work and remaining risks

The test suite was rerun on December 17, 2026 with `/home/mithunmanivannan/.venv/bin/python -m pytest -q`: 65 passed. Tests include independent HC3 and bounded-coefficient checks, an independent density grid oracle and analytic cases, artificial HDF5 arrays, missing-waveform and quality exclusions, exact edge lengths, out-of-record time, unsigned-index ordering, and fixed-prefix future-input mutations. Full mutation testing through a verified clinical source adapter remains unavailable. Existing interval functions are synthetic utilities, not a qualified clinical source pipeline.

The prespecified 54,000-attempt HC3 run is preserved: 18/27 cells met the 500-passing-replicate requirement; nine setting-2 cells had 17–61 passing replicates and remain uninformative. A separate in-repository SVD replay reproduced all 54,000 gate decisions and the cell summaries to floating-point precision; this is an implementation cross-check, not an external review. A later supplementary top-up used the same generator and gate, but was not part of the frozen run and has no dated SAP amendment. Its pooled point estimates are descriptive only; they do not close the SAP qualification gate. Separate original, supplementary, and pooled tables and a run log are retained. Source-adapter qualification, remaining synthetic checks, external review, and sign-off also remain outstanding.

The two n=20 wild-bootstrap cells originally had 493 valid passing datasets out of 500 attempts. A separately seeded fixed top-up of 50 attempts per cell produced 50 further valid datasets each, giving 543 combined; the combined rejection rates were 5.34% and 6.08%. Results and failures are retained separately in `synthetic_wild_topup_results.csv`; the original shortfall is not erased. Statistical calibration does not establish adequate power for the real cohort.

## Resources

On synthetic histories, the existing exact density calculation at 5,000 runs took about 1.75 seconds and 726 MiB peak process RSS; it forms approximately 12.5 million candidate pairs and scales quadratically. No AF runs were merged to reduce this cost. A sorted exclusion overlay took about 0.007 seconds for 10,000 synthetic intervals and 1,000 exclusions, compared with about 0.81 seconds for the prior nested implementation on the same machine. Its coverage was checked on an independent grid. These timings are indicative only.

The 500-Hz synthetic HDF5 benchmark reads 30,000 samples per chunk (60 seconds); the measured process-wide peak RSS was about 267 MiB and includes Python, imports and earlier allocations. Most synthetic HDF5 chunks were unallocated fill-value chunks, so this does not estimate real compressed-file I/O throughput or memory exactly.

## Remaining before a Stage A release decision

- The AF-label polarity is confirmed as 0=non-AF and 1=AF. Retain that mapping. Separately document unresolved timing, quality, and rhythm-taxonomy details and seek investigator direction where needed. See [SOURCE_ANNOTATION_REQUIREMENTS.md](SOURCE_ANNOTATION_REQUIREMENTS.md).
- Use the confirmed 0/1 AF-label polarity consistently. Complete and independently review the source adapter, including its separate timing, quality, edge, and rhythm-taxonomy handling, before any confirmatory conversion.
- Complete the outstanding checks in `SYNTHETIC_QUALIFICATION_LEDGER.csv`, including expanded-model support and paired-population failure handling. Repeat the synthetic history-mutation checks against the clinical adapter after waveform and quality handling is implemented.
- Finish the requirement-by-requirement source validation ledger, independent review, and permitted artifact checksums. The source-provenance package remains incomplete until those tasks are done.
