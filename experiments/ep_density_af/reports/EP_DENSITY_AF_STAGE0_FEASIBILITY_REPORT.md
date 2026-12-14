# EP-DENSITY-AF Stage 0 — Electrophysiological Feasibility and Scientific Novelty Report

**Overall Readiness Decision: `NO-GO` for the proposed multi-cohort investigation (`CONDITIONAL GO` only if narrowed to a single-cohort LTAFDB exploratory study after post-termination `A`-label and `(AB` audit).**

This Stage 0 audit establishes source-level annotation capabilities across IRIDIA-AF, SHDB-AF, and LTAFDB, mathematical validity and sparse-event reliability of the proposed clustering statistic $C_L$, internal repository overlap, and external literature novelty. **No patient-level ectopic outcomes, density–ectopy correlations, significance tests, or predictive models were run**, and DENSITY-AF-LONG remains suspended.

---

## 1. Stage 0 Decision Matrix

| Requirement | Decision | Basis & Evidence |
| --- | --- | --- |
| Verified supraventricular ectopic annotations | **FAIL (multi-cohort) / UNRESOLVED (LTAFDB post-AF accuracy)** | Local schema inspection (`provenance/LOCAL_TECHNICAL_SCHEMA_INVENTORY.json`) confirms **SHDB-AF** (`128 .qrs`, `98 .atr`) has only `N` in `.qrs` and `"` rhythm markers in `.atr` (zero `A`/`S`/`J`/`V` beat labels), and **IRIDIA-AF** (`iridia-af-records-v1.0.1.zip`) has only AF onset/offset and RR/ECG HDF5 files. Only **LTAFDB** (`84 .atr`) contains beat-level `A`, `V`, `N`, `Q` labels; post-termination `A` accuracy and `(AB` handling remain unverified. |
| Confirmed sinus-rhythm identification | **FAIL (IRIDIA, SHDB) / PASS-CONDITIONAL (LTAFDB)** | **SHDB-AF** `(N` includes unlabeled non-AF rhythms (`SHDB_SINUS_LABEL_ALERT.md`); **IRIDIA-AF** marks only the first post-AF sinus beat, not 5 continuous minutes. **LTAFDB** explicitly distinguishes `(N` (normal sinus) and `(SBR` (sinus bradycardia) from `(AB`, `(SVTA`, `(B`, `(T`, `(VT`, `(IVR`. |
| Physiological specificity | **LIMITED** | LTAFDB `A` is atrial-specific in the native table, but clinical morphology sensitivity immediately post-AF termination is unverified; short-RR surrogates (used in `entrench_af`) are prohibited. |
| Mathematical validity of clustering statistic | **PASS** | $Q_L$, exact count-preserving null $\mathbb{E}_0[Q_L]$, and $C_L = Q_L - \mathbb{E}_0[Q_L]$ verified against exhaustive enumeration and independent permutations (`33/33` pytest tests pass). |
| Synthetic measurement reliability | **LIMITED** | Null SD at $N=300, L=5$ is `0.056` at $K=5$, `0.026` at $K=10$, and `0.012` at $K=20$. One missed/false label at $K=2$ makes $C_L$ undefined or flips it sharply (`feasibility/SYNTHETIC_ERROR_REVIEW.md`). |
| Novelty relative to existing repository work | **LIMITED** | `INTERNAL_RESEARCH_OVERLAP_LEDGER.csv` (23 entries) shows PMV, V2.2 60m recovery, and `ENTRENCH-AF` (`06_markers_post_termination.py`, which used an RR-ratio PAC proxy `RR < 0.80 * median_5`) already studied post-termination dynamics. Count-conditioned verified-PAC clustering $C_L$ has not been run, but ventricular RR fallback (`Corr(RR_t, RR_{t-2} | RR_{t-1})`) strongly overlaps `V7-E02` and `af_density/rr_features.py`. |
| Novelty relative to external literature | **LIMITED** | `EXTERNAL_LITERATURE_EVIDENCE_LEDGER.csv` (18 papers) documents post-cardioversion PAC coupling/runs (Tieleman 1998, Hobbs 2000, Lin 2001, Chong 2006, Poci 2008), pre-AF ectopy patterns (Waktare 2001, Jensen 2004, Hwang 2024), and frequency-adjusted PAC risk (van Vreeswijk 2025/2026). The exact pre-onset AF density → post-termination count-conditioned $C_L$ estimand has not been directly published, though Daghlas & Marcus (2026) frame the broader biological-signal question. |
| Structural patient-support feasibility | **UNKNOWN** | With SHDB-AF and IRIDIA-AF disqualified for verified PACs + 5-min sinus, only LTAFDB (`84` records) remains; eligible patient count with `K >= 20` verified `A` beats in 5-min post-termination sinus is unknown until an outcome-blind Stage 3 audit. |
| Potential for independent replication | **LIMITED / FAIL (within existing cohorts)** | Only 1 of 3 cohorts (LTAFDB) has verified beat-level `A` labels and explicit sinus rhythm; independent two-cohort replication is not possible within the existing IRIDIA/SHDB/LTAFDB trio. |
| Readiness for final research framing | **NO-GO** | Primary multi-cohort study cannot proceed as framed. Requires investigator decision: abandon, or narrow to a single-cohort LTAFDB exploratory methods audit after verifying post-AF `A` accuracy and `(AB` rules. |

---

## 2. Ten Required Stopping-Point Items

1. **Exact Git Commit:** Base commit recorded in `provenance/BASE_COMMIT.txt`; Stage 0 finalization commit recorded in git log upon completion of this report.
2. **Annotation Capabilities by Cohort (`provenance/LOCAL_TECHNICAL_SCHEMA_INVENTORY.json`, `provenance/COHORT_ANNOTATION_CAPABILITY_MATRIX.csv`):**
   - **LTAFDB (`84` records, `128 Hz`):** `.atr` contains beat-level `['"', '+', 'A', 'N', 'Q', 'V']` and rhythm/technical markers `['(AB', '(AFIB', '(B', '(IVR', '(N', '(SBR', '(SVTA', '(T', '(VT', 'M', 'MB', 'MISSB', 'PSE']`.
   - **SHDB-AF (`128` `.hea`/`.qrs`, `98` `.atr`, `200 Hz`):** `.atr` has only `"` rhythm markers (`(AB`, `(AFIB`, `(AFL`, `(AT`, `(N`, `(NOD`, `(PAT`); `.qrs` has only `N` (unaudited automated QRS). No `A`/`S`/`J`/`V` beat labels; `(N` is not confirmed sinus.
   - **IRIDIA-AF (`167` records, `200 Hz`):** Archive contains `ecg`/`rr` HDF5 and AF onset/offset CSVs only; no beat-type morphology or 5-min confirmed sinus labels.
3. **Datasets Potentially Supporting the Primary Question:** **LTAFDB only** (single-cohort candidate, contingent on verifying post-termination `A` accuracy and `(AB` handling). SHDB-AF and IRIDIA-AF are disqualified for the primary PAC-clustering endpoint.
4. **Mathematical Defensibility of $C_L$:** **Yes** (`PASS`). $Q_L$, $\mathbb{E}_0[Q_L]$, and $C_L$ are mathematically sound, verified against exhaustive enumeration and independent permutations, and preserve calendar/block structure without concatenating across gaps. However, $C_L$ remains sensitive to nonstationarity (changing heart rate or local ectopic intensity) and heart-rate scaling of a fixed beat lag $L=5$.
5. **Minimum Ectopic-Count Recommendation from Synthetic Validation:** **`K >= 20` verified target ectopic beats** within the eligible window (meeting an illustrative null SD $\le 0.02$ across $N \in [100, 750]$; `0.012` at $N=300, L=5$). Below $K=10$, variance rises sharply (`0.056` at $K=5$), and at $K=2$ a single missed beat makes $C_L$ undefined. This is a planning threshold, not a clinical standard.
6. **Relevant Previously Completed Investigations:** `ENTRENCH-AF` (`experiments/entrench_af/scripts/06_markers_post_termination.py`, post-termination short-RR PAC proxy `RR < 0.80 * median_5` and repetitive `>=3 in 24` proxy), `PMV` (`experiments/pmv_temporal_specificity`), `TRANSITION-V2.2` (`60m` recovery), and `V7-E02` / `af_density/rr_features.py` (which overlap the ventricular RR fallback).
7. **Closest External Publications:** Tieleman et al. (*JACC* 1998) & Hobbs et al. (*Circulation* 2000) on post-cardioversion PAC coupling; Chong et al. (*Europace* 2006) & Poci et al. (*Clin Cardiol* 2008) on post-cardioversion PAC runs; Waktare et al. (*EHJ* 2001) & Jensen et al. (*PACE* 2004) on pre-AF PAC clustering; Hwang et al. (*Heart Rhythm* 2024) on ambulatory PAC clusters; van Vreeswijk et al. (*Europace* 2025 / *medRxiv* 2026) on frequency-adjusted PAC features; Daghlas & Marcus (*J Cardiovasc Aging* 2026) on AF density as biological signal vs. prognostic tool.
8. **Strongest Remaining Scientific Gap / Argument Against Proceeding:** Only **one** cohort (LTAFDB) has beat-level `A` labels and explicit sinus rhythm, eliminating independent multi-cohort replication; furthermore, requiring 5 minutes of post-termination sinus rhythm with `K >= 20` verified `A` beats will severely restrict eligible patient counts and introduce strong selection bias toward non-immediately-recurring episodes.
9. **Recommendation:** **`NO-GO` for the multi-cohort EP-DENSITY-AF study as originally framed.** Do not force SHDB-AF or IRIDIA-AF into a surrogate RR-based PAC analysis, and do not pivot to the ventricular RR fallback (which duplicates prior RR/entropy work). Only consider a narrowed, single-cohort **LTAFDB** outcome-blind feasibility check if the investigator explicitly approves restricting the study to LTAFDB and auditing post-termination `A`-label quality first.
10. **Unresolved Limitations:** Post-termination `A`-label sensitivity/specificity in LTAFDB `.atr`, `(AB` (atrial bigeminy) inclusion/exclusion semantics, actual LTAFDB patient count meeting `K >= 20` in 5-min post-AF sinus, and lack of a second beat-annotated external cohort.

---

## 3. Verification & Restrictions Compliance
- **Tests:** `pytest tests -q` -> **33 passed** (`0` failed).
- **Checksums:** `sha256sum -c SHA256SUMS` -> all files `OK`.
- **Restrictions:** Zero patient-level ectopic outcomes, density–ectopy correlations, scatterplots, significance tests, or ectopic detectors were run or trained. DENSITY-AF-LONG and Zenodo v6 recordings were not accessed.
