# Multiday AF-density reliability

**Status:** exploratory multimetric Zenodo v6 reliability analysis complete for 6–72 h, using the empirically confirmed mapping. Strict long-horizon density reliability is not estimable beyond 24 h and is very imprecise at shorter durations. Relaxed-coverage estimates vary with unknown-time handling.

## Source and mapping

The analysis used the existing 39-record `rhythm_intervals_gap10s.parquet` from the Zenodo v6 viability audit. That timeline uses the empirically confirmed mapping `AF_annotation` 0=non-AF and 1=AF, one-based `QRSindex` at nominal 500 Hz, and the interval between adjacent QRS indices as the label span. NaN labels, NaN ECG overlap, recording edges, and RR intervals over 10 s remain unknown. The confirmed AF-label polarity was checked against RR physiology and a blinded 40-strip ECG sample. Flutter/other atrial rhythm taxonomy, finite noisy non-AF time, and multiday clock drift remain unresolved. All results are retrospective and exploratory.

Windows were fixed at recording start and tiled without overlap. For each duration, only the first adjacent pair of density-defined windows per patient was used; each patient contributed at most one pair. The ICC is one-way random-effects single-measure ICC(1,1). Percentile intervals use 2,000 patient bootstrap draws (seed 20261217). Bland–Altman limits are descriptive. Patient-level windows were stored outside Git.

## Results

| Window | Complete density windows / candidate windows | Patients with adjacent defined pair | Density ICC (95% bootstrap interval) | Spearman | Within-window SD | Difference, second minus first (95% limits of agreement) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 h | 91 / 1,046 | 9 | 0.58 (-0.26, 1.00) | 0.43 | 0.109 | -0.021 (-0.340, 0.298) |
| 12 h | 50 / 514 | 5 | 0.23 (-0.46, 0.54) | 0.00 | 0.035 | 0.009 (-0.099, 0.116) |
| 24 h | 18 / 243 | 1 | Not estimable | — | — | — |
| 48 h | 4 / 111 | 0 | Not estimable | — | — | — |
| 72 h | 1 / 72 | 0 | Not estimable | — | — | — |

Many complete windows had zero or full AF burden, where density is undefined. The counts above therefore include only density-defined complete windows; the code reports coverage-pass, density-defined, and density-equals-one counts separately.

## Coverage-imputation sensitivity

For windows with at least 95% known time, the same unknown intervals were alternatively assigned to non-AF or AF. These are point-imputation sensitivities, not bounds. Density ICCs (patient count) were:

| Window | Unknown assigned non-AF | Unknown assigned AF |
|---:|---:|---:|
| 6 h | 0.39 (21) | 0.39 (34) |
| 12 h | 0.75 (22) | 0.40 (29) |
| 24 h | 0.33 (18) | 0.30 (32) |
| 48 h | 0.67 (16) | 0.38 (30) |
| 72 h | 0.32 (16) | 0.37 (23) |

Intervals are broad: for example, the 95%-coverage 48 h density ICC interval is 0.33–0.86 under unknown-as-non-AF and 0.02–0.65 under unknown-as-AF. At 72 h both intervals include zero. The direction and magnitude are sensitive to the unknown-time assumption, and the sample is small.

## Interpretation

The complete-coverage data support only nine paired patients at 6 h and five at 12 h; there are no complete paired density windows at 48 or 72 h. Therefore this analysis does not establish multiday test–retest reliability. The 95%-coverage imputation results are useful as sensitivity evidence but cannot be used to declare density reliable. Longer windows substantially reduce the available independent pairs, while incomplete time changes the estimate depending on assumed rhythm.

## Expanded independent-block analysis

The first-pair results above use at most one earliest adjacent pair per patient. A second analysis uses **all** non-overlapping blocks beginning at recording time zero and estimates a one-way random-effects, single-measure ICC(1,1) with the unbalanced group-size correction. Patients with at least two eligible blocks contribute to each feature estimate. The 95% intervals use 1,000 participant-cluster bootstrap samples (seed 20261218); blocks are never resampled as independent patients.

The six measures are continuous-time Charitos density, AF burden, beat-indexed Butkuvienė density, Butkuvienė aggregation, AF episode count, and longest-episode share. Butkuvienė measures use the interval-start annotation as the beat label under the established QRS mapping and remain distinct from time-based measures. Zero-AF, continuous-AF, mixed, and insufficient-coverage windows remain separate states; canonical density is undefined for zero- and continuous-AF windows.

### Strict complete coverage: ICC(1,1) [95% patient-bootstrap interval] (patients with ≥2 defined blocks)

| Measure | 6 h | 12 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|---|
| Charitos density | 0.36 [-0.15, 0.53] (18) | 0.46 [-0.00, 0.94] (12) | 0.17 [-1.00, 0.38] (3) | NE | NE |
| AF burden | 0.30 [0.09, 0.42] (36) | 0.28 [0.12, 0.39] (30) | 0.31 [0.11, 0.44] (18) | NE | NE |
| Butkuvienė density | 0.49 [0.06, 0.73] (12) | 0.45 [-0.07, 0.79] (10) | -0.13 [-1.00, 1.00] (3) | NE | NE |
| Butkuvienė aggregation | 0.53 [0.08, 0.73] (12) | 0.42 [-0.26, 0.77] (10) | -0.19 [-1.00, 0.08] (3) | NE | NE |
| Episode count | 0.33 [0.02, 0.51] (36) | 0.41 [0.01, 0.66] (30) | 0.16 [-0.24, 0.99] (18) | NE | NE |
| Longest-episode share | 0.66 [0.34, 0.83] (21) | 0.52 [0.16, 0.74] (14) | 0.22 [-0.68, 0.70] (4) | NE | NE |

The complete-coverage flow was 590/1,046 candidate 6 h blocks, 222/514 at 12 h, 63/243 at 24 h, 11/111 at 48 h, and 4/72 at 72 h. Only 91, 50, 18, 4, and 1 of those blocks, respectively, had mixed AF burden and therefore defined Charitos density. Undefined and saturation counts are in the aggregate flow table. In this sample, burden was not consistently more reliable than density across independent blocks; the estimates are too imprecise to rank the measures confidently.

For the strict all-block Charitos analysis, estimated between-patient and within-patient variances were 0.0089 and 0.0159 at 6 h, and 0.0066 and 0.0076 at 12 h; corresponding within-patient SDs were 0.126 and 0.087. At 24 h only three patients had at least two defined windows (between variance 0.0047; within variance 0.0226), so the decomposition is unstable. On the first adjacent defined pair, Spearman rank correlation was 0.44 for 6 h (9 patients) and 0.00 for 12 h (5 patients). Bland–Altman mean difference (second minus first) and limits were -0.021, [-0.340, 0.298] at 6 h and 0.009, [-0.099, 0.116] at 12 h. The small paired samples and wide limits do not support a stable patient ranking or absolute agreement.

### Unknown-time sensitivity

For the 95%-coverage, no-gap-cap scenario, Charitos ICCs changed with the unknown-state assumption:

| Window | Unknown as non-AF: ICC [95% CI] (patients) | Unknown as AF: ICC [95% CI] (patients) |
|---:|---:|---:|
| 6 h | 0.34 [0.10, 0.52] (29) | 0.33 [0.16, 0.47] (38) |
| 12 h | 0.38 [0.04, 0.58] (28) | 0.35 [0.12, 0.51] (39) |
| 24 h | 0.41 [0.10, 0.61] (23) | 0.48 [0.15, 0.65] (36) |
| 48 h | 0.61 [0.30, 0.82] (19) | 0.36 [0.01, 0.58] (33) |
| 72 h | 0.32 [-0.20, 0.70] (16) | 0.37 [-0.10, 0.67] (23) |

The underlying 95%-coverage 6 h blocks included 202 mixed-state windows under unknown-as-non-AF and 433 under unknown-as-AF; canonical density was undefined in 752 versus 521 blocks. Thus the imputation changes both the measure and its denominator. The two assumptions are point imputations, not bounds.

Requiring the longest contiguous unknown gap to be ≤10 seconds further reduced 95%-coverage windows under unknown-as-non-AF from 954 to 595 at 6 h, from 468 to 226 at 12 h, from 221 to 66 at 24 h, from 100 to 14 at 48 h, and from 64 to 6 at 72 h. The 2- and 3-second restrictions reduced support further. These results are available by coverage threshold and gap cap in the aggregate flow table.

### Reliability conditional on burden and defined-status agreement

For the earliest adjacent pair per patient, burden-stratified Charitos reliability was sparse. Under strict coverage at 6 h, only four patients contributed a pair with mean burden <0.20 and five contributed in the 0.20–0.80 stratum; the corresponding ICC intervals were nearly uninformative. At 12 h, only three patients contributed to the 0.20–0.80 stratum and fewer than three to the low-burden stratum. Relaxed-coverage strata also had wide intervals and changed with imputation. Full patient-bootstrap intervals and pair counts are in `zenodo_reliability_conditional_burden.csv`.

Among adjacent strict windows where both windows passed coverage, the patient-averaged agreement in whether Charitos density was defined was 0.77 (95% CI 0.68–0.85) at 6 h, 0.69 (0.57–0.80) at 12 h, and 0.69 (0.45–0.90) at 24 h. There were only two such pairs at 48 h and none at 72 h. At 48 h, the 95%-coverage agreement was 0.56 (0.40–0.69) when unknown was non-AF and 0.84 (0.73–0.94) when unknown was AF. This status agreement is itself assumption-sensitive.

Aggregate outputs are `zenodo_reliability_multimetric_flow.csv`, `zenodo_reliability_multimetric_summary.csv`, `zenodo_defined_state_agreement.csv`, and `zenodo_reliability_conditional_burden.csv` in `experiments/af_density_longitudinal_phenotype/results/`. Patient-level block values remain outside Git. Reproduction script: `experiments/af_density_longitudinal_phenotype/03_multimetric_independent_window.py`.

This report does not establish that AF density is a reproducible patient-specific trait or a biological minimum monitoring duration. See `MONITORING_DURATION_CONVERGENCE_REPORT.md` for the separate placement and full-record comparison.
