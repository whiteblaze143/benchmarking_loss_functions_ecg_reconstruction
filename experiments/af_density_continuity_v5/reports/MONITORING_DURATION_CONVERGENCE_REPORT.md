# AF-density convergence across monitoring duration

**Status:** exploratory Zenodo analysis complete for 6–144 h. The mapping is the empirically confirmed mapping. This analysis does not establish a universally sufficient monitoring duration or a stable clinical phenotype.

## Design

The 39 mapped ECG timelines were evaluated at 6, 12, 24, 36, 48, 72, 96, 120, and 144 h. Candidate windows began every hour, so placements overlap; they were summarized within patient and were not treated as independent observations. At each duration, every eligible placement was compared with that patient's full-record Charitos density. The full record is a within-patient reference, not a biological gold standard. The analysis reports median absolute error across eligible starts per patient and the median across patients, patient-bootstrap 95% intervals, Spearman correlation of full-record density with median shifted-window density, and within-patient placement range. We also report effective patient count based on each patient's contribution of eligible placements.

Coverage rules were strict complete coverage or at least 95% known time, with unknown time assigned either non-AF or AF. The imputations are separate point assumptions, not bounds. A placement had to meet the coverage rule; the reference had the same rule. The 95% reference density was defined for 36/39 records under either imputation. No strict reference density was defined.

## Results

| Duration | Matched patients, unknown→non-AF | Median patient median absolute error (95% CI) | Spearman: reference vs median shifted-window density (95% CI) | Median within-patient placement range | Effective patients by placement contribution |
|---:|---:|---:|---:|---:|---:|
| 6 h | 35 | 0.201 (0.008, 0.312) | 0.44 (0.08, 0.69) | 0.291 | 34.4 |
| 12 h | 35 | 0.199 (0.022, 0.285) | 0.48 (0.17, 0.73) | 0.090 | 34.3 |
| 24 h | 36 | 0.139 (0.012, 0.240) | 0.54 (0.22, 0.78) | 0.011 | 35.2 |
| 36 h | 36 | 0.112 (0.001, 0.208) | 0.65 (0.33, 0.85) | 0.216 | 35.0 |
| 48 h | 36 | 0.098 (0.001, 0.188) | 0.61 (0.33, 0.82) | 0.144 | 34.7 |
| 72 h | 36 | 0.062 (0.000, 0.149) | 0.85 (0.67, 0.95) | 0.321 | 33.9 |
| 96 h | 35 | 0.031 (0.000, 0.131) | 0.85 (0.65, 0.96) | 0.209 | 31.8 |
| 120 h | 32 | 0.032 (0.001, 0.084) | 0.91 (0.79, 0.97) | 0.032 | 30.4 |
| 144 h | 30 | 0.006 (0.000, 0.039) | 0.97 (0.89, 0.99) | 0.004 | 27.0 |

Under unknown→AF, median patient median absolute error was 0.289 at 6 h, 0.174 at 48 h, and 0.049 at 144 h. Corresponding correlations were 0.46, 0.69, and 0.88; median placement ranges were 0.578, 0.556, and 0.126. The interpretation therefore depends strongly on how unknown time is handled. The full duration-by-sensitivity results, including 99%, 97.22%, and 95% coverage, 10/3/2-second unknown-gap caps, first-window comparisons, state agreement, and bootstrap intervals, are in `experiments/af_density_longitudinal_phenotype/results/zenodo_duration_convergence_multimetric.csv`.

The strict-complete analysis had no eligible full-record reference density at any horizon, so strict duration-error and rank-convergence estimates are not estimable. The output file records this explicitly rather than substituting partial coverage.

## Disjoint-window corroboration

As a separate check on placement overlap, windows were also placed consecutively with no overlap (starts at 0, h, 2h, …). For each patient, the median absolute error across defined disjoint windows was compared with the same 95%-coverage full-record reference. The rank correlation compares the full-record reference with the median of the patient's disjoint-window densities. Under unknown→non-AF:

| Duration | Patients in rank comparison | Defined disjoint windows | Median patient error (95% CI) | Spearman rank correlation | Effective patients by window contribution |
|---:|---:|---:|---:|---:|---:|
| 6 h | 35 | 202 | 0.198 (0.060, 0.281) | 0.40 | 18.8 |
| 12 h | 34 | 151 | 0.214 (0.029, 0.358) | 0.42 | 21.6 |
| 24 h | 34 | 100 | 0.192 (0.030, 0.265) | 0.49 | 23.8 |
| 36 h | 35 | 86 | 0.128 (0.001, 0.198) | 0.61 | 27.6 |
| 48 h | 34 | 65 | 0.118 (0.013, 0.182) | 0.70 | 27.8 |
| 72 h | 33 | 50 | 0.100 (0.019, 0.188) | 0.79 | 29.5 |
| 96 h | 29 | 30 | 0.069 (0.001, 0.183) | 0.76 | 29.0 |
| 120 h | 30 | 31 | 0.036 (0.001, 0.087) | 0.85 | 30.0 |
| 144 h | 29 | 30 | 0.006 (0.000, 0.020) | 0.98 | 29.0 |

Under unknown→AF, disjoint-window median error was 0.267 at 6 h, 0.132 at 48 h, and 0.018 at 144 h; corresponding rank correlations were 0.50, 0.75, and 0.90. The disjoint comparison supports the same broad duration trend, while the estimates remain assumption-dependent. The effective-patient column shows why the 202 six-hour windows cannot be treated as 202 independent participants. Aggregate results for both imputations are in `zenodo_duration_convergence_disjoint.csv`; patient summaries remain outside Git.

## Interpretation and limits

Under both 95% imputations, longer windows generally had lower median error relative to each patient's full-record summary. This trend was not uniform across all intermediate durations or measures of placement sensitivity. At 144 h, fewer patients contributed than to the full-record reference, placements still varied under unknown→AF, and unknown intervals were imputed. These data support the narrow statement that short-window density can differ from the available full-record summary. They do not show that density is a reproducible patient trait, identify an optimal clinical monitoring duration, or validate a risk threshold.

The supplied ECGs were mapped using `AF_annotation` 0=non-AF and 1=AF, one-based `QRSindex` at nominal 500 Hz, with labels assigned between adjacent QRS indices. NaN labels/ECG overlap, recording edges, and RR intervals over 10 seconds remain unknown. Prior checks included RR physiology and a blinded 40-strip sample. AFL/AT taxonomy, some finite noisy non-AF periods, and multiday clock drift remain unresolved. Prior Zenodo outcomes have been examined; these results are exploratory and cannot serve as confirmatory DENSITY-AF-LONG evidence.

Patient-level placement data remain outside Git. Reproduce the aggregate analysis with `experiments/af_density_longitudinal_phenotype/04_multimetric_duration_convergence.py`; its private patient summary is stored under `/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local/`.
