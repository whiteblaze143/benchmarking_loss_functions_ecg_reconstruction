# Future rhythm dynamics feasibility: fixed 0–48 h to 48–96 h

**Status:** outcome-blind feasibility only; no future-outcome model was fit with the empirically confirmed Zenodo AF-label mapping. The 48-hour future AF-burden association was not fitted because the strict complete-coverage analysis had no eligible patients and the imputation sensitivities failed the landmark-rhythm support gate. This is not a confirmatory DENSITY-AF-LONG analysis.

## Question and fixed windows

The planned estimand uses history in [0, 48 h) and future AF burden in [48, 96 h), with AF density, historical AF burden, and rhythm immediately before hour 48 as predictors. Time is measured from the original ECG recording start. No moving landmarks or alternate horizons were used.

## Source mapping and analysis status

The exploratory timeline used the viability-audit mapping: `AF_annotation` 0=non-AF and 1=AF; one-based `QRSindex` at nominal 500 Hz; labels assigned between adjacent QRS indices. NaN labels or ECG overlap, recording edges, and RR intervals over 10 seconds remain unknown. Prior checks included RR physiology and a blinded 40-strip sample. AFL/AT taxonomy, some finite noisy non-AF periods, and multiday clock drift remain unresolved. Prior Zenodo outcomes have been examined, so any future outcome model is retrospective and exploratory.

This run used the mapped interval table to assess window coverage, whether historical density was defined, and whether the design met the prespecified support requirements. It did **not** calculate, summarize, or model future AF burden. Aggregate flow is in `experiments/af_density_longitudinal_phenotype/results/zenodo_future_window_feasibility.csv`; patient-level feasibility rows remain outside Git.

## Feasibility results

| Rhythm handling | Records | History coverage pass | Future coverage pass | Density-defined | Eligible after partial-burden and known-landmark requirements | Landmark AF / non-AF among eligible | Design status |
|---|---:|---:|---:|---:|---:|---:|---|
| Strict complete coverage | 39 | 0 | 6 | 0 | 0 | 0 / 0 | No eligible primary sample |
| At least 95% coverage; unknown as non-AF | 39 | 35 | 35 | 23 | 21 | 1 / 20 | Fails minimum 5 patients in each landmark-rhythm stratum |
| At least 95% coverage; unknown as AF | 39 | 35 | 35 | 38 | 32 | 1 / 31 | Fails minimum 5 patients in each landmark-rhythm stratum |

The two imputation scenarios are separate point-assumption sensitivities, not bounds. Although their four-column design matrices were full rank, the landmark-rhythm support gate failed in both; the strict sample had no estimable density values. Therefore no adjusted coefficient, p-value, or confidence interval is reported. These data do not establish whether early density is associated with later AF burden.

## Interpretation and next status

The fixed-horizon question is not reliably estimable under the strict mapped timeline because no patient had a fully covered 48-hour history with defined partial-burden density. The 95%-coverage sensitivities increase nominal eligibility but leave only one patient in the landmark-AF group, so they cannot support the planned adjusted contrast. Do not change the landmark, pool episodes as independent observations, or select an alternate horizon to obtain a fit.

The confirmatory DENSITY-AF-LONG SAP remains gated by synthetic qualification, independent review, and investigator approval. Any later outcome analysis using these records must be labeled retrospective/exploratory and must preserve the fixed windows and report this feasibility failure.
