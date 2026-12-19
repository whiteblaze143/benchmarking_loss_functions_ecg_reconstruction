# Clinical and medication sensitivity of AF density associations

The rolling and fixed-baseline Cox models use matching-window AF burden and evaluate clinical adjustment within each cohort. Each adjusted model is compared with a density-and-burden reference refit on its own complete-case episodes. The tables report patient as well as episode counts, two penalties, and patient-clustered uncertainty as a diagnostic. The endpoint is the annotated AF-to-non-AF transition.

The clinical arms cover age and sex, BMI, heart failure, prior AF history when verified, pre-Holter echocardiography, prior ablation, documented rhythm- and rate-related medications, hypertension, conventional episode history, and resolved prior outcomes. Covariates unavailable in a cohort stay missing. The compact clinical model adds age, sex and both medication listing indicators to the reference. The fixed-baseline duration feature uses completed, confirmed prior runs.

## Zenodo 48-hour samples

The table reports the log hazard ratio per 0.1 higher density, using the 0.05 penalty. Negative values indicate a lower estimated termination hazard.

| Analysis | Adjustment | Episodes / patients | Matched reference | Adjusted estimate |
| --- | --- | ---: | ---: | ---: |
| Rolling | Age, sex and rhythm-control listing | 136 / 16 | −0.147 | −0.181 |
| Rolling | Same model, conservative listing status | 102 / 13 | −0.196 | −0.202 |
| Fixed baseline | Age, sex and rhythm-control listing | 101 / 11 | −0.113 | −0.188 |
| Fixed baseline | Same model, conservative listing status | 87 / 10 | −0.106 | −0.184 |

The conservative analysis retains positive listings and drops records with incomplete medication information when no positive rhythm-control listing was found. The estimates stayed negative after adding the listing indicator in these small samples.

After excluding explicit as-needed or rhythm-restoration listings, the rolling estimate changed from −0.147 to −0.150 and the fixed-baseline estimate from −0.113 to −0.304. The fixed-baseline group without a documented rhythm-control listing comprised only two patients, so the analysis did not report a fitted subgroup estimate. The subgroup table also reports patient-weighted summaries of density, burden, episode count and duration features, and smoothed prior outcomes.

The listed medications are retrospective context. The data do not establish administration or individual episode treatment, and these models do not estimate treatment effects. Dose-response analyses, clinical predictive validation, added electrophysiology covariates, and clinical model refitting uncertainty remain pending. Sparse strata and the larger adjusted models remain exploratory.
