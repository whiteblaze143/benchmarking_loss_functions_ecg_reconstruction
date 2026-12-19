# Statistical quality assurance and completion audit

All reference results and new analyses were evaluated as post-hoc exploratory extensions. Tests use independently constructed synthetic timelines, known data-generating coefficients and current locked cohort summaries. The test suite is in `tests/test_final_clinical.py`.

| Requirement | Verification evidence |
|---|---|
| Historical cohort reproduction | 734 independently reconstructed episodes matched observed duration, outcome, density and burden exactly; 349 Holter recordings, 329 monitored patients, 10,981.8 hours. `cohort_reconstruction_parity.csv` |
| Six-minute eligibility and exact endpoints | Synthetic duration 359, 360, 361 seconds and event by onset minute 60/66. Censoring at missing rhythm or record boundary. |
| Historical window and prior duration | Index excluded, prior short AF included, clipping at window boundary; observed preceding duration remains full measured span. |
| Density measurement | Zero and continuous AF are undefined; isolated interval translation and time-reversal invariant; analytical known examples, longest-share squared lower bound. |
| Matched populations, coverage and missingness | 138 exact six-/24-hour Vilnius episodes, same event and time. 15 lengths × 5 coverage × 6 gap caps × 5 assignments × 6 cohort/pooled populations. Unknown gaps never bridged by confirmed non-AF merging. |
| Patient resampling and paired differences | All episode rows per chosen patient; unique bootstrap duplicate clusters, deterministic resamples; 5,000 complete refits per population. Probability and ratio point contrasts checked against curve exports. |
| Cox scaling and independent probability computation | Accelerated Efron partial likelihood and Breslow baseline tested against lifelines point coefficients, capped fits, baseline survival and standardized probabilities. Direct survival evaluation at forced density used as independent check. |
| Outcome orientation, leakage and paired validation | Earlier outcomes only, chronological truncation fixture, patient-disjoint Holter/Zenodo partitions, identical arm folds; IPCW synthetic early-censor and event-positive orientation; calibration slope/intercept simulation. |
| Restricted mean duration | Analytical one- and two-event Kaplan–Meier integral tests. |
| Synthetic effects | Simulated null, burden-only, density-only, between-only, opposite within/between, high-contribution influence, early right censoring and negative duration dependence; left-truncated Weibull frailty shape and density effect recovery. |
| Public output privacy and figure counts | Aggregate-only CSV schema, no private Parquet files in branch, all plotted paths enumerated, RGB 300 dpi and editable PDF/SVG, heatmap counts reconcile to 452/101. |
| HRS format | All six text bodies and captions measured against 2,500/1,940 characters with all five headers. |
| Locked integrity | Prior tracked paths have no diff against `bfa51e5a`; source checkpoints verified. One inherited report checksum and three ignored regenerated `.pyc` cache checksums differ from historic lists, with the baseline unchanged. |

## Detected failures and corrections

- Landmark timestamp equality initially failed due to binary floating point representation. A 1 ns equality tolerance verifies the unchanged 360-second landmark, and the full suite passed.
- The first duration heatmap clipped floating-point values infinitesimally above 1 from the display bins, omitting 30 Holter and four Vilnius episodes. Clipping to the mathematical display domain and using exact histogram edge conventions restored all 452 and 101 episodes. The analysis features and fitted models were unchanged.
- One very sparse Vilnius dynamic bootstrap produced an invalid probability; the log-cumulative-hazard calculation and finite-result check resolved the numerical issue and the valid replicate count is explicit (999/1,000 at the 30-minute landmark).
- The first matched internal M17 refits failed because PyTorch autograd cannot use fork-based multiprocessing after prior parent-process training. A reproduction identified the runtime error. The refit workflow now initializes models in spawned worker processes. The final bootstrap export records valid and failed draws.
- The original sequential temporal grid was replaced by parallel deterministic reconstruction and cached identical point fits. The entire grid was recomputed, and every specified feasibility and missingness sensitivity combination is present.

## Residual limitations

Sparse long-window or late-landmark models are marked unsupported by prespecified feasibility rules. Some exploratory significance tests use approximate bootstrap-standard-error Wald p-values with Holm correction, while paired percentile intervals and common-intersection simultaneous bands provide complementary uncertainty. The external cohort is small and previously examined. The original commented Word attachment could not be located, and the Google Docs draft returned no threads. All four verbatim comments in the objective are addressed. The separately named local Spitaler PDF could not be located; publisher-indexed methods, outcome, reconstruction and statistical sections were reviewed and cited. Author review of the clinical abstract and figure remains necessary before HRS submission.

## Source availability recheck

A follow-up search of the available attachment references, local project file names and connected Google Drive found the Google Docs abstract and its visible text but did not locate the original commented Word file or `spitalter2026.pdf`. The publisher's PDF endpoint returned HTTP 403 when accessed from the workspace. The publisher-indexed study methods and results were reviewed as recorded in the duration-dependence report. The four reviewer comments reproduced in the objective have responses, but completeness against any additional Word comments cannot be established without the original file. The full PDF review likewise remains open.
