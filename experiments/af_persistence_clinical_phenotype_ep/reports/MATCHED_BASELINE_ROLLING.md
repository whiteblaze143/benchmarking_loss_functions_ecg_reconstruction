# Fixed-baseline and rolling AF history on common targets

The rolling comparison retains episodes with both fixed and rolling density and burden at 95% coverage. It joins the rolling conventional-history manifest by cohort, patient, recording, and exact AF onset, and checks the termination outcome and residual duration. The matched sets contain 150 episodes from 24 patients at 24 hours, 124 from 25 at 48 hours, and 90 from 20 at 72 hours.

The results cover B15–B25 and the paired fixed-burden and rolling-burden adjustments. All scores within a window and validation scheme use the same episodes and folds. Calibration summaries include weighted observed and predicted 60-minute probabilities, their difference, and calibration slope where estimable. The point estimates use the frozen rolling A5 history fields and cutoff-corrected fixed history.

At 48 hours, adding fixed density to rolling A5 plus fixed burden increased AUROC by 0.038 in internal validation and decreased it by 0.055 under cohort holdout. Adding fixed density to rolling A5 plus all fixed conventional features increased AUROC by 0.018 in both validation schemes. Paired intervals use 2,200 patient draws and condition on the original held-out predictions. Invalid draws are counted in the CSV.

## Common target after 72 hours

All three baseline lengths were evaluated on the same 79 episodes from 13 patients, with identical patient-grouped folds. Every target onset was after the 72-hour baseline cutoff.

| Baseline length | AUROC without density | AUROC with density | Brier without density | Brier with density |
| --- | ---: | ---: | ---: | ---: |
| 24 h | 0.633 | 0.634 | 0.283 | 0.286 |
| 48 h | 0.605 | 0.701 | 0.249 | 0.214 |
| 72 h | 0.539 | 0.618 | 0.288 | 0.252 |

On this shared target set, the 48-hour model with density scored above the 72-hour model on AUROC and below it on Brier. This comparison is internal, has 13 patients, and lacks an estimable full equal-cohort validation. For B14, the paired 72-hour minus 48-hour differences were −0.082 AUROC (95% CI −0.235 to +0.060) and +0.039 Brier (−0.009 to +0.097). The 2,200 draws used fixed predictions from the shared patient folds.
