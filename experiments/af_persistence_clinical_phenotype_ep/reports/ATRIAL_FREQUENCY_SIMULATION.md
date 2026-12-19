# Atrial frequency measurement on synthetic ECG

Three methods were tested using known QRS locations and 30-second synthetic mixtures. Median QRST subtraction uses a scaled template from morphology-consistent beats. The adaptive version uses RR- and morphology-matched templates within the same window. The T–Q Lomb–Scargle version excludes ventricular intervals and retains the original sample times.

The template methods use an eight-second Hann Welch spectrum with 50% overlap and a 0.125 Hz grid. The T–Q method uses a 0.0625 Hz grid over the retained timestamps. All methods search 3.5–10 Hz and report peak characteristics, ventricular harmonic proximity, and the available sample fraction. Candidate AFR and cycle length are derived from the peak frequency. A dominant peak is not automatically accepted.

The benchmark used 24 mixtures per scenario, with anti-aliased resampling from 500 Hz to 250, 200, 128 and 125 Hz. Scenarios varied amplitude, frequency modulation, RR variability, QRS and T-wave morphology, ectopy and alignment errors, wander, motion, noise and clipping. Three negative controls included slow regular, fast regular, and irregular ventricular activity without an atrial component.

| Method | Atrial-present trials passing provisional checks | Accepted errors >0.5 Hz | Atrial-absent trials passing checks |
| --- | ---: | ---: | ---: |
| Median QRST | 510 / 840 | 0 | 1 / 360 |
| Adaptive QRST | 531 / 840 | 0 | 1 / 360 |
| T–Q Lomb–Scargle | 573 / 840 | 258 | 69 / 360 |

Both QRST template methods had a 0.032 Hz median absolute error in clean 500 Hz mixtures. The median absolute frequency change from 500 Hz was zero across resampling rates in those mixtures, which indicates agreement within the frequency grid in this test. The T–Q method recovered a tone sampled through an irregular mask, but performed poorly with the full ventricular mixture. It also had insufficient retained samples in all 120 fast regular negative-control runs. The output includes scenario-level failures, harmonic selection, QRS-locked residuals and inter-method frequency differences.

These are simulations using known or perturbed synthetic beat locations. The provisional checks still accepted some absent controls. To establish clinical use, the analysis still needs native-data QRS validation, cross-channel and multichannel cancellation, time-varying frequency estimates, blinded quality review, and an independent electrical reference if available. No patient AFR was estimated in this benchmark.
