# DENSITY-AF Clinical Endpoint Extension — Final Report

**Directory:** `experiments/density_af_clinical_endpoints/`  
**Status:** Complete. All existing HRS 2027 abstracts, central figures, models, and V1.1 audit outputs remain untouched.

---

## Executive Summary & Answers to the 8 Scientific Decision Questions

1. **Does AF density characterize subsequent 6-h cumulative arrhythmia exposure (`future_af_min_6h`)?**  
   **No — total 6-h cumulative AF exposure is essentially neutral to preceding AF density.** Among `305` episodes (`84` patients) with active AF at the 6-min landmark, complete 6-h follow-up, and defined 6-h pre-onset density, a `+0.10` increase in Charitos density is associated with `+0.27 min` (`p = 0.896`) within patients and `-2.67 min` (`p = 0.663`) between patients (`M1_Burden_Adjusted`), and `-0.60 min` (`p = 0.841`) / `-6.99 min` (`p = 0.375`) after conventional-history adjustment (`M3`; `future_af_exposure_associations.csv`). Bounded fractional-logit regression confirms the null (`beta_W = +0.0072, p = 0.857`; `beta_B = -0.0578, p = 0.584`).

2. **Why doesn't the first-termination association translate into lower future AF burden?**  
   **Because index persistence and subsequent recurrence move in opposite directions and cancel out (`future_af_exposure_associations.csv`):**
   - **Between patients (`+0.10` mean density):** `future_index_rem_min_6h` increases by **`+14.85 min`** (`p = 0.0039`), while `future_recurrent_af_min_6h` decreases by **`-17.52 min`** (`p = 0.0003`), yielding **`-2.67 min`** (`p = 0.663`) in total 6-h exposure (`p_diff = 0.0012` vs `0.00015`).
   - **Within patients (`+0.10` density deviation):** `future_index_rem_min_6h` changes by `-3.76 min` (`p = 0.200`; `-5.69 min`, `p = 0.075` conv-adj), while `future_recurrent_af_min_6h` changes by `+4.03 min` (`p = 0.201`; `+5.09 min`, `p = 0.158` conv-adj), yielding **`+0.27 min`** (`p = 0.896`).
   - **Clinical insight:** First termination alone is a misleading rhythm endpoint (`future_exposure_decomposition.csv`): among `228` episodes (`67` patients) that terminate within `1 h` (`mean index remaining = 15.0 min`), **`61.0%`** still experience `>=50%` (`>=180 min`) AF burden over the next `6 h` (`mean recurrent AF = 207.8 min`, `total mean = 222.8 min`).

3. **Does density distinguish patients with prolonged recurrence (`>1 h`) from patients with durable recovery (`60 min`)?**  
   Only weakly and inconsistently: `Secondary_Prolonged_gt1h_bin` (`beta_W = -0.038, p = 0.157`; `beta_B = -0.012, p = 0.644`) and `Secondary_LandmarkRecov_60m_bin` (`beta_W = +0.002, p = 0.733`; `beta_B = +0.052, p = 0.027`). In offset-landmarked follow-up (`3,400` episodes, `199` patients), `durable_nonaf_60m` is `9.6%` overall (`69.2%` IRIDIA, `20.9%` SHDB, `2.4%` LTAFDB) and `durable_sinus_60m` is `19.9%` in SHDB and `0.9%` in LTAFDB.

4. **Are associations or predictions independent of conventional rhythm-history summaries?**  
   **No.** In direct 6-h exposure prediction (`435` episodes, `162` patients; `future_af_exposure_prediction_metrics.csv`), conventional history (`P2_ConvHistory_Ridge`) reduces LOCO MAE from `122.85 min` (`P1_HistBurdenCarry`) to `99.88 min` (`ΔMAE = -22.97 min`, 95% CI `[-34.75, -12.59]`), and 5-fold CV MAE from `124.26 min` to `89.98 min` (`ΔMAE = -34.28 min`, `[-49.75, -21.25]`). Adding Charitos density (`P3_Conv_Plus_Density`, `P5a`, `P5b`) does **not** improve MAE (`LOCO ΔMAE = +1.09 min` for `P3 vs P2`, `+0.93` for `P5a vs P4`, `+1.41` for `P5b vs P4`).

5. **Are findings maintained outside LTAFDB?**  
   In `EXCL_LTAFDB_6h` (`n = 138`, `53` patients), total 6-h exposure associations remain null (`beta_W = +4.47 min, p = 0.392`; `beta_B = +3.34 min, p = 0.752`), whereas `LTAFDB_Only_6h` (`n = 167`, `31` patients) shows a negative within-patient slope (`-3.55 min, p = 0.0045`).

6. **Is the new endpoint supported by enough independent patients?**  
   **Yes for pooled analysis (`435` episodes, `162` patients; `305` episodes, `84` patients with defined density; `65` patients with within-patient outcome variation)**, passing the `>=50`-patient feasibility screen (`clinical_endpoint_feasibility.csv`), though individual cohorts `SHDB` (`31` pts) and `LTAFDB` (`32` pts) fall below `50` patients alone.

7. **Does an alternating-state multistate model justify its complexity?**  
   **No (rejected per Section 13 stop rule).** Because total 6-h exposure associations are null (`+0.27 / -2.67 min`) and density adds zero predictive value beyond conventional history (`+1.09 min` LOCO MAE), a complex two-state simulation model is not justified.

8. **Does this extension materially improve or replace the frozen HRS 2027 abstract?**  
   **Keep the frozen HRS 2027 abstract (`Within–Between + Timescale + Patient Adaptation`), and incorporate the index-vs-recurrence cancellation insight into the manuscript.** While the clinical insight that early termination (`61.0%` followed by `>=50%` 6-h AF) does not guarantee low subsequent burden is compelling for the manuscript, the null association of AF density with total 6-h exposure (`p >= 0.66`) means replacing the frozen abstract is unwarranted.

---

## Secondary Safety & Trial Discordance Audits

- **Post-AF Pause Feasibility (`post_af_pause_feasibility.csv`):** Only `17` patients (`12` SHDB, `5` LTAFDB) have `RR >= 3.0 s` and `7` patients (`6` SHDB, `1` LTAFDB) have `RR >= 5.0 s` in `[offset - 2s, offset + 60s]` from unverified beat annotations (despite `714` LTAFDB `SBR` tags), failing the `>=20`-patient screen without ECG waveform adjudication.
- **ARC 30-s vs 6-min Discordance (`arc_threshold_discordance_corrected.csv`):** Reconciled cleanly: `26` recordings (`26` patients, `4.15 h` cumulative AF, `median burden = 0.350%`, `max = 2.975%`, `7` recordings `>=1%`) have `>=30 s` AF without reaching `6 min` under `raw_AF_occupancy` (`26` under `harmonized_runs_g0`, `25` under `AF/AFL/AT`).
