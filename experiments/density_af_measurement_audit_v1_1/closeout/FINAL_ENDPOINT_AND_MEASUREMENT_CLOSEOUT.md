# DENSITY-AF Final Closeout — Upstream Endpoint and Measurement Verification

**Closeout Directory:** `experiments/density_af_measurement_audit_v1_1/closeout/`  
**Preservation:** All upstream experiments and prior V1.0/V1.1 audit deliverables remain untouched.

---

## 1. Canonical Rhythm Provenance (`02_harmonize_runs.py` & `stage2/reconciliation_v5_to_g0.csv`)

- **Exact upstream harmonization rule (`annotation_merge_beats = 5`, `min_run_beats = 5`):**  
  - **IRIDIA-AF** (no reference beat annotations): `388` canonical AF intervals -> `0` merged, `0` dropped -> `388` retained (`runs_g0`).  
  - **LTAFDB** (`wfdb` `.atr` beats): `7,358` canonical AF intervals -> `3,001` merged (`< 5` intervening non-AF beats), `1,071` dropped (`< 5` AF beats) -> `3,286` retained.  
  - **SHDB-AF** (`wfdb` `.qrs`/`.atr` beats): `794` canonical AF intervals -> `43` merged (`< 5` intervening non-AF beats), `0` dropped -> `751` retained.  
  - **Total:** `8,540` canonical AF intervals -> `3,044` merged + `1,071` dropped -> `4,425` harmonized runs (`4,337` known-onset).  
  - **Raw occupied vs elapsed harmonized AF duration:** `3,094.64 h` (`af_only_hours`) vs `3,097.48 h` (`merged_span_hours`; `+2.84 h` of bridged `< 5`-beat non-AF interruptions).
- **Correction to V1.0/V1.1 narrative:** The `8,540 -> 4,425` difference is **beat-based** (`< 5` intervening non-AF beats merged and `< 5`-beat AF runs dropped in LTAFDB/SHDB only, while IRIDIA retains native intervals), NOT uniform `1–2 s` gap coalescing.
- **Reconciliation of `620 -> 618`:** Among `800` known-onset `> 6 min` runs, `620` have `onset_sec >= 21,600 s`. Two LTAFDB episodes (`LTAFDB:26:ltafdb_26_run_0005` at `21,765.43 s` and `LTAFDB:64:ltafdb_64_run_0000` at `67,947.42 s`) have initial `unknown` intervals (`[0, 487.41 s)` and `[0, 67,945.15 s)`), leaving `< 21,600 s` of known pre-onset timeline (`full_6h_preonset == False`), yielding the exact `618` primary episodes.

---

## 2. Primary (`618`) & Sustained-Spell Endpoint / Landmark Validity

Exported row-level tables: `primary_618_endpoint_validity.csv`, `sustained_spells_endpoint_validity.csv`, and `endpoint_validity_summary.csv`.

- **Zero false terminations at `unknown` boundaries:** Across all `559` terminated episodes in `primary_618`, **`0` episodes** have `adjacent_post_offset_rhythm == 'unknown'` (`559/559` transition immediately to `nonAF`). Similarly, `0` terminated sustained spells (`30 s, 60 s, 300 s`) transition immediately to `unknown`. Thus, the `(after["rhythm"] == "unknown").all()` check in `02_harmonize_runs.py` caused **zero** invalid termination labels in `primary_618`.
- **Landmark rhythm state (`onset_sec + 360 s`):**
  - `primary_618`: `615/618` (`99.5%`) are in annotated `AF` at the 6-min landmark; `3/618` (`0.5%`) fall inside `< 5`-beat bridged `nonAF` interruptions. Because `0/559` terminations are invalid and `99.5%` of landmarks are in `AF`, the primary V1.1 estimates (`HR_W = 1.076`, `HR_B = 0.844`, `LOCO AUROC = 0.714 vs 0.669`) are **preserved unchanged**.
  - `sustained_spell_30s` (`417` spells): `412` `AF`, `5` `nonAF` at landmark.
  - `sustained_spell_60s` (`396` spells): `375` `AF`, `21` `nonAF` at landmark.
  - `sustained_spell_300s` (`379` spells): `316` `AF`, `63` `nonAF` at landmark (reflecting spells that permit `< 5 min` non-AF interruptions rather than continuous AF).

---

## 3. Final Timescale Verification (`261` Identical Episodes, `61` Identical Patients)

Exported table: `timescale_raw_vs_harmonized_261.csv`. Both `raw_occupancy` and `harmonized_runs` (`runs_g0`) produce closely aligned timescale gradients on the exact same `261` episodes (`243` terminations):

| Lookback | `raw_occupancy` `HR_W` (95% CI, p) | `harmonized_runs` `HR_W` (95% CI, p) | `raw_occupancy` `HR_B` (95% CI, p) |
| --- | --- | --- | --- |
| `30 m` | `0.989` (`0.913–1.072`, `0.794`) | `0.985` (`0.912–1.063`, `0.693`) | `0.840` (`0.785–0.900`, `6.1e-7`) |
| `1 h` | `0.964` (`0.898–1.034`, `0.299`) | `0.972` (`0.905–1.043`, `0.428`) | `0.846` (`0.790–0.907`, `2.0e-6`) |
| `3 h` | `1.031` (`0.978–1.086`, `0.254`) | `1.017` (`0.951–1.087`, `0.622`) | `0.876` (`0.822–0.933`, `3.6e-5`) |
| `6 h` | `1.114` (`1.049–1.183`, `0.0004`) | `1.136` (`1.073–1.204`, `1.3e-5`) | `0.904` (`0.830–0.984`, `0.020`) |
| `12 h` | `1.165` (`1.060–1.280`, `0.0016`) | `1.151` (`1.052–1.259`, `0.0022`) | `0.900` (`0.817–0.992`, `0.033`) |

- **Paired patient-bootstrap contrasts (`1,000` replicates):**
  - `raw_occupancy` (Burden-adj): `6h - 1h`: observed `+0.1449`, bootstrap mean `+0.1514` (`[+0.0419, +0.2429]`, `n_ok = 1000/1000`); `12h - 1h`: observed `+0.1896`, bootstrap mean `+0.1950` (`[+0.0574, +0.3289]`, `n_ok = 1000/1000`).
  - `raw_occupancy` (Conv-history-adj): `6h - 1h`: observed `+0.1587`, bootstrap mean `+0.1806` (`[+0.0163, +0.3305]`, `n_ok = 1000/1000`); `12h - 1h`: observed `+0.1916`, bootstrap mean `+0.2047` (`[+0.0378, +0.3560]`, `n_ok = 1000/1000`).
  - `harmonized_runs` (Burden-adj): `6h - 1h`: observed `+0.1566`, bootstrap mean `+0.1636` (`[+0.0655, +0.2485]`, `n_ok = 1000/1000`); `12h - 1h`: observed `+0.1691`, bootstrap mean `+0.1759` (`[+0.0489, +0.3029]`, `n_ok = 1000/1000`). *(Note: Conv-history-adj on `harmonized_runs` failed convergence in `989–991/1000` replicates due to `longest_share == 1.0` collinearity with `log_runs` at `1 h`.)*

---

## 4. Statistical Housekeeping

- **Butkuvienė continuous-time numerical integration convergence (`butkuviene_grid_convergence.csv`):** Across `50` representative histories, `n_grid = 401` matches `n_grid = 1601` to median `2.03e-6` (`max = 3.60e-4`).
- **Optimizer gradient diagnostics (`optimizer_and_ci_diagnostics.csv`):** `Ordinary_PE_618` (`success=True, NLL=682.733, max|grad|=0.00863, nit=24`) and `Gamma_Frailty_PE_618` (`success=True, NLL=655.363, max|grad|=0.00315, nit=22`) both converged cleanly.
- **Confirmed-sinus models:** Explicitly classified as **cause-specific termination hazard** analyses (non-sinus transitions treated as censoring), restricted to `LTAFDB + SHDB`.
