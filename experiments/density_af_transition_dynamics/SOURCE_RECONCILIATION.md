# Source Reconciliation — Transition Dynamics SAP V2.0

**Git Commit:** `8888994094b53e796d79f8867921260b88935972`

## 1. Verified Input SHA256 Checksums
- `experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0/stage1/rhythm_intervals.parquet`: `9cf970ebfe27b4d61013f834e64350b9ad1856fac9589646f7ab281852430471`
- `experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0/stage1/beat_summary.parquet`: `e1fd5889e02ab4b795010619ec75df609d91de7cdadfb75bbd186ae0414cb1f8`
- `experiments/entrench_af/results/run_20261128T042010Z_cc84d8b0/stage2/runs_g0.parquet`: `922242f60fd745d6f5ddeb1fd7df241eefb401e1aa880bbfd9fe0cf55c988700`
- `experiments/density_af_personalized/personalized_episodes.parquet`: `c154362081b664aab914d48715598041dacdd3ee242dbe073fa548b543650aed`
- `experiments/density_af_clinical_endpoints/future_af_exposure_manifest.parquet`: `c4cac6345a75357b4be6508fe033947d92afee1be690137d7c250ff1795cf577`
- `experiments/density_af_clinical_endpoints/durable_recovery_manifest.parquet`: `ebe5a4be5e30f261be6faac1a3b2bf3a1fb63b5520328842b3ac5789c64232c5`
- `/data/mithunmanivannan/datasets/shdb_af/AdditionalData.csv`: `ccf3efa688865fed8563539fca2561e4f598fb7c03aa61d72202a24337353191`

## 2. Reconciled Denominators & Exposure Accounting
- **P1 Active-AF Landmarks:** `615` episodes across `201` patients (618 minus 3 LTAFDB non-AF landmarks).
- **P2 Complete 6-h Future Windows:** `435` episodes across `162` patients.
- **P3 Defined-Density Association Population:** `305` episodes across `84` patients.
- **P4 / P4D Non-Overlapping 6-h Windows:** `P4 = 225` windows (`162` patients), `P4D = 109` windows (`84` patients).
- **Raw AF Interval Reuse in Overlapping P2 Windows:** `20359` interval-window hits across `4255` unique raw AF intervals (confirming substantial overlap across adjacent landmark windows).
- **Early Termination (`<= 1 h`) High Burden (`>= 180 min`):** `228` episodes (`67` patients), `60.96%` episode-weighted (`139/228`).
- **Index Exposure Definition:** `future_index_rem_min_6h` uses **raw annotated AF occupancy** within the harmonized index episode `[t_L, min(offset_sec, t_L + 21600))`; `Y_T == Y_I + Y_R` holds identically across identical P3 rows, covariates, and patient means.
