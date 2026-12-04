# MIMIC-III-Ext-PPG: AF-density feasibility audit

Dataset: `/data/mithunmanivannan/datasets/mimic3_ext_ppg`, README version 1.1.0. No models were trained and nothing was downloaded.
Scripts: `scripts/01–05`. Tables: `tables/`. Figures: `figures/`. All numbers below are copied from `tables/inventory.json`, `continuity.json`, `strict_blocks_by_threshold.csv`, `chain5min_blocks_by_coverage.csv`, `density_feasibility.json`, `local_signal_check.json`.

## Decision

**Pathway A (run detectors directly on the local ECG segments for AF density) is not supported.** Two independent reasons:

1. **The local copy holds almost no waveforms.** `metadata.csv` describes the full release (6,399,754 segments), but only 6,158 `.hea` files (6,154 with `.dat`) are on disk, from 640 patients. That is 0.096% of segments, and a median of 0.65% of each of those patients' segments. The longest contiguous run in the local files is one 30 s segment (0.0083 h), and there are no local blocks of 15 min or more.
2. **Even the full release is built from short event windows.** Using the metadata alone (all 6.4 M segments), the longest strictly contiguous ECG-available block is 1.51 h. No patient has 3 h or more of contiguous ECG.

**Pathway B** (use this dataset for detector development and AF-enriched patient selection, then retrieve original MIMIC-III waveforms) is the only route consistent with the data. It needs a download of the original MIMIC-III Waveform Database, which I did not do. I have not tested that the original waveforms cover the time ranges listed here.

## 1. Inventory

| Item | Value |
|---|---|
| Metadata rows (segments) | 6,399,754 (all `signal_file_name` unique) |
| Patients / ICU stays / records / events | 6,189 / 7,037 / 92,077 / 105 distinct `event_id` values |
| Local `.hea` / `.dat` | 6,158 / 6,154 |
| `.hea` with no `.dat` | 4 (`p01/p018614/3284606_0009_4_0`, `p02/p029509/3087967_0344_0_0`, `p03/p032628/3173428_0003_12_0`, `p06/p062782/3477117_0101_0_0`) |
| Local patients / ICU stays / records | 640 / 678 / 2,938 |
| Local `.hea` not in metadata | 0 |
| Header sampling rate | 125 Hz for all 6,158 |
| Header length | 3,750 samples (6,137 files) or 3,751 (21 files) |
| Header channels | PLETH+II+RESP 3,254; PLETH+II+ABP+RESP 2,581; PLETH+II+ABP 165; PLETH+II 158 |
| Local readable by `wfdb` | 6,154; ECG (II) and PLETH flat or NaN in 0; ABP flat in 34 of 2,745; RESP flat in 11 of 5,831 |
| Segments with ECG SQI present (full metadata) | 6,286,140 of 6,399,754; all three 10 s windows coded 1: 4,753,284 |
| Segments with ABP SQI present (full / local) | 2,957,965 / 2,746 |

**Checksums.** `metadata.csv`, `README.md` and `LICENSE.txt` match `SHA256SUMS.txt`. The list has 20,567 lines, with 20,560 `.hea`/`.dat` paths, and **none of those paths exist locally**. So I could not verify any local waveform file by checksum; I only verified that the files are readable and not flat. The local waveform files are not confirmed as unmodified.

**ECG SQI codes.** The raw values are 1, 0, −2 and NaN. Their meanings are not stated in the local README. A web search summary gave 1 = passed all checks and −2 = flatline, but I did not confirm this against PhysioNet, so I only use "present" (non-NaN) and "all three windows = 1" as definitions.

## 2. Rhythm inventory (chart-derived labels)

| | Full metadata | Local files |
|---|---|---|
| Rhythm categories | 26 | 2 |
| AF segments / hours | 597,769 / 4,981.4 | 5,589 / 46.6 |
| Patients with AF | 1,132 | 640 |
| Patients with AF and non-AF | 834 | 347 |

Full release by category (segments, patients): SR 3,950,724 / 5,316; STACH 1,192,025 / 2,838; AF 597,769 / 1,132; AFLT 44,811 / 210; VPACE 126,810 / 282; AVPACE 67,719 / 166; APACE 44,415 / 145. ECG SQI present for 97.7% of AF segments. The full table is `tables/rhythm_inventory_full.csv`.

The local subset has only two rhythm categories. It looks like an AF-enriched selection (5,589 of 6,158 segments are AF), so it cannot be used to estimate prevalence. I did not find out how it was selected.

Labels are chart events, not expert annotation of each segment.

## 3. Timestamp continuity

Segment end = `start_segment` + 30 s (verified from headers on local files only). Tolerance 1 s, the timestamp resolution. Blocks never cross `record_id`.

- Duplicates (same record and start): 0. Overlapping adjacent segments within a record: 0.
- Adjacent pairs within records: 6,307,677. Contiguous: 4,614,699. Gaps: 1,692,978. Gap histogram: 1–30 s 735,823; 30–60 s 275,605; 1–5 min 342,142; 5–15 min 34,808; 15–60 min 282,394; 1–6 h 21,757; 6–24 h 449; >24 h 0.
- Consecutive records of one ICU stay: 85,040 pairs; 3 contiguous, 308 overlapping.
- Each event contributes at most 30 segments, the 15 min before `event_time` (`segment_id` takes 30 values). Longer blocks arise only where windows from consecutive events abut.

## 4. Continuous ECG blocks (ECG-present segments, gap ≤ 1 s)

Total blocks: 1,741,709. Median block duration 1 min; 99th percentile 15 min; maximum 1.51 h.

| Min duration | Patients | Blocks | Hours | Patients with AF | AF and non-AF | ≥2 AF/non-AF transitions |
|---|---|---|---|---|---|---|
| 15 min | 2,091 | 18,800 | 4,835.9 | 176 | 78 | 2 |
| 30 min | 123 | 174 | 113.1 | 6 | 5 | 0 |
| 1 h | 8 | 9 | 11.7 | 0 | 0 | 0 |
| ≥3, 6, 12, 24, 48, 72 h | 0 | 0 | 0 | 0 | 0 | 0 |

PPG availability in these blocks is 1.0. ABP SQI present: 0.70 (15 min), 0.80 (30 min), 1.00 (1 h). RESP: 0.94, 0.91, 0.89. Mean fraction of segments with all three ECG windows coded 1: 0.84, 0.86, 0.85. Blocks that include any local waveform: 257 (15 min), 6 (30 min), 0 (1 h).

**Coverage thresholds.** These use spans that chain segments with gaps up to 5 min, with coverage = observed time / span. The longest chained span is 6.59 h.

| Coverage ≥ | Patients at 15 min / 30 min / 1 h / 3 h | Longer |
|---|---|---|
| 90% | 3,313 / 313 / 116 / 3 | 0 |
| 95% | 2,683 / 188 / 53 / 1 | 0 |
| 99% | 2,032 / 33 / 3 / 0 | 0 |
| 100% | 2,032 / 31 / 1 / 0 | 0 |

Even with 5 min gaps allowed, no patient reaches 6 h or more at 90% coverage. Per-threshold AF counts are in `tables/chain5min_blocks_by_coverage.csv`.

## 5. Preliminary AF density (strictly contiguous blocks)

Density uses `experiments/af_density/metrics.py::charitos_density`, which returns undefined (None) for no AF or all AF.

| Block ≥ | Blocks | All AF | No AF | Mixed | Defined density | Density ≥ 0.99 | Multi-episode patients | Candidate AF offsets | Onset and offset both observed |
|---|---|---|---|---|---|---|---|---|---|
| 15 min | 18,800 | 734 | 18,056 | 10 | 10 | 9 | 1 | 3 | 0 patients |
| 30 min | 174 | 2 | 168 | 4 | 4 | 4 | 0 | 1 | 0 patients |
| 1 h | 9 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |

In the 15 min blocks, 17,841 of 18,800 come from a single event, so one chart label covers the whole block. Only 10 blocks contain both AF and non-AF. Longest AF run in a mixed block is 0.55 h. **No patient has an AF episode with both onset and offset observed**, so onset-aligned termination analysis is not possible from this data. Density values here are near 1 because of the short windows, not because of patient physiology.

## What this does and does not show

- Measured: counts above, from the metadata (all rows) and local files.
- Not measured: whether the original MIMIC-III recordings contain longer continuous ECG around these patients. Chart-event windows suggest they may, but I did not check.
- Possible next step (needs your go-ahead, and PhysioNet credentialed access for the original waveforms): use the metadata to select AF-enriched patients (1,132 with AF labels; 834 with AF and non-AF), then retrieve their original records by `record_id`.

## Figures

- `figures/continuity_summary.png` (gaps, block-duration survival, patients by duration)
- `figures/representative_timelines.png` (three longest records; none contains AF)
