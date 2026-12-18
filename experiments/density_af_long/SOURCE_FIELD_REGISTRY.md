# Zenodo v6 ECG field registry — restricted Stage A

Source: [Zenodo record 23921320](https://zenodo.org/records/23921320), archived official metadata in the local provenance directory. Structure inventory completed December 12, 2026, at `/data/mithunmanivannan/datasets/zenodo_23921320/provenance/SOURCE_STRUCTURE_INVENTORY.csv`. This file contains record-specific technical details and must remain outside Git.

All 39 files were identified as HDF5-backed MATLAB v7.3. Every inspected file has top-level fields `ECG`, `QRSindex`, `rr`, `AF_annotation`, `recording_startday`, `recording_starttime`, `signalHeader`, and three accelerometer arrays. Signal and annotation datasets are stored as column arrays; nested header fields use MATLAB HDF5 object references. The inventory script handles references explicitly. The AF-label polarity is confirmed as 0=non-AF and 1=AF. MATLAB array orientation and interval timing are documented separately from this confirmed mapping.

| Field | Evidence and permitted interpretation |
| --- | --- |
| `ECG` | Waveform; header labels the unit as microvolts. Zenodo documents nominal 500 Hz. ECG files made from two parts have intervening samples set to NaN. |
| `QRSindex` | Float64, finite integer-valued, strictly increasing in all inventoried files; values lie from 1 through sample count. This range is compatible with one-based indexing but does not prove the origin. |
| `rr` | Float64, one fewer entry than QRS indices in all files. Median ratio of RR to adjacent QRS-index difference is 0.002 in each file, consistent with seconds at nominal 500 Hz. It does not prove every index or timestamp is correct. |
| `AF_annotation` | Float64, one fewer entry than QRS indices in all files; observed code set is 0 and 1, with NaN also present in one file. The confirmed polarity is 0=non-AF and 1=AF (see `ANNOTATION_CODEBOOK.md`); interval orientation and handling of missing values are documented separately. |
| `signalHeader` | Contains `signal_labels`, `physical_dimension`, `physical_min`, `physical_max`, `samples_in_record`. The ECG entry for `samples_in_record` is 500; recording duration of a header record was not established independently. |
| `recording_startday`, `recording_starttime` | Text fields. Zenodo describes these as start relative to first monitoring day and time of day on the ECG clock. Absolute date, time zone, daylight-saving transitions and clock continuity remain unverified. |
| Quality | No separate rhythm-quality mask was identified among the common top-level variables. Finite waveform is not proof of diagnostic quality. Zenodo states ECG may be noisy or lose electrode contact with no R peaks detected. |

The [2022 v1 release notes](https://zenodo.org/records/5815074) say that ECG did not have the per-record timestamp vector provided for the wrist device. This is historical context only: it does not prove whether v6 has any alternative ECG clock correction. The v6 ECG header inspection found no dedicated timestamp field among the common top-level variables; the effective clock remains unresolved.

The repository retains scripts and aggregate findings only. No patient label frequencies, future burden, density distributions, or patient-level eligibility were calculated for this registry.
