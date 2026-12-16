# ECG acquisition, release clocks, and six-minute window support

| Cohort | Local records | Released ECG rate | Channels and lead labels | Timing and calibration evidence |
| --- | ---: | ---: | --- | --- |
| LTAFDB | 84 | 128 Hz | Two channels, both labeled ECG | The WFDB headers carry physical gain and baseline. The .atr files carry reference beat and rhythm annotations. Lead orientation is unspecified in the audited headers. [PhysioNet release](https://physionet.org/content/ltafdb/1.0.0/) |
| SHDB | 128 | 200 Hz | Modified CC5 and NASA | Acquired at 125 Hz on Fukuda devices, then zero-phase filtered and resampled to 200 Hz by the publisher. All 128 headers report 200 Hz with physical gain and baseline. All records have detected QRS annotations, and 98 have rhythm annotations. Future-truncation tests on the released samples cannot undo the source's filtering. [PhysioNet release](https://physionet.org/content/shdb-af/1.0.1/) |
| IRIDIA | 167 | 200 Hz | Leads I and II | The release descriptor supplies the sampling frequency and lead names. The 289 staged HDF5 parts have no unit attributes, so cross-cohort amplitude calibration remains unverified. The adapter excludes audited calibration prefixes and windows crossing a daily part boundary. [IRIDIA descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC10584890/) |
| Zenodo v6 | 39 | 500 Hz | One ECG channel, orientation unspecified in MAT header | The MAT signal header identifies ECG in microvolts and three 25 Hz accelerometer components. QRS indices and rhythm annotations share the ECG clock. PPG is listed in the release and was unnecessary for this audit. [Zenodo release](https://zenodo.org/records/23921320) |

All 167 IRIDIA records independently matched the sum of staged daily lengths to the release metadata's record-sample count. The SHDB file headers have no recording date or time fields. The corresponding clinical sidecar provides the date and start time under its release anonymization scheme. The LTAFDB headers have date and time fields, IRIDIA supplies recording metadata, and Zenodo supplies start day and time arrays.

## Waveform availability

All 734 strict six-hour episodes had a readable, finite, nonflat window for the first six minutes of AF. This covered 226 IRIDIA, 255 LTAFDB, 137 SHDB, and 116 Zenodo episodes. The audit also checked the nine shorter pre-landmark windows. It reads half-open sample intervals and checks shape and finiteness without filtering, interpolating, or padding. A synthetic perturbation test verified that editing samples at or after a window's stop leaves the extracted array unchanged.

A finite nonflat window is a waveform availability check. It does not establish suitable QRS alignment, lack of clipping or motion, or a reliable atrial spectral peak. QRST cancellation, comparison across sampling rates, and adjudicated atrial-feature quality remain pending.
