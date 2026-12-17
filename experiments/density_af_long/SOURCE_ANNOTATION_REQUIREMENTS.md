# Public source documentation review

**Dataset:** Zenodo record 23921320, DOI [10.5281/zenodo.23921320](https://doi.org/10.5281/zenodo.23921320). The reviewed release metadata are archived outside Git at `/data/mithunmanivannan/datasets/zenodo_23921320/provenance/zenodo_23921320_release_metadata.json`. This review uses public release documentation only. It does not inspect ECG arrays, the patient workbook, or reference annotations.

The release says that the initial AF detector output was visually inspected and manually corrected by medical specialists, and that the annotations were reviewed and refined again in v6. It describes ECG annotations as beat-to-beat and QRS occurrences as time indices. It does not provide enough information to build a clinically interpretable interval series from the public documentation reviewed here.

| Requirement | What the public documentation establishes | Status | Still needed |
|---|---|---|---|
| AF annotation values and exact meanings | AF detections were manually reviewed and refined; annotations are described as beat-to-beat. No value dictionary is given. | Unresolved | Define every code and missing value, including whether non-AF is clinically confirmed. |
| AF versus flutter or other atrial rhythms | The description discusses AF annotations but does not state whether flutter or atrial tachycardia has a separate label. | Unresolved | Confirm which rhythms are included in AF and how other atrial rhythms are labeled. |
| QRS index origin and units | QRS time indices and RR intervals are provided. The sample-index base, units, and relation to the first ECG sample are not stated. | Unresolved | Confirm index convention and timestamp conversion. |
| Rhythm attribution between beats | Annotations are called beat-to-beat, but the documentation does not say whether a label applies before or after its indexed QRS, how transitions are timed, or which interval is represented. | Unresolved | Confirm interval orientation and transition timing. |
| Coverage at recording boundaries | The record describes one ECG file per subject and says two ECG parts may be joined with the intervening interval filled with NaN. It does not establish adjudicated rhythm before the first detected QRS or after the last. | Unresolved | Confirm edge coverage and how unknown boundary rhythm is represented. |
| Long RR intervals | No rule is given for whether a rhythm label remains valid across long intervals without a detected QRS. | Unresolved | Specify any maximum supported interval or the applicable validity flag. |
| Noise and electrode-contact loss | The record warns that ECG noise and contact loss can result in no detected R peaks. It does not define how these periods are represented in the AF annotation or identify a source quality mask. | Partially documented | Clarify annotation validity and quality flags during noise/contact loss. |
| NaN-filled gaps | If ECG recordings were joined from two parts, the interval between them is filled with NaN. The documentation does not establish that every NaN has this cause or specify additional clock discontinuity fields. | Partially documented | Confirm gap provenance and timebase handling for each file. |
| Actual sampling frequency and clock | ECG sampling is reported as 500 Hz; the release cautions that device sampling frequencies may vary slightly. | Partially documented | Confirm per-record effective rate, clock drift, and whether sample-index time conversion needs correction. |
| v6 subject linkage | Subject identifiers were reassigned in v6, and the release directs users to use the identifiers and metadata from that version. | Documented | Preserve v6-only linkage; do not join identifiers from earlier versions. |

## Gate decision

Public documentation does not resolve the code dictionary, label orientation, edge validity, long-RR validity, or source quality semantics. These are required to distinguish observed rhythm from unknown rhythm. The source adapter must therefore continue to reject real-record conversion. This review does not authorize clinical outcome analysis, eligibility calculation, density profiling, or model fitting. Obtain the answers below from the dataset authors or an authoritative codebook, then complete independent review and the required investigator sign-off before releasing the adapter.

## Author clarification questions

1. What are the exact meanings of the AF annotation values and missing values? Does any value mean reviewed non-AF, and are flutter or atrial tachycardia distinguished?
2. Does each annotation apply to a QRS beat or to the interval before or after that QRS? How is a rhythm transition timed between beats?
3. Are QRS indices zero- or one-based sample indices, and does sample one correspond to the start of the ECG array?
4. Is rhythm considered known before the first detected QRS and after the last? How are recording-edge intervals represented?
5. How are noisy ECG, contact loss, and extended intervals without detected QRS represented? Is there a quality or annotation-validity flag, and does an AF label remain valid over a long RR interval?
6. Are all NaN ECG intervals gaps between joined recording segments? Are other clock discontinuities possible, and how should the start-day and start-time fields be applied?
7. Is per-record effective sampling frequency or clock correction available, or should analyses use nominal 500 Hz?
