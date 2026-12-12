# Cohort release identity check

This check reads published checksum metadata and computes digests of local annotation and header bytes. It does not decode annotation contents, inspect patient events or calculate outcome values. The manifest checks are evidence of byte identity only, not clinical accuracy or patient eligibility.

| Cohort | Published checksum manifest compared | Local manifest SHA-256 | Local reference annotations | Local headers | Local automated QRS files |
| --- | --- | --- | --- | --- | --- |
| SHDB-AF | [PhysioNet v1.0.1](https://physionet.org/files/shdb-af/1.0.1/SHA256SUMS.txt), exact byte match | `a101475f41df8300493b9cba963499334fc5aa118c0b4c01503e7bf7621ac3c9` | 98/98 `.atr` digests match | 128/128 `.hea` digests match | 128/128 `.qrs` digests match |
| LTAFDB | [PhysioNet v1.0.0](https://physionet.org/files/ltafdb/1.0.0/SHA256SUMS.txt), exact byte match | `9ad85f6b46d896b7a5579c70fd05bef1e39b8e2b1aeb2b2bdfde465c4aec3ad1` | 84/84 `.atr` digests match | 84/84 `.hea` digests match | 84/84 `.qrs` files listed in the manifest are absent from the configured local directory |

LTAFDB `.qrs` is not needed for the reviewed `.atr` beat-class candidate and is not equivalent to `.atr` for morphology. Its absence matters if a future task expects that separate automated stream; no substitute was downloaded. The code paths reviewed select `.atr` for LTAFDB. Waveform `.dat` files were not rehashed in this check. These totals are files in a release, not independent patient counts or eligible outcome windows.

The IRIDIA local README names version 1.0.1 and identifies a release checksum receipt, but its archived recordings and clinical annotations were not rehashed or inspected here. The name and receipt alone are not treated as an independent verification of the current source files. No source release associated with the unresolved DENSITY-AF-LONG investigation was accessed.
