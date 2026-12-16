# AF termination challenge learning-set audit

The PhysioNet AF termination challenge contains 80 one-minute, two-channel excerpts from LTAFDB recordings 00–75. The labeled learning set has 30 records, with ten each in groups N, S and T. Group N remained in AF for at least an hour after the excerpt, group S terminated one minute after the excerpt, and group T terminated within one second. The supplied QRS annotations are automated and unaudited. [Challenge description](https://physionet.org/content/challenge-2004/1.0.0/) · [LTAFDB source relationship](https://physionet.org/content/ltafdb/1.0.0/)

The 90 learning-set header, ECG and QRS files matched the publisher's SHA-256 manifest. All 30 complete two-channel ECG excerpts matched exactly once in the locally available LTAFDB source recordings after restricting candidates by sampling rate, gain, baseline and format. This is a direct waveform match; the excerpt labels and source matches are not used for parameter selection. The local data occupy under 1 MB.

| Learning group | Records | Passed provisional ECG candidate checks | QRS disagreement | Spectral disagreement or quality |
| --- | ---: | ---: | ---: | ---: |
| N | 10 | 0 | 1 | 9 |
| S | 10 | 2 | 1 | 7 |
| T | 10 | 2 | 1 | 7 |

The checks compare the supplied automated QRS annotations with a separate detector and require agreement between the template methods and channels. They were developed in the synthetic measurement study. The low pass count and differing lead spectra require inspection. These results measure method availability and do not establish prediction performance or clinical reliability.

The challenge is a methodological benchmark with verified overlap with LTAFDB. No independent external validation claim can be based on the learning set and LTAFDB together. The test sets were not used in this audit.
