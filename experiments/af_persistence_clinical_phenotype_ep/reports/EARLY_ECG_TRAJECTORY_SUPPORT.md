# Early electrical candidate trajectories

The source analysis computed candidate atrial frequency in each of the first six one-minute windows of 734 strict-history landmark episodes. A trajectory requires at least three windows passing provisional checks, including one in the first two minutes and one in the last two. The early-to-late change is the median candidate rate in accepted late windows minus that in accepted early windows. The slope is a Theil–Sen estimate across accepted windows. These values are in fibrillations per minute and fibrillations per minute per minute, respectively; they are candidate measurements, not clinically validated atrial rates.

| Cohort | Eligible trajectories: episodes / patients | Median early-to-late change | Patient-bootstrap 95% interval |
| --- | ---: | ---: | ---: |
| IRIDIA | 22 / 18 | +30.0 | +18.8 to +45.0 |
| LTAFDB | 23 / 5 | +3.8 | −7.5 to +13.1 |
| SHDB | 15 / 5 | +7.5 | 0.0 to +18.8 |
| Zenodo | 67 / 7 | +3.8 | −3.8 to +22.5 |

Medians weight episodes equally; 2,200 bootstrap draws resample whole patient clusters within each cohort. These intervals quantify resampling variability conditional on the accepted candidates and do not account for measurement error, quality selection, model validation, or the source rhythm-code uncertainty. Repeated episodes and small numbers of patients dominate several cohorts. A passing window is not proof of valid cancellation or atrial frequency. No conclusion about electrophysiological mechanisms or prognostic benefit follows from these descriptive estimates. Candidate selection differs in outcome composition, as described in `EARLY_ECG_SELECTION_AUDIT.md`; independent ECG review remains outstanding. The aggregate table also includes candidate slope summaries and suppresses numerical values when fewer than five patients contribute.
