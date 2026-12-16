# Clinical & Manuscript Decision: HRS 2027 Abstract vs Full Manuscript Extension

- **HRS 2027 3-Cohort Abstract:** Keep the **locked 3-cohort Holter benchmark (`n=618`) unmodified** for the HRS abstract so submission-ready Holter adjudication/provenance remains airtight under the `2,500`-character limit.
- **Zenodo v6 Extension Role:** Position the **Four-Cohort Zenodo Extension (`n=734`, `217` patients)** as the full-length electrophysiology manuscript validation demonstrating:
  1. Personalized prior termination history (`A5 - A3`: Zenodo external ΔAUROC `0.036` for `M17`, `0.086` for `M23_SurvivalPFN`; 4-cohort LOCO ΔAUROC `0.043`) transfers out-of-distribution from 24–48h Holter to multi-day wearable ECG without retraining.
  2. AF density (`A6 - A5`: `-0.030` on Zenodo, `-0.017` in 4-cohort LOCO) adds negligible predictive gain over prior termination history across all 4 cohorts, 50 cross-cohort partitions, and 128 feature ablations.
