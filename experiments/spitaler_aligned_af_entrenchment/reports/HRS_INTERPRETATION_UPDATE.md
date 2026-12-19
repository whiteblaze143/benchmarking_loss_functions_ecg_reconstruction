# HRS 2027 Interpretation Update (Audit V2 + Spitaler-Aligned Context)

1. **Retain Audit V2 primary prognostic results:** The Audit V2 corrected IPCW, 4-cohort LOCO, and patient-stratified/cohort-stratified Cox estimates remain intact (`n = 734`, `217` patients; `AF_annotation` polarity is confirmed as 0=non-AF/1=AF. Separate expert review of the expanded strip sample remains pending).
2. **Spitaler Duration Dependence Replicated:** Under 6-minute left truncation, Weibull shape $k = 0.200$ (95% patient-cluster bootstrap CI `0.150–0.303`) and Shared-Frailty Weibull $k = 0.559$ (CI `0.443–0.680`, frailty variance $\theta = 0.952$) confirm negative duration dependence ($k < 1$) qualitatively aligned with Spitaler et al. ($k = 0.767$).
3. **Defensible HRS Conclusion (Avoiding Overadjustment Misinterpretation):**
   > Higher AF density was associated with reduced episode termination hazard, but this association differed within individual patients and was attenuated after accounting for preceding episode characteristics. Prior termination outcomes improved prediction of near-term AF termination, whereas AF density provided limited incremental prognostic information.
