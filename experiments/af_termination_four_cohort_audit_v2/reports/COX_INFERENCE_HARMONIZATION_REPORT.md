# Priority 0 — Harmonized Cox Inference, Diagnostics & Frailty Verification

Note: `R`/`Rscript` is not installed on this Linux host (`ENV_UNAVAILABLE_LOGGED`). Inference was independently triangulated across three Python implementations (`lifelines.CoxPHFitter`, `statsmodels.PHReg`, and a from-scratch Efron partial-likelihood + Lin-Wei cluster sandwich solver).

## 1. Harmonized Within- & Overall-Cohort Inference
- **Original 3-Cohort Patient-Stratified `S6` (`pen=1e-4`):** HR `1.082150` (Clustered 95% CI `0.997455–1.174038`, `p = 0.0576`).
- **4-Cohort Patient-Stratified `S6`:** HR `1.078728`, Model-based CI `1.015456–1.145941`, Patient-Clustered CI `1.008967–1.153311` (`p = 0.0263`), Bootstrap CI `1.009725–1.153330`.
- **4-Cohort Patient-Stratified History-Adj `S7`:** HR `1.102761`, Model CI `1.023479–1.188185`, Patient-Clustered CI `1.014197–1.199060` (`p = 0.0220`).

## 2. Triangulated Cox Summary Table
```
                    subset                      model_label  n_episodes_complete  n_patients  n_events       hr  hr_model_lo  hr_model_hi  hr_cluster_lo  hr_cluster_hi  hr_phreg  ph_test_p_d10 ph_status
3Cohort_IRIDIA+LTAFDB+SHDB                S2_BurdenAdj_pen0                  452         106       428 0.946254     0.907639     0.986511       0.898955       0.996041  0.946254       0.749398        OK
3Cohort_IRIDIA+LTAFDB+SHDB              S2_BurdenAdj_pen1e4                  452         106       428 0.946263     0.907651     0.986518       0.898974       0.996041  0.946254       0.749314        OK
3Cohort_IRIDIA+LTAFDB+SHDB         S3_ConvHistoryAdj_pen1e4                  452         106       428 1.039035     0.980763     1.100769       0.964487       1.119345  1.039056       0.087307        OK
3Cohort_IRIDIA+LTAFDB+SHDB   S6_PatientStrat_BurdenAdj_pen0                  405          59       388 1.082186     1.010352     1.159128       0.997453       1.174117  1.082186       0.128394        OK
3Cohort_IRIDIA+LTAFDB+SHDB S6_PatientStrat_BurdenAdj_pen1e4                  405          59       388 1.082150     1.010331     1.159075       0.997455       1.174038  1.082186       0.128532        OK
3Cohort_IRIDIA+LTAFDB+SHDB  S7_PatientStrat_ConvHist_pen1e4                  405          59       388 1.144367     1.047943     1.249663       1.028296       1.273539  1.144500       0.095965        OK
            4Cohort_Pooled                S2_BurdenAdj_pen0                  553         117       526 0.938584     0.903283     0.975264       0.892361       0.987201  0.938584       0.425884        OK
            4Cohort_Pooled              S2_BurdenAdj_pen1e4                  553         117       526 0.938594     0.903295     0.975271       0.892379       0.987202  0.938584       0.425855        OK
            4Cohort_Pooled         S3_ConvHistoryAdj_pen1e4                  553         117       526 1.022201     0.970002     1.077208       0.957009       1.091832  1.022215       0.056829        OK
            4Cohort_Pooled   S6_PatientStrat_BurdenAdj_pen0                  503          67       484 1.078769     1.015484     1.145998       1.008977       1.153389  1.078769       0.258148        OK
            4Cohort_Pooled S6_PatientStrat_BurdenAdj_pen1e4                  503          67       484 1.078728     1.015456     1.145941       1.008967       1.153311  1.078769       0.258197        OK
            4Cohort_Pooled  S7_PatientStrat_ConvHist_pen1e4                  503          67       484 1.102761     1.023479     1.188185       1.014197       1.199060  1.102829       0.037745        OK
               ZENODO_Only                S2_BurdenAdj_pen0                  101          11        98 0.882063     0.801767     0.970400       0.733486       1.060736  0.882064       0.349005        OK
               ZENODO_Only              S2_BurdenAdj_pen1e4                  101          11        98 0.882073     0.801779     0.970408       0.733511       1.060725  0.882064       0.349019        OK
               ZENODO_Only         S3_ConvHistoryAdj_pen1e4                  101          11        98 0.963777     0.847272     1.096301       0.812302       1.143498  0.963787       0.511244        OK
               ZENODO_Only   S6_PatientStrat_BurdenAdj_pen0                   98           8        96 1.113523     0.977198     1.268866       1.055464       1.174776  1.113533       0.847837        OK
               ZENODO_Only S6_PatientStrat_BurdenAdj_pen1e4                   98           8        96 1.113447     0.977150     1.268755       1.055358       1.174733  1.113533       0.847644        OK
               ZENODO_Only  S7_PatientStrat_ConvHist_pen1e4                   98           8        96 1.101233     0.937091     1.294125       0.987182       1.228460  1.101291       0.368089        OK
```

## 3. Matched-Population Overall vs Stratified & Gamma-Frailty Verification
```
 subset              model_label  n_episodes_complete  n_patients       hr  hr_cluster_lo  hr_cluster_hi  p_cluster_lifelines
3Cohort     Overall_FullEligible                  452         106 0.946263       0.898974       0.996041             0.034714
3Cohort Overall_MatchedToMultiEp                  405          59 0.964361       0.915987       1.015290             0.166946
3Cohort WithinPatient_Stratified                  405          59 1.082150       0.997455       1.174038             0.057603
4Cohort     Overall_FullEligible                  553         117 0.938594       0.892379       0.987202             0.013893
4Cohort Overall_MatchedToMultiEp                  503          67 0.958234       0.909838       1.009204             0.106635
4Cohort WithinPatient_Stratified                  503          67 1.078728       1.008967       1.153311             0.026302
```
```
 subset      term  n_episodes  n_patients       hr  hess_ci_lo  hess_ci_hi       hess_p  boot_ci_lo  boot_ci_hi  boot_width  hess_width  n_valid_boot
3Cohort  d_within         452         106 1.112547    1.042020    1.187848 1.413679e-03    1.046851    1.191126    0.144275    0.145829           250
3Cohort d_between         452         106 0.831628    0.772787    0.894949 8.460236e-07    0.746441    0.930250    0.183809    0.122163           250
4Cohort  d_within         553         117 1.088590    1.031573    1.148758 1.984873e-03    1.023242    1.166667    0.143425    0.117185           250
4Cohort d_between         553         117 0.845338    0.821920    0.869424 0.000000e+00    0.752820    0.970474    0.217654    0.047503           250
 ZENODO  d_within         101          11 1.080147    0.953624    1.223457 2.251542e-01    0.650149    1.152437    0.502288    0.269833           250
 ZENODO d_between         101          11 0.642636    0.574550    0.718790 9.992007e-15    0.581894    2.046279    1.464385    0.144239           250
```
