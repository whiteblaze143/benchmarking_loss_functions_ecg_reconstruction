# Multiday AF Density Eligibility, Coverage & Contiguous Gap Audit

30-day histories are **not supported** (`IRIDIA <= 96h`, `LTAFDB <= 26.4h`, `SHDB <= 24.1h`, `ZENODO <= 183.4h`). Note: Spitaler et al.'s `97.22%` (`1400/1440` min/day) AF occupancy criterion accommodates brief device interruptions but is **not equivalent** to `97.22%` ECG known-rhythm coverage. Even at `>= 95%` coverage, `83.4%` (`136/163`) of 48h density-defined episodes come from the mapped `ZENODO` cohort; its 0/1 AF-label polarity is confirmed.

## 1. 4-Cohort Pooled Across Coverage Regimes (`90%, 95%, 97.22%, 99%, 100%`)
```
 window_hr coverage_regime  n_eligible_episodes  n_density_defined_episodes  n_density_defined_patients  n_events_60m_def  pct_single_run_density_eq1  kish_ess_patients
         6          100pct                  734                         553                         117               396                   14.285714          35.596438
         6           99pct                  779                         592                         120               419                   14.020270          37.093988
         6        97.22pct                  789                         597                         120               421                   14.070352          37.292979
         6           95pct                  794                         602                         120               425                   13.953488          37.609381
         6           90pct                  797                         603                         121               425                   14.096186          37.730518
        12          100pct                  502                         395                         103               268                   15.696203          35.148682
        12           99pct                  578                         464                         105               320                   13.793103          34.184821
        12        97.22pct                  596                         479                         107               330                   13.778706          34.414429
        12           95pct                  602                         483                         108               331                   13.664596          34.907826
        12           90pct                  604                         484                         109               331                   13.842975          35.047277
        24          100pct                  127                          87                          27                42                   25.287356          13.117851
        24           99pct                  238                         192                          35               117                   14.583333          10.326050
        24        97.22pct                  251                         203                          36               121                   13.793103          11.207234
        24           95pct                  251                         203                          36               121                   13.793103          11.207234
        24           90pct                  254                         205                          37               121                   14.146341          11.404342
        48          100pct                   37                          29                          19                 8                   34.482759          14.754386
        48           99pct                  159                         147                          31                93                    8.163265           8.867050
        48        97.22pct                  173                         161                          33               101                    8.695652           9.814843
        48           95pct                  176                         163                          33               101                    8.588957          10.014700
        48           90pct                  176                         163                          33               101                    8.588957          10.014700
        72          100pct                    9                           9                           8                 0                   44.444444           7.363636
        72           99pct                  104                         102                          20                64                    6.862745           6.568182
        72        97.22pct                  113                         111                          23                67                    6.306306           7.286221
        72           95pct                  119                         117                          24                72                    5.982906           7.963351
        72           90pct                  124                         121                          24                74                    5.785124           8.248451
        96          100pct                    1                           1                           1                 0                  100.000000           1.000000
        96           99pct                   70                          69                          11                45                    4.347826           4.995803
        96        97.22pct                   78                          77                          13                49                    3.896104           5.525629
        96           95pct                   79                          78                          13                49                    3.846154           5.654275
        96           90pct                   80                          78                          13                49                    3.846154           5.654275
       120          100pct                    1                           1                           1                 0                  100.000000           1.000000
       120           99pct                   40                          40                           8                22                    2.500000           4.371585
       120        97.22pct                   40                          40                           8                22                    2.500000           4.371585
       120           95pct                   42                          41                           9                22                    2.439024           4.580381
       120           90pct                   42                          41                           9                22                    2.439024           4.580381
```

## 2. ZENODO Cohort (`100pct` vs `97.22pct` vs `95pct`)
```
 window_hr coverage_regime  n_eligible_episodes  n_density_defined_episodes  n_density_defined_patients  pct_single_run_density_eq1
         6          100pct                  116                         101                          11                   13.861386
         6        97.22pct                  170                         144                          14                   13.194444
         6           95pct                  175                         149                          14                   12.751678
        12          100pct                   72                          64                          10                   14.062500
        12        97.22pct                  164                         146                          14                    8.904110
        12           95pct                  170                         150                          15                    8.666667
        24          100pct                   38                          34                           6                    8.823529
        24        97.22pct                  161                         149                          14                    6.040268
        24           95pct                  161                         149                          14                    6.040268
        48          100pct                    5                           3                           2                   33.333333
        48        97.22pct                  140                         134                          16                    3.731343
        48           95pct                  143                         136                          16                    3.676471
        72          100pct                    1                           1                           1                  100.000000
        72        97.22pct                  105                         103                          16                    3.883495
        72           95pct                  111                         109                          17                    3.669725
        96          100pct                    1                           1                           1                  100.000000
        96        97.22pct                   78                          77                          13                    3.896104
        96           95pct                   79                          78                          13                    3.846154
       120          100pct                    1                           1                           1                  100.000000
       120        97.22pct                   40                          40                           8                    2.500000
       120           95pct                   42                          41                           9                    2.439024
```

## 3. Max Contiguous Unknown Gap Sensitivity Under `>= 95%` Coverage (`30s, 60s, 5m, 15m`)
```
        cohort  window_hr max_contig_gap_label  max_contig_gap_sec  n_eligible_episodes  n_defined_episodes  n_defined_patients  n_events_60m
4Cohort_Pooled          6                  30s        3.000000e+01                  745                 562                 119           401
4Cohort_Pooled          6                  60s        6.000000e+01                  747                 564                 119           403
4Cohort_Pooled          6              300s_5m        3.000000e+02                  793                 601                 120           424
4Cohort_Pooled          6             900s_15m        9.000000e+02                  794                 602                 120           425
4Cohort_Pooled          6           no_gap_cap        1.000000e+12                  794                 602                 120           425
4Cohort_Pooled         12                  30s        3.000000e+01                  525                 414                 104           284
4Cohort_Pooled         12                  60s        6.000000e+01                  529                 418                 104           288
4Cohort_Pooled         12              300s_5m        3.000000e+02                  602                 483                 108           331
4Cohort_Pooled         12             900s_15m        9.000000e+02                  602                 483                 108           331
4Cohort_Pooled         12           no_gap_cap        1.000000e+12                  602                 483                 108           331
4Cohort_Pooled         24                  30s        3.000000e+01                  151                 109                  28            59
4Cohort_Pooled         24                  60s        6.000000e+01                  156                 114                  30            63
4Cohort_Pooled         24              300s_5m        3.000000e+02                  249                 203                  36           121
4Cohort_Pooled         24             900s_15m        9.000000e+02                  251                 203                  36           121
4Cohort_Pooled         24           no_gap_cap        1.000000e+12                  251                 203                  36           121
4Cohort_Pooled         48                  30s        3.000000e+01                   59                  50                  21            23
4Cohort_Pooled         48                  60s        6.000000e+01                   59                  50                  21            23
4Cohort_Pooled         48              300s_5m        3.000000e+02                  173                 162                  32           101
4Cohort_Pooled         48             900s_15m        9.000000e+02                  176                 163                  33           101
4Cohort_Pooled         48           no_gap_cap        1.000000e+12                  176                 163                  33           101
4Cohort_Pooled         72                  30s        3.000000e+01                   29                  29                  11            14
4Cohort_Pooled         72                  60s        6.000000e+01                   29                  29                  11            14
4Cohort_Pooled         72              300s_5m        3.000000e+02                  115                 114                  22            72
4Cohort_Pooled         72             900s_15m        9.000000e+02                  119                 117                  24            72
4Cohort_Pooled         72           no_gap_cap        1.000000e+12                  119                 117                  24            72
4Cohort_Pooled         96                  30s        3.000000e+01                   20                  20                   3            13
4Cohort_Pooled         96                  60s        6.000000e+01                   20                  20                   3            13
4Cohort_Pooled         96              300s_5m        3.000000e+02                   77                  76                  12            49
4Cohort_Pooled         96             900s_15m        9.000000e+02                   79                  78                  13            49
4Cohort_Pooled         96           no_gap_cap        1.000000e+12                   79                  78                  13            49
4Cohort_Pooled        120                  30s        3.000000e+01                   12                  12                   2             8
4Cohort_Pooled        120                  60s        6.000000e+01                   12                  12                   2             8
4Cohort_Pooled        120              300s_5m        3.000000e+02                   41                  41                   9            22
4Cohort_Pooled        120             900s_15m        9.000000e+02                   42                  41                   9            22
4Cohort_Pooled        120           no_gap_cap        1.000000e+12                   42                  41                   9            22
```
