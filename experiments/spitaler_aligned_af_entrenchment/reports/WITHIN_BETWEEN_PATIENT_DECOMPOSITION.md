# Extended 4-Variable Within–Between Patient Decomposition

Decomposes `w6h_density`, `w6h_burden`, `log1p(PrevDur)`, and `log1p(Recency)` simultaneously into within-patient and between-patient components, compared with Patient-Stratified Cox, Shared-Frailty Weibull, Past-Only Running Reference, and Matched Overall Cox (with and without LTAFDB and Zenodo).

```
          subset                            model   variable  n_episodes  n_patients  n_events  within_hr  within_ci_lo  within_ci_hi  between_hr  between_ci_lo  between_ci_hi  p_within_vs_between
     4Cohort_All    Mundlak_DensityOnly_BurdenAdj        d10         553         117       526   1.046326      0.991255      1.104456    0.842155       0.797133       0.889719         2.370428e-08
     4Cohort_All          Mundlak_4Var_FullDecomp        d10         553         117       526   1.076970      1.019459      1.137725    0.834552       0.779669       0.893298         1.445588e-08
     4Cohort_All          Mundlak_4Var_FullDecomp L_prev_any         553         117       526   0.962357      0.900757      1.028170    0.888547       0.801067       0.985580         1.971311e-01
     4Cohort_All          Mundlak_4Var_FullDecomp R_rec_full         553         117       526   0.986267      0.875254      1.111359    0.872815       0.777858       0.979364         1.523266e-01
     4Cohort_All    Comparator_MatchedOverall_Cox        d10         553         117       526        NaN           NaN           NaN    0.951887       0.903688       1.002656                  NaN
     4Cohort_All Comparator_PatientStratified_Cox        d10         503          67       484   1.080336      1.009883      1.155705         NaN            NaN            NaN                  NaN
     4Cohort_All   Comparator_PastOnly_RunningRef        d10         433          66       414   1.056922      0.992678      1.125323    0.863372       0.794152       0.938625                  NaN
     4Cohort_All Comparator_SharedFrailty_Weibull        d10         553         117       526   1.088590      1.031573      1.148758    0.845338       0.821920       0.869424                  NaN
4Cohort_NoLTAFDB    Mundlak_DensityOnly_BurdenAdj        d10         299          81       289   0.986472      0.913495      1.065279    0.844566       0.777839       0.917018         4.964500e-03
4Cohort_NoLTAFDB          Mundlak_4Var_FullDecomp        d10         299          81       289   1.014649      0.936780      1.098991    0.813179       0.735825       0.898666         6.353861e-04
4Cohort_NoLTAFDB          Mundlak_4Var_FullDecomp L_prev_any         299          81       289   1.004414      0.910858      1.107580    0.910010       0.795831       1.040570         2.381523e-01
4Cohort_NoLTAFDB          Mundlak_4Var_FullDecomp R_rec_full         299          81       289   0.966466      0.846760      1.103094    0.867759       0.759700       0.991188         2.571877e-01
4Cohort_NoLTAFDB    Comparator_MatchedOverall_Cox        d10         299          81       289        NaN           NaN           NaN    0.918436       0.848453       0.994192                  NaN
4Cohort_NoLTAFDB Comparator_PatientStratified_Cox        d10         259          41       253   1.011428      0.928754      1.101461         NaN            NaN            NaN                  NaN
4Cohort_NoLTAFDB   Comparator_PastOnly_RunningRef        d10         215          40       209   0.980109      0.925800      1.037603    0.838944       0.745472       0.944137                  NaN
4Cohort_NoLTAFDB Comparator_SharedFrailty_Weibull        d10         299          81       289   1.015221      0.935306      1.101963    0.846080       0.815599       0.877700                  NaN
3Cohort_NoZenodo    Mundlak_DensityOnly_BurdenAdj        d10         452         106       428   1.068848      1.006407      1.135163    0.850368       0.802477       0.901118         7.865572e-08
3Cohort_NoZenodo          Mundlak_4Var_FullDecomp        d10         452         106       428   1.087521      1.022881      1.156245    0.852082       0.792029       0.916689         7.222881e-07
3Cohort_NoZenodo          Mundlak_4Var_FullDecomp L_prev_any         452         106       428   0.948376      0.880493      1.021493    0.892778       0.801204       0.994818         3.601860e-01
3Cohort_NoZenodo          Mundlak_4Var_FullDecomp R_rec_full         452         106       428   0.937215      0.798938      1.099425    0.869573       0.772924       0.978306         4.592787e-01
3Cohort_NoZenodo    Comparator_MatchedOverall_Cox        d10         452         106       428        NaN           NaN           NaN    0.962464       0.912842       1.014782                  NaN
3Cohort_NoZenodo Comparator_PatientStratified_Cox        d10         405          59       388   1.090099      1.004877      1.182548         NaN            NaN            NaN                  NaN
3Cohort_NoZenodo   Comparator_PastOnly_RunningRef        d10         343          58       326   1.075284      0.994535      1.162588    0.860482       0.795612       0.930641                  NaN
3Cohort_NoZenodo Comparator_SharedFrailty_Weibull        d10         452         106       428   1.112547      1.044004      1.185590    0.831628       0.772987       0.894718                  NaN
3Cohort_NoLTAFDB    Mundlak_DensityOnly_BurdenAdj        d10         198          70       191   1.002170      0.902467      1.112888    0.887639       0.806974       0.976367         8.085438e-02
3Cohort_NoLTAFDB          Mundlak_4Var_FullDecomp        d10         198          70       191   1.012218      0.906738      1.129968    0.872282       0.774540       0.982358         7.062820e-02
3Cohort_NoLTAFDB          Mundlak_4Var_FullDecomp L_prev_any         198          70       191   1.011401      0.886575      1.153802    0.912757       0.786960       1.058664         3.180199e-01
3Cohort_NoLTAFDB          Mundlak_4Var_FullDecomp R_rec_full         198          70       191   0.921160      0.760681      1.115494    0.880833       0.766661       1.012009         7.049499e-01
3Cohort_NoLTAFDB    Comparator_MatchedOverall_Cox        d10         198          70       191        NaN           NaN           NaN    0.932457       0.856050       1.015684                  NaN
3Cohort_NoLTAFDB Comparator_PatientStratified_Cox        d10         161          33       157   0.989405      0.894361      1.094548         NaN            NaN            NaN                  NaN
3Cohort_NoLTAFDB   Comparator_PastOnly_RunningRef        d10         125          32       121   0.950653      0.857463      1.053970    0.878657       0.805989       0.957877                  NaN
3Cohort_NoLTAFDB Comparator_SharedFrailty_Weibull        d10         198          70       191   1.030092      0.919923      1.153456    0.894477       0.842123       0.950087                  NaN
```
