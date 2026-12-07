"""Compare the original density integration variants on the longer matched samples."""
import numpy as np
import pandas as pd

from ambulatory_long_lookback_ablation import features, matched_frame, support
from density_integration_ablation import COMPARISONS, HORIZON, predict, tables, weight_outcomes
from external_validation import paired_delta


if __name__ == "__main__":
    x = features()
    rows = []
    for hours in (12,18):
        frame = matched_frame(x,hours)
        held = [r["cohort"] for r in support(frame,"onset") if min(r["ended"],r["ongoing"])>=10
                and min(r["end_patients"],r["ongoing_patients"])>=5]
        for cohort in held:
            for h in (6,hours):
                columns=["burden","log_runs","log_recency","density"]
                work=frame.rename(columns={f"{c}_{h}h":c for c in columns})
                train=weight_outcomes(work[work.cohort.ne(cohort)],HORIZON)
                test=weight_outcomes(work[work.cohort.eq(cohort)],HORIZON)
                assert not set(train.patient)&set(test.patient)
                predictions=predict(train,test,cohort_intercepts=False)
                for model,bases in COMPARISONS.items():
                    for base in bases:
                        changes=paired_delta(test,predictions[base].to_numpy(),predictions[model].to_numpy())
                        for metric,delta in zip(("auc","brier"),changes):
                            valid=delta[1:][np.isfinite(delta[1:])]
                            lo,hi=np.quantile(valid,[.025,.975]) if len(valid)>=900 else (np.nan,np.nan)
                            rows.append(dict(match_hours=hours,exposure_hours=h,cohort=cohort,
                                             episodes=len(test),patients=test.patient.nunique(),baseline=base,
                                             model=model,metric=metric,difference=delta[0],lo=lo,hi=hi,
                                             valid_draws=len(valid)))
    pd.DataFrame(rows).to_csv(tables/"long_lookback_model_forms.csv",index=False)
