"""Leave-one-cohort-out evaluation across supported horizons with censoring weights."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
import statsmodels.formula.api as smf
from statsmodels.genmod.families import Binomial

tables=Path(__file__).resolve().parent/"tables"
d=pd.read_parquet(tables/"onset.parquet").query("hours == 6 and status == 'defined'").copy()
d["log_runs"]=np.log1p(d.runs)
d["log_recency"]=np.log1p(d.recency_sec)
spec={"burden":"burden", "density":"density", "burden_density":"burden+density",
      "history":"burden+log_runs+log_recency", "history_density":"burden+log_runs+log_recency+density",
      "history_longest":"burden+log_runs+log_recency+longest_share",
      "history_longest_density":"burden+log_runs+log_recency+longest_share+density"}


def weight_outcomes(frame, horizon):
    frame=frame.copy()
    frame["event"]=((frame.duration <= horizon) & frame.terminated).astype(int)
    frame["weight"]=0.
    for _,g in frame.groupby("cohort"):
        t=g.duration.to_numpy()
        censor=(~g.terminated).to_numpy()
        unique,count=np.unique(t[censor & (t<=horizon)],return_counts=True)
        risks=len(t)-np.searchsorted(np.sort(t),unique)
        km=np.r_[1.,np.cumprod(1-count/risks)]
        event=g.event.to_numpy(bool)
        observed_after=t>horizon
        weights=np.zeros(len(g))
        weights[event]=1/km[np.searchsorted(unique,t[event],side="left")]
        if observed_after.any():
            weights[observed_after]=1/km[np.searchsorted(unique,horizon,side="left")]
        frame.loc[g.index,"weight"]=weights
    return frame


def evaluate(y, p, weight):
    case=y==1
    controls=(y==0)&(weight>0)
    if not case.any() or not controls.any():
        return [np.nan,np.nan,np.nan,np.nan]
    compare=p[case,None]-p[None,controls]
    pair=weight[case,None]*weight[None,controls]
    auc=np.sum(pair*((compare>0)+.5*(compare==0)))/pair.sum()
    return [auc,np.mean(weight*(p-y)**2),np.average(y,weights=weight),np.average(p,weights=weight)]


def paired_delta(test, baseline, augmented):
    """Bootstrap fixed external predictions and censoring weights by patient."""
    patients, group = np.unique(test.patient, return_inverse=True)
    rng = np.random.default_rng(921)
    draws = np.vstack([np.ones(len(patients)),
                      rng.multinomial(len(patients),np.full(len(patients),1/len(patients)),size=1000)])
    weights = draws[:,group] * test.weight.to_numpy()
    outcome = test.event.to_numpy()
    def auc_by_draw(risk):
        order = np.argsort(risk)
        first = np.r_[0,np.flatnonzero(np.diff(risk[order]))+1]
        ordered = weights[:,order]
        cases = np.add.reduceat(ordered*outcome[order],first,axis=1)
        controls = np.add.reduceat(ordered*(1-outcome[order]),first,axis=1)
        total = cases.sum(axis=1)*controls.sum(axis=1)
        scores = (cases*(np.cumsum(controls,axis=1)-.5*controls)).sum(axis=1)
        return np.divide(scores,total,out=np.full(len(total),np.nan),where=total>0)
    change_auc = auc_by_draw(augmented)-auc_by_draw(baseline)
    change_brier = weights @ ((augmented-outcome)**2-(baseline-outcome)**2) / draws[:,group].sum(axis=1)
    return change_auc, change_brier


if __name__=="__main__":
    rows=[]
    calibration=[]
    paired=[]
    for horizon in (360, 1800, 3600, 7200, 21600):
        for cohort, x in d.groupby("cohort"):
            train=weight_outcomes(d[d.cohort!=cohort], horizon)
            test=weight_outcomes(x, horizon)
            cases=test.event==1
            controls=(test.event==0)&(test.weight>0)
            info=dict(horizon_sec=horizon,cohort=cohort,patients=test.patient.nunique(),
                      episodes=len(test),events=int(cases.sum()),controls=int(controls.sum()),
                      event_patients=test.loc[cases,"patient"].nunique(),
                      control_patients=test.loc[controls,"patient"].nunique(),
                      censored_by_horizon=int((test.weight==0).sum()))
            if min(info["events"], info["controls"])<10 or min(info["event_patients"],info["control_patients"])<5:
                rows.append(dict(info,status="limited outcome support"))
                continue
            predictions={}
            for name, formula in spec.items():
                fit=smf.glm("event ~ "+formula,train,family=Binomial(),freq_weights=train.weight).fit()
                if not fit.converged:
                    rows.append(dict(info,model=name,status="fit did not converge"))
                    continue
                risk=fit.predict(test).to_numpy()
                if not np.isfinite(risk).all():
                    rows.append(dict(info,model=name,status="nonfinite predictions"))
                    continue
                predictions[name]=risk
                auc,brier,observed,mean_risk=evaluate(test.event.to_numpy(),risk,test.weight.to_numpy())
                rows.append(dict(info,status="exploratory",model=name,auc_ipcw=auc,brier_ipcw=brier,
                                 observed_risk_ipcw=observed,mean_predicted_risk_ipcw=mean_risk))
                if name in ("history","history_density"):
                    bounds=pd.qcut(risk,4,duplicates="drop")
                    for _,group in test.assign(risk=risk,risk_bin=bounds).groupby("risk_bin",observed=True):
                        if not group.weight.sum():
                            continue
                        calibration.append(dict(horizon_sec=horizon,cohort=cohort,model=name,
                            episodes=len(group),patients=group.patient.nunique(),
                            observed=np.average(group.event,weights=group.weight),
                            predicted=np.average(group.risk,weights=group.weight)))
            for baseline,augmented in (("burden","burden_density"),("history","history_density"),
                                       ("history_longest","history_longest_density")):
                if baseline not in predictions or augmented not in predictions:
                    continue
                for metric,delta in zip(("auc","brier"),paired_delta(test,predictions[baseline],predictions[augmented])):
                    valid=delta[1:][np.isfinite(delta[1:])]
                    lo,hi=np.quantile(valid,[.025,.975]) if len(valid)>=900 else [np.nan,np.nan]
                    paired.append(dict(info,baseline=baseline,augmented=augmented,metric=metric,
                                       difference=delta[0],ci_lo=lo,ci_hi=hi,valid_draws=len(valid)))
    pd.DataFrame(paired).to_csv(tables/"external_paired_patient_bootstrap.csv",index=False)
    result=pd.DataFrame(rows)
    result.to_csv(tables/"leave_one_cohort_out_ipcw_by_horizon.csv",index=False)
    result[result.horizon_sec==3600].to_csv(tables/"leave_one_cohort_out_ipcw.csv",index=False)
    pd.DataFrame(calibration).to_csv(tables/"external_calibration_by_risk_group.csv",index=False)

    common_horizons=np.array([360,1800,3600,7200])
    integrated=[]
    for (cohort,model),group in result[result.horizon_sec.isin(common_horizons)].groupby(["cohort","model"]):
        group=group.sort_values("horizon_sec")
        if np.array_equal(group.horizon_sec.to_numpy(),common_horizons) and group.brier_ipcw.notna().all():
            score=trapezoid(group.brier_ipcw,common_horizons)/(common_horizons[-1]-common_horizons[0])
            integrated.append(dict(cohort=cohort,model=model,start_sec=common_horizons[0],
                                   end_sec=common_horizons[-1],grid_points=len(common_horizons),
                                   integrated_brier_grid_ipcw=score))
    pd.DataFrame(integrated).to_csv(tables/"external_integrated_brier_grid.csv",index=False)
