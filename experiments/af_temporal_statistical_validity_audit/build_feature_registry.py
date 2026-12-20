"""Write the initial verified registry for the locked prediction feature arms."""
from pathlib import Path
import pandas as pd


def main():
    rows = [
        ('w6h_burden','canonical six-hour rhythm history','AF seconds / 21600','fraction','six hours before index onset','onset','none','A1-A6','numeric distribution not independently verified'),
        ('w6h_density','canonical six-hour rhythm history','Charitos density; undefined at zero or complete AF burden','fraction','six hours before index onset','onset','structurally undefined','A2,A4,A6 via fill','50 synthetic cases checked in earlier audit'),
        ('w6h_density_fill','w6h_density','density if defined else 0','fraction','six hours before index onset','onset','structural zero fill plus w6h_zero','A2,A4,A6','618 frozen rows checked'),
        ('w6h_zero','w6h_status','1 if zero AF in window else 0','indicator','six hours before index onset','onset','none','A1-A6','618 frozen rows checked'),
        ('w6h_log_runs','w6h_runs','log1p number of AF segments','log count','six hours before index onset','onset','zero if no runs','A3-A6','618 arithmetic checks'),
        ('w6h_log_recency','w6h_recency_sec','log1p(seconds since last AF offset in window), else log1p(21600)','log seconds','six hours before index onset','onset','six-hour fallback','A3-A6','618 arithmetic and timeline checks'),
        ('w6h_longest_share_fill','w6h_longest_share','longest AF duration / AF seconds, else 0','fraction','six hours before index onset','onset','structural zero fill','A3-A6','formula inspected; numerical check pending'),
        ('log_exact_last_dur','exact_last_af_dur_sec','log1p(previous observed AF duration), else 0','log seconds','same recording before index onset','onset','zero fill plus has_prior_af','A3-A6','618 arithmetic; 17 prior onsets unconfirmed in all episodes'),
        ('has_prior_af','exact_last_af_dur_sec','1 when previous observed duration available else 0','indicator','same recording before index onset','onset','none','A3-A6','618 rows checked; 56 have no AF in six-hour window'),
        ('f4_n_prior_term_60m','eligible earlier episodes','count terminating within 60 minutes after their 6-minute landmark by current landmark','count','earlier eligible episodes, same record','current landmark','zero when none','A5-A6','618 rows independently recomputed'),
        ('f4_n_prior_nonterm_60m','eligible earlier episodes','count known ongoing through 60 minutes after their 6-minute landmark by current landmark','count','earlier eligible episodes, same record','current landmark','zero when none','A5-A6','618 rows independently recomputed'),
        ('f4_n_prior_resolved_60m','prior termination and nontermination counts','termination count + nontermination count','count','earlier eligible episodes, same record','current landmark','zero when none','A5-A6','618 exact sums; deterministic collinearity'),
        ('eb_prior_prob_60m','prior counts and training patients','(training alpha + term count) / (training alpha + beta + resolved count)','probability','earlier eligible episodes, same record','current landmark','beta prior fitted on training data','A5-A6','fit scope inspected; mechanical leakage test pending'),
    ]
    columns=['feature','raw_source','definition','units','observation_period','available_at','missingness_and_encoding','locked_arms','verification']
    d=pd.DataFrame(rows,columns=columns)
    d['fitting_scope']='per episode; model imputer and scaler training-fold only'
    d.loc[d.feature=='eb_prior_prob_60m','fitting_scope']='empirical Bayes hyperparameters training-fold only'
    d['source_code']='experiments/af_termination_four_cohort_extension/scripts/common_survival.py; experiments/density_af_hrs2027/04_multiscale_history.py'
    raw = [
        ('burden','raw or resegmented rhythm','AF seconds / lookback seconds','fraction','six hours before onset','onset','known coverage required','M0-M6','raw inventory checked'),
        ('prior_af_present','burden','1 when burden > 0','indicator','six hours before onset','onset','known coverage required','M0-M6','670 raw immediate rows checked'),
        ('density_zero_filled','density','density if defined else 0','fraction','six hours before onset','onset','structural zero with prior_af_present','M1,M5','670 raw immediate rows checked'),
        ('aggregation_G','burden and density','(1 - burden) * density when defined, 0 at zero burden','fraction','six hours before onset','onset','zero convention is discontinuous','M2,M6','synthetic counterexample checked'),
        ('log1p_n_runs','n_runs','log1p(number of AF runs in window)','log count','six hours before onset','onset','zero if no runs','M3-M6','code inspected'),
        ('log1p_prev_dur_min','prev_af_dur_s','log1p(previous observed AF segment seconds / 60)','log minutes','same recording before onset','onset','zero when no observed prior AF','M3-M6','670 raw immediate rows checked; 23 prior onsets unconfirmed'),
        ('log1p_iei_min','inter_ep_interval_s','log1p(seconds since last observed AF offset / 60), else log1p(lookback minutes)','log minutes','same recording before onset','onset','lookback fallback if no observed prior AF','M3-M6','code inspected; unknown intervening intervals need separate indicator'),
        ('n_prior_term_clockB','prior episodes','count with event and confirmation before decision landmark','count','earlier episodes in same recording','current landmark','zero if none','M4-M6','synthetic timing tests; source-level review pending'),
        ('n_prior_nonterm_clockB','prior episodes','count observed to horizon with confirmation buffer before decision landmark','count','earlier episodes in same recording','current landmark','zero if none','M4-M6','synthetic timing tests; source-level review pending'),
        ('prior_term_rate_shrunk_clockB','prior outcome counts','(termination count + 1) / (resolved count + 2)','probability','earlier episodes in same recording','current landmark','fixed Beta(1,1) convention','M4-M6','code inspected'),
        ('has_prior_res','prior resolved count','1 if resolved count > 0','indicator','earlier episodes in same recording','current landmark','zero if none','M4-M6','code inspected'),
        ('recency_1h','raw or resegmented AF intervals','exponential recency-weighted AF exposure with one-hour half-life','fraction','six hours before onset','onset','zero if no AF','M6','code inspected'),
    ]
    extra=pd.DataFrame(raw,columns=columns)
    extra['fitting_scope']='per episode; scaler fitted on each training cohort split'
    extra['source_code']='experiments/af_density_rigorous_audit_v2/af_audit/metrics.py; experiments/af_density_rigorous_audit_v2/run_real_data_audit.py'
    d=pd.concat([d,extra],ignore_index=True)
    d.to_csv(Path(__file__).with_name('FEATURE_DICTIONARY.csv'),index=False)
    print(f'Wrote {len(d)} feature definitions')


if __name__ == '__main__':
    main()
