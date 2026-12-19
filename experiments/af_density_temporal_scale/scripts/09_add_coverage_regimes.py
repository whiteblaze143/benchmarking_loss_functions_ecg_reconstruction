"""Derive 97.22% and 99% history-coverage risk sets from the inclusive 95% sets."""
from pathlib import Path
import importlib
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PRIVATE=Path('/data/mithunmanivannan/datasets/zenodo_23921320/temporal_scale_local/risksets')
sys.path.insert(0,str(ROOT/'experiments/af_termination_four_cohort_extension/scripts'))
extractor=importlib.import_module('02_build_four_cohort_manifests')
sys.path.insert(0,str(Path(__file__).parent))
builder=importlib.import_module('01_rebuild_timeframe_risksets')


def main():
    rows=[]
    for w in builder.W_MIN:
        source=PRIVATE/f'riskset_W{w}_L6_H60_coverage95.parquet'
        d=pd.read_parquet(source)
        for label,max_unknown in [('coverage9722',1-0.9722),('coverage99',0.01)]:
            x=d[d.historical_unknown_fraction<=max_unknown+1e-9].copy()
            # Recompute causal prior summaries after applying the eligibility rule.
            f4f5=[c for c in x if c.startswith(('f4_','f5_')) or c in ['prior_60min_termination_count','prior_60min_nontermination_count','prior_resolved_episode_count','prior_observed_af_mon_sec','prior_estimated_termination_probability']]
            x=extractor.add_causal_f4_f5(x.drop(columns=f4f5),landmark_sec=360,horizon_sec=3600)
            x['coverage_regime']=label
            x.to_parquet(PRIVATE/f'riskset_W{w}_L6_H60_{label}.parquet',index=False)
            rows.extend(builder.summarize(x,w,6,60,label))
    out=ROOT/'experiments/af_density_temporal_scale/results/coverage_97_99_eligibility.csv'
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f'Wrote {len(rows)} aggregate cohort rows to {out}')


if __name__=='__main__':main()
