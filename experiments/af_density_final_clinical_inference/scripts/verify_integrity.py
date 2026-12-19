"""Verify prior checksums without changing locked work, and new output scope."""
import hashlib
import re
import subprocess
from pathlib import Path
import pandas as pd
from common import BASE,ROOT,OUT

LOCKED_NAMES=['af_density_termination','af_termination_survival_benchmark','af_termination_four_cohort_extension','af_termination_four_cohort_audit_v2','spitaler_aligned_af_entrenchment','af_density_multiday_termination','af_density_continuity_v5','af_density_longitudinal_phenotype','af_density_clinical_revision','entrench_af']


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def verify():
    paths=[ROOT/'experiments'/d for d in LOCKED_NAMES]
    subprocess.run(['git','diff','--exit-code','bfa51e5a','--',*[str(p.relative_to(ROOT)) for p in paths]],cwd=ROOT,check=True,capture_output=True)
    registries=[*[(p/'SHA256SUMS') for p in paths if (p/'SHA256SUMS').exists()],ROOT/'experiments/af_density_termination/survivalpfn/BASELINE_SHA256SUMS',ROOT/'experiments/entrench_af/results/reproducibility_freeze_run_20261128T042010Z_cc84d8b0/input_dataset_checksums.sha256']
    records=[]
    original=Path('/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction')
    for registry in registries:
        for line in registry.read_text().splitlines():
            match=re.match(r'^([0-9a-f]{64})\s+\*?(.*)$',line)
            if not match:continue
            expected,name=match.groups();directory=registry.parent.parent if registry.name=='BASELINE_SHA256SUMS' else registry.parent;p=(directory/name).resolve();resolved=p
            # Private locked outputs are kept in the primary worktree, not copied into the isolated one.
            if not p.exists() and p.is_relative_to(ROOT):
                fallback=original/p.relative_to(ROOT)
                if fallback.exists():resolved=fallback
            actual=sha(resolved) if resolved.is_file() else 'missing'
            status='verified' if expected==actual else 'generated_cache_difference' if '__pycache__' in p.parts else 'missing' if actual=='missing' else 'preexisting_checksum_difference'
            records.append(dict(registry=str(registry.relative_to(ROOT)),status=status))
    manifest=ROOT/'experiments/af_density_clinical_revision/MANIFEST.md'
    for line in manifest.read_text().splitlines():
        match=re.search(r'\]\(([^)]+)\).*`([0-9a-f]{64})`',line)
        if match:
            name,expected=match.groups();p=manifest.parent/name;records.append(dict(registry=str(manifest.relative_to(ROOT)),status='verified' if p.is_file() and sha(p)==expected else 'preexisting_checksum_difference'))
    out=pd.DataFrame(records).groupby(['registry','status']).size().unstack(fill_value=0).reset_index();out.to_csv(OUT/'prior_checksum_verification.csv',index=False)
    forbidden={'patient_id','recording_id','episode_id','raw_patient','patient','record'}
    for p in OUT.glob('*.csv'):assert not forbidden.intersection(pd.read_csv(p,nrows=0).columns),p
    assert not list(BASE.glob('**/*.parquet'))
    print(out.to_string(index=False),flush=True)


if __name__=='__main__':verify()
