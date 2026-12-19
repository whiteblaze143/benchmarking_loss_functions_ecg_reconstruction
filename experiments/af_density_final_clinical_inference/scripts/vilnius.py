"""Aggregate clinical metadata and matched external sensitivity; no patient identifiers exported."""
from common import *
from timelines import DATA, PRIVATE
from importlib.util import spec_from_file_location,module_from_spec
from selection_adjustment import history_terms


def main():
    path=ROOT/'experiments/af_density_longitudinal_phenotype/10_aggregate_zenodo_baseline_characteristics.py'
    spec=spec_from_file_location('metadata_parser',path);module=module_from_spec(spec);spec.loader.exec_module(module)
    rows=module.workbook_rows(DATA/'subject_info.xlsx');head1,head2=rows[:2];records=rows[2:];header=[head2[i] or head1[i] if i<len(head1) else head2[i] for i in range(max(len(head1),len(head2)))]
    metadata={int(row[0]):row for row in records if row and row[0]};assert len(metadata)==39
    ecg_ids={int(p.stem.split('_')[0]) for p in DATA.glob('*_ECG.mat')};assert set(metadata)==ecg_ids
    d=reference('zenodo',False);d['metadata_index']=d.raw_patient.astype(str).str.extract(r'(\d+)')[0].astype(int);assert set(d.metadata_index)<=set(metadata)
    cohorts={'monitored':set(metadata),'eligible':set(d.metadata_index),'density_defined':set(d.loc[d.d10.notna(),'metadata_index'])};out=[]
    for name,ids in cohorts.items():
        for i,field in enumerate(header[1:],1):
            vals=[metadata[pt][i] if i<len(metadata[pt]) else '' for pt in ids];known=[v for v in vals if v not in ['', '?']];numeric=[module.numeric(v) for v in known];numeric=[v for v in numeric if v is not None]
            if i in [2,3,4]:summary=f'median {np.median(numeric):.1f}, IQR {np.quantile(numeric,.25):.1f}–{np.quantile(numeric,.75):.1f}' if numeric else '—'
            elif i in [30,31]:summary='free text recorded'  # never export medication text
            else:summary='; '.join(f'{int(v) if float(v).is_integer() else v}: {numeric.count(v)}' for v in sorted(set(numeric)))
            out.append(dict(population=name,field=field or f'Column {i+1}',field_index=i+1,patients=len(ids),available=len(known),missing=len(ids)-len(known),aggregate_summary=summary))
    pd.DataFrame(out).to_csv(OUT/'vilnius_clinical_metadata.csv',index=False)
    d['age']=d.metadata_index.map(lambda pt:module.numeric(metadata[pt][2]));d['sex']=d.metadata_index.map(lambda pt:module.numeric(metadata[pt][1]));d=d[d.d10.notna()]
    rows=[]
    for pop,x in [('zenodo',d),('pooled_sensitivity',pd.concat([reference('holter'),d],ignore_index=True))]:
        for m,cols in [('burden',MODELS['M3']),('history',MODELS['M5'])]+([('age_sensitivity',['d10','b10','age']),('sex_sensitivity',['d10','b10','sex'])] if pop=='zenodo' else []):
            fit,_,_=fitted(x.dropna(subset=cols),cols);rows.extend(dict(population=pop,**r) for r in estimates(fit,m,x.dropna(subset=cols)))
    pd.DataFrame(rows).to_csv(OUT/'vilnius_final_summary.csv',index=False)
    influence=pd.read_csv(OUT/'patient_influence_summary.csv');influence[influence.population=='zenodo'].to_csv(OUT/'vilnius_influence_summary.csv',index=False)
    print('Vilnius metadata linkage and summaries verified',flush=True)


if __name__=='__main__':main()
