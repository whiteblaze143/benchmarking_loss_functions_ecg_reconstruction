#!/home/mithunmanivannan/.venv/bin/python3
"""
EP-DENSITY-AF Stage 0 (Task B): Source-Level Annotation Capability Inspection.
Inspects ONLY technical schema, WFDB symbol inventories, and HDF5 structure across
IRIDIA-AF, SHDB-AF, and LTAFDB. Does NOT compute patient-level ectopic counts,
ectopic clustering, or density-ectopy outcomes.
"""
import json
from pathlib import Path
import h5py
import pandas as pd
import wfdb

OUT_DIR = Path(__file__).resolve().parents[1] / "provenance"

def inspect_wfdb_cohort(name: str, data_dir: Path):
    recs = sorted({p.stem for p in data_dir.glob("*.hea")})
    atr_syms, atr_aux, qrs_syms = set(), set(), set()
    fs_set = set()
    n_atr, n_qrs = 0, 0
    for r in recs:
        hdr = wfdb.rdheader(str(data_dir / r))
        fs_set.add(float(hdr.fs))
        if (data_dir / f"{r}.atr").exists():
            n_atr += 1
            ann = wfdb.rdann(str(data_dir / r), "atr")
            atr_syms.update(ann.symbol)
            atr_aux.update(a.strip("\x00 ") for a in ann.aux_note if a.strip("\x00 "))
        if (data_dir / f"{r}.qrs").exists():
            n_qrs += 1
            qnn = wfdb.rdann(str(data_dir / r), "qrs")
            qrs_syms.update(qnn.symbol)
    return {
        "cohort": name,
        "n_hea_records": len(recs),
        "n_atr_records": n_atr,
        "n_qrs_records": n_qrs,
        "sampling_freq_hz": sorted(fs_set),
        "atr_beat_and_marker_symbols": sorted(atr_syms),
        "atr_aux_notes_unique": sorted(atr_aux),
        "qrs_symbols": sorted(qrs_syms),
    }

def inspect_iridia(ir_dir: Path):
    meta_csv = ir_dir / "iridia-af-metadata-v1.0.1.csv"
    meta_cols = list(pd.read_csv(meta_csv, nrows=2).columns) if meta_csv.exists() else []
    h5_files = sorted((ir_dir / "ecg_hdf5").glob("*.h5"))
    h5_keys = {}
    if h5_files:
        with h5py.File(h5_files[0], "r") as f:
            h5_keys = {k: (list(f[k].shape) if isinstance(f[k], h5py.Dataset) else list(f[k].keys())) for k in f.keys()}
    return {
        "cohort": "IRIDIA-AF",
        "n_h5_files": len(h5_files),
        "metadata_columns": meta_cols,
        "sample_h5_structure": h5_keys,
    }

def main():
    shdb_info = inspect_wfdb_cohort("SHDB-AF", Path("/data/mithunmanivannan/datasets/shdb_af"))
    ltafdb_info = inspect_wfdb_cohort("LTAFDB", Path("/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference"))
    iridia_info = inspect_iridia(Path("/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1"))

    report = {"SHDB-AF": shdb_info, "LTAFDB": ltafdb_info, "IRIDIA-AF": iridia_info}
    (OUT_DIR / "LOCAL_TECHNICAL_SCHEMA_INVENTORY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
