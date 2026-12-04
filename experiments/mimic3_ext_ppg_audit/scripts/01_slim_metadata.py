"""Stream the 4.9 GB metadata.csv into a slim parquet (selected columns only)."""
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
ROOT = "/data/mithunmanivannan/datasets/mimic3_ext_ppg"
OUT = "/home/mithunmanivannan/projects/benchmarking_loss_functions_ecg_reconstruction/experiments/mimic3_ext_ppg_audit/work/metadata_slim.parquet"
cols = ["record_id","event_id","segment_id","signal_file_name","patient","folder_path","start_segment","start_record",
        "event_time","event_rhythm","vector_10s_ecg_sqi","vector_10s_pleth_sqi","vector_10s_abp_sqi","resp_sqi",
        "subject_id","hadm_id","icustay_id","strat_fold"]
w = None; n = 0
for ch in pd.read_csv(f"{ROOT}/metadata.csv", usecols=cols, chunksize=500_000, dtype=str):
    # SQI columns are 3-element list strings; keep only whether any element is non-nan
    for c in ["vector_10s_ecg_sqi","vector_10s_pleth_sqi","vector_10s_abp_sqi"]:
        ch[c + "_has"] = ch[c].fillna("").str.contains(r"\d", regex=True) & ~ch[c].fillna("").str.fullmatch(r"\[nan, nan, nan\]")
        ch[c] = ch[c].str.slice(0, 60)
    ch["resp_has"] = ch["resp_sqi"].notna()
    ch = ch.drop(columns=["resp_sqi"])
    t = pa.Table.from_pandas(ch, preserve_index=False)
    if w is None: w = pq.ParquetWriter(OUT, t.schema)
    w.write_table(t); n += len(ch); print(n, flush=True)
w.close(); print("rows", n)
