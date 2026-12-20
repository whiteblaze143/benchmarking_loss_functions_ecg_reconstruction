"""Retrieve only the 167 public ECG-label CSV members, using ZIP byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time
import zlib
import requests
import zipfile
from inspect_iridia_archive import RemoteZipFile,META

DEST=Path('outputs/audit_v2/iridia_real_bundle'); DEST.mkdir(parents=True,exist_ok=True)
META_LOCAL=Path('/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1/iridia-af-metadata-v1.0.1.csv')


def fetch(task):
    url,size,info=task;start=info.header_offset;length=30+len(info.filename.encode('utf-8'))+len(info.extra)+info.compress_size+512;end=min(size-1,start+length-1)
    parent=Path(info.filename).parent.name;name=Path(info.filename).name
    if not name.endswith('_ecg_labels.csv') or parent not in name:raise ValueError('unexpected member name')
    dest=DEST/parent/name
    if dest.exists():
        payload=dest.read_bytes()
        if len(payload)!=info.file_size or (zlib.crc32(payload)&0xffffffff)!=info.CRC:raise ValueError('existing label CRC/size mismatch')
        return 0,len(payload),hashlib.sha256(payload).hexdigest()
    for attempt in range(5):
        with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=60) as r:
            if r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                raw=r.content;break
            status=r.status_code;got_range=r.headers.get('Content-Range')
        if attempt==4:raise RuntimeError(f'server rejected exact bounded range (status={status}, content-range={got_range})')
        time.sleep(min(8,2**attempt))
    if len(raw)!=end-start+1:raise RuntimeError('incomplete range')
    header=struct.unpack('<4s5H3I2H',raw[:30]);assert header[0]==b'PK\x03\x04';fnlen,exlen=header[-2:];offset=30+fnlen+exlen;blob=raw[offset:offset+info.compress_size]
    if len(blob)!=info.compress_size:raise RuntimeError('local ZIP header larger than expected')
    payload=blob if info.compress_type==0 else zlib.decompress(blob,-15) if info.compress_type==8 else None
    if payload is None or len(payload)!=info.file_size or (zlib.crc32(payload)&0xffffffff)!=info.CRC:raise ValueError('ZIP member CRC/size mismatch')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
    return len(raw),len(payload),hashlib.sha256(payload).hexdigest()


def main():
    response=requests.get(META,timeout=30);response.raise_for_status();f=next(x for x in response.json()['files'] if x['key']=='iridia-af-records-v1.0.1.zip');remote=RemoteZipFile(f['links']['self'],f['size'])
    with zipfile.ZipFile(remote) as z:members=[i for i in z.infolist() if i.filename.endswith('_ecg_labels.csv')]
    if len(members)!=167:raise ValueError(f'expected 167 ECG label files, found {len(members)}')
    with ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(fetch,[(f['links']['self'],f['size'],i) for i in members]))
    target=DEST/META_LOCAL.name
    if target.exists() and target.resolve()!=META_LOCAL:raise FileExistsError(target)
    if not target.exists():target.symlink_to(META_LOCAL)
    summary={'source_record':'https://zenodo.org/records/8405941','archive_bytes':f['size'],'archive_checksum':f.get('checksum'),'label_files':len(out),'label_uncompressed_bytes':sum(x[1] for x in out),'index_transfer_bytes_this_attempt':remote.total,'label_range_transfer_bytes_this_attempt':sum(x[0] for x in out),'reused_verified_files':sum(x[0]==0 for x in out),'all_zip_member_crc_and_size_verified':True,'ecg_signals_downloaded':0}
    (Path('outputs/audit_v2')/'iridia_label_fetch_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
