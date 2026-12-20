"""Inspect the remote public ZIP index through bounded byte-range requests."""
import io
import json
from pathlib import Path
import requests
import zipfile

META='https://zenodo.org/api/records/8405941'
OUT=Path('outputs/audit_v2')

class RemoteZipFile(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.position=0;self.session=requests.Session();self.total=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if self.position<0:raise ValueError('negative seek')
        return self.position
    def read(self,size=-1):
        if size is None or size<0:size=self.size-self.position
        size=min(size,self.size-self.position)
        if size<=0:return b''
        start=self.position;end=start+size-1
        with self.session.get(self.url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=60) as r:
            if r.status_code!=206:raise RuntimeError(f'expected HTTP 206, got {r.status_code}')
            if not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise RuntimeError('range mismatch')
            data=r.content
        if len(data)!=size:raise RuntimeError('short range response')
        self.position+=size;self.total+=size
        return data


def main():
    j=requests.get(META,timeout=30);j.raise_for_status();file=next(x for x in j.json()['files'] if x['key']=='iridia-af-records-v1.0.1.zip');remote=RemoteZipFile(file['links']['self'],file['size'])
    with zipfile.ZipFile(remote) as z:
        members=z.infolist();labels=[x for x in members if 'label' in x.filename.lower() and x.filename.lower().endswith('.csv')]
        summary={'archive_bytes':file['size'],'archive_members':len(members),'label_csv_members':len(labels),'label_csv_uncompressed_bytes':sum(x.file_size for x in labels),'label_csv_compressed_bytes':sum(x.compress_size for x in labels),'index_download_bytes':remote.total,'example_member_names':[x.filename for x in labels[:4]]}
    (OUT/'iridia_remote_index_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
