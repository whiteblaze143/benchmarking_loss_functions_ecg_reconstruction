"""Save a checksum-addressed copy of the analysis and its local outputs."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tarfile

root=Path(__file__).resolve().parent
keep=["configs","literature","quality_control","tables","figures","clinical_review","reports","tests"]
files=sorted(
    [*root.glob("*.py"),root/"README.md",root/"run_experiments.sh"]
    +[p for name in keep for p in (root/name).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
)
hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
manifest=dict(repository_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
              python=subprocess.check_output(["python","--version"],text=True).strip(),
              packages={name:version(name) for name in
                        ["numpy","pandas","pyarrow","scipy","statsmodels","matplotlib","wfdb","h5py","pypdf"]},
              files=hashes)
contents=json.dumps(manifest,indent=2,sort_keys=True).encode()
destination=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/"results"
run=destination/("sha256_"+hashlib.sha256(contents).hexdigest()[:16])
run.mkdir(exist_ok=True,parents=True)
manifest_path=run/"manifest.json"
bundle=run/"analysis.tar.gz"
if bundle.exists():
    assert manifest_path.read_bytes()==contents
else:
    manifest_path.write_bytes(contents)
    with tarfile.open(bundle,"x:gz") as output:
        for p in files:
            output.add(p,arcname=p.relative_to(root))
with tarfile.open(bundle,"r:gz") as output:
    for name,expected in hashes.items():
        item=output.extractfile(name)
        assert item is not None and hashlib.sha256(item.read()).hexdigest()==expected
print(run)
