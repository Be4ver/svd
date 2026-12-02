#!/usr/bin/env python3
"""Archive Gram-fusion evidence; retain and hash large device outputs on server."""
import argparse
import json
from pathlib import Path
import tarfile
from verify_shape_support import sha256

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path,required=True)
a=p.parse_args()
r=Path(__file__).resolve().parents[1]
records=r/'artifacts/gram-fusion-20261129'
files=list(records.rglob('*'))+list((r/'logs').glob('*'))
included={};server_only=[]
for path in sorted(set(files)):
    if not path.is_file() or path.name=='evidence-manifest.json' or '__pycache__' in path.parts:continue
    rel=path.relative_to(r).as_posix();size=path.stat().st_size
    v=dict(bytes=size,sha256=sha256(path))
    small_record=path.suffix in {'.json','.log','.txt','.md','.py','.cpp','.csv','.npy'} and size<=8*1024**2
    input_matrix=path.name=='A_batch.bin' and path.parent.name=='input'
    if small_record or input_matrix or (path.suffix=='.bin' and size<=1024**2):included[rel]=v
    else:server_only.append(dict(relative_path=rel,server_path=str(path),**v))
manifest=records/'evidence-manifest.json'
manifest.write_text(json.dumps(dict(server_root=str(r),included=included,server_only=server_only,
    note='Inputs, reference values, logs and records mirrored locally. Large raw outputs retained on server.'),indent=2)+'\n')
with tarfile.open(a.archive,'w:gz') as tar:
    for rel in included:tar.add(r/rel,arcname=rel)
    tar.add(manifest,arcname=manifest.relative_to(r).as_posix())
print(json.dumps(dict(included=len(included),server_only=len(server_only),archive_bytes=a.archive.stat().st_size)))
