#!/usr/bin/env python3
"""Identify baseline inputs to the build without copying either project."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGES=('paco-mixed-q-ns','paco-mixed-vlow')
HERE=Path(__file__).resolve().parents[1]


def hashes(folder):
    root=folder.resolve(strict=True)
    keys=[root/'CMakeLists.txt']
    for d in ('src','scripts','tests'):
        keys.extend(p for p in (root/d).rglob('*')
                    if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts
                    and p.suffix not in ('.pyc','.pyo'))
    return {f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(keys)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=HERE.parent)
    p.add_argument('--record',type=Path)
    args=p.parse_args()
    values={name:hashes(args.parent/name) for name in PACKAGES}
    if args.record:
        with args.record.open('x',encoding='utf8') as out:
            json.dump(values,out,indent=2,sort_keys=True)
            out.write('\n')
        return 0
    reference=json.loads((HERE/'evidence/baseline_sources.json').read_text(encoding='utf8'))
    failures=0
    for name,files in values.items():
        expected=reference[name]
        keys=set(expected)|set(files)
        bad=sorted(k for k in keys if files.get(k)!=expected.get(k))
        print(name,len(keys)-len(bad),'of',len(keys),'files match')
        for k in bad:
            print('  different or missing:',k)
        failures+=len(bad)
    return int(failures>0)


if __name__=='__main__':
    sys.exit(main())
