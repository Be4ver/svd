#!/usr/bin/env python3
"""Regenerate FP32 matrices in memory and compare with the recorded input hashes.

This checks generation only. The existing reference audit independently checks
the FP64 singular values and the validation of factors uses the actual inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

from benchmark_vlow_pipeline import make_matrix

ROOT = Path(__file__).resolve().parents[1]


def generate(case, n):
    kind, size = case.rsplit('_', 1)
    if int(size) != n:
        raise ValueError('case name and dimensions differ')
    if not kind.startswith('haar'):
        return make_matrix(n, n, kind, 0x51A7+n)
    rng = np.random.default_rng(51213+n)
    left = la.qr(rng.standard_normal((n, n)), mode='economic')[0]
    right = la.qr(rng.standard_normal((n, n)), mode='economic')[0]
    s = np.geomspace(1., 1./float(kind[4:]), n)
    return ((left*s) @ right.T).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'evidence/campaign/manifest.json')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--out', type=Path)
    opt = parser.parse_args()
    source = json.loads(opt.manifest.read_text(encoding='utf-8'))['inputs']
    cases = opt.cases or sorted(source, key=lambda k: (source[k]['n'], k))
    records = []
    for case in cases:
        entry = source[case]
        n = entry['n']
        a = generate(case, n)
        if a.dtype != np.float32 or a.shape != (n,n) or not np.all(np.isfinite(a)):
            raise ValueError('invalid generation for '+case)
        actual = hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
        del a
        equal = actual == entry['input_sha256']
        records.append(dict(case=case, n=n, regenerated=actual, equal=equal))
        print(case, 'match' if equal else 'different', flush=True)
    if opt.out:
        opt.out.write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')
    return int(not all(r['equal'] for r in records))


if __name__ == '__main__':
    raise SystemExit(main())
