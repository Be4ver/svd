#!/usr/bin/env python3
"""Check saved FP64 reference spectra against the actual input bytes."""
import argparse
import json
from pathlib import Path
import numpy as np
import scipy.linalg as la
from benchmark_fast import sha


def audit(manifest, input_root, generated, selected):
    inputs=manifest['inputs']
    for case in sorted(inputs, key=lambda c: (inputs[c]['n'], c)):
        entry=inputs[case]
        d=input_root/case/'input'
        if not (d/'A_batch.bin').is_file() or not (d/'sigma_ref.npy').is_file():
            d=generated/case/'input'
        if sha(d/'A_batch.bin')!=entry['input_sha256'] or sha(d/'sigma_ref.npy')!=entry['ref_sha256']:
            raise ValueError('mismatched reference or input for '+case)
        n=entry['n']
        x=np.fromfile(d/'A_batch.bin',np.float32).reshape(n,n).astype(np.float64)
        ref=np.load(d/'sigma_ref.npy')
        rel=abs(la.norm(x)-la.norm(ref))/la.norm(ref)
        if not np.isfinite(rel) or rel>=1e-11:
            raise ValueError('inconsistent Frobenius norm '+case)
        row=dict(case=case,n=n,energy_norm_relative=float(rel),**{k:entry[k] for k in
                 ('input_sha256','ref_sha256','kappa')})
        if case in selected:
            s=la.svd(x,full_matrices=False,compute_uv=False,check_finite=True,
                     lapack_driver='gesvd')
            worst=np.max(np.abs(s-ref)/ref)
            if not np.isfinite(worst) or worst>=1e-6:
                raise ValueError('inconsistent FP64 SVD '+case)
            row.update(gesvd_max_relative=float(worst),
                       gesvd_rel_s=float(la.norm(s-ref)/la.norm(ref)))
        yield row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','input-root','generated','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--recompute',nargs='*',default=['kappa1e8_1024','kappa1e8_4096',
                   'haar1e8_4096','kappa1e8_8192','clustered_8192'])
    args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    if set(args.recompute)-set(manifest['inputs']):
        p.error('recompute cases missing from manifest')
    rows=[]
    for record in audit(manifest,args.input_root,args.generated,args.recompute):
        print(record['case'],record['energy_norm_relative'],record.get('gesvd_max_relative',''),flush=True)
        rows.append(record)
        args.out.write_text(json.dumps(rows,indent=2,allow_nan=False))
