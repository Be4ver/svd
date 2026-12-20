#!/usr/bin/env python3
"""CPU check of a tiled QR + compensated projection, independent of the device.
LAPACK models the local QR and replaces both Jacobi solves. No device timings.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import qr, svd

from benchmark_aspect import accuracy, sha
from reference_projection import project


def tiled_qr(x, edge):
    """Triangularize the two leftmost live blocks of each adjacent row pair."""
    n=x.shape[0]
    if x.shape!=(n,n) or n not in (3*edge,4*edge) or x.dtype!=np.float32:
        raise ValueError('expected a 3 or 4 tile FP32 square')
    q=np.eye(n,dtype=x.dtype)
    r=x.copy()
    count=n//edge
    for j in range(count-1):
        start=j*edge
        stop=start+2*edge
        for i in range(count-2,j-1,-1):
            rows=slice(i*edge,(i+2)*edge)
            if np.any(r[rows,:start]):
                raise AssertionError('left region is not zero')
            local,tri=qr(r[rows,start:stop],mode='economic')
            r[rows,start:stop]=tri
            if stop<n:
                r[rows,stop:]=local.T@r[rows,stop:]
            q[:,rows]=q[:,rows]@local
    if np.count_nonzero(np.tril(r,-1)):
        raise AssertionError('non-triangular output')
    return q,r


def model(x,edge):
    n=x.shape[0]
    scale=np.float32(math.ldexp(1.,math.frexp(np.abs(x).max())[1]))
    a=x/scale
    left,b=tiled_qr(a,edge)
    q64,r64=left.astype('f8'),b.astype('f8')
    resid=float(np.linalg.norm(q64@r64-a)/np.linalg.norm(a.astype('f8')))
    orth=float(np.linalg.norm(q64.T@q64-np.eye(n))/math.sqrt(n))
    # The seed only proposes directions. It does not supply any final values.
    right=svd(b.astype('f2').astype('f8'),full_matrices=False)[2].astype('f4')
    for i in range(3):
        q,_=tiled_qr(b@right.T,edge)
        left=left@q
        b=project(a,left) if i==0 else q.T@b
        right=b
    j,s,vt=svd(b.astype('f8'),full_matrices=False)
    u=left@j.astype('f4')
    ref=x.astype('f8')
    stats=accuracy((ref,*svd(ref,full_matrices=False)),s.astype('f4')*scale,u,vt.astype('f4'))
    if max(orth,resid,stats['reconstruction'],stats['u_orth'],stats['v_orth'])>5e-5 or (
            stats['uv_sign_mismatches'] or stats['s_max']>1e-3):
        raise ValueError('numerical check failed '+str(stats))
    return dict(qr_reconstruction=resid,qr_orth_rms=orth,accuracy=stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generator',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--edges',type=int,nargs='+',default=[64,128])
    p.add_argument('--exponents',type=int,nargs='+',default=[0,2,4,6,8])
    p.add_argument('--seed',type=int,default=2108)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    spec=importlib.util.spec_from_file_location('generator',a.generator)
    gen=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    import hashlib
    for edge in a.edges:
        for count in (3,4):
            n=edge*count
            for exponent in a.exponents:
                path=a.out/f'e{exponent}_n{n}_h{edge}_s{a.seed}.json'
                if path.exists():
                    raise ValueError('output exists '+str(path))
                x=gen.generate_batch(n,n,1,10**exponent,seed=a.seed,dtype=np.float32,verbose=False)[0][0]
                r=model(x,edge)
                r.update(scope='cpu_tiled_square',n=n,edge=edge,exponent=exponent,seed=a.seed,
                         generator=sha(a.generator),source=sha(Path(__file__)),
                         input_sha256=hashlib.sha256(x.tobytes()).hexdigest())
                path.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
                print(path.stem,r['qr_reconstruction'],r['accuracy']['s_max'],flush=True)


if __name__=='__main__':
    main()
