#!/usr/bin/env python3
"""Independent TSQR/AV factor check. CPU only. No NPU timing.

Use the staged FP32 matrix and the existing exact-dot digit reference.
LAPACK replaces both Householder and the final Jacobi, so the result tests
the mathematical composition and rounding, not Ascend kernel behavior.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import qr, svd

from benchmark_aspect import accuracy, raw
from benchmark_balance import sha
from benchmark_supplement import records, require, verify
from reference_projection import project


def bounds(m,n,leaf):
    parts=(m+leaf-1)//leaf
    require(2<=parts<=4 and m%64==leaf%64==n%64==0 and
            128<=n<=512 and 64<=leaf<=8192,'TSQR shape')
    q,r=divmod(m//64,parts)
    ends=[64*(q*i+min(i,r)) for i in range(parts+1)]
    require(ends[-1]==m and 2*n<=ends[-1]-ends[-2] and ends[1]<=leaf,'leaf extent')
    return ends


def tsqr(x,leaf,need_q=True):
    m,n=x.shape
    ends=bounds(m,n,leaf)
    blocks=[]
    factors=[]
    for first,last in zip(ends,ends[1:]):
        if need_q:
            q,r=qr(x[first:last],mode='economic')
            blocks.append(q)
        else:
            r=qr(x[first:last],mode='r')[0][:n]
        factors.append(r)
    root,top=qr(np.vstack(factors),mode='economic')
    if not need_q:
        return None,top
    return np.vstack([q@root[i*n:(i+1)*n] for i,q in enumerate(blocks)]),top


def model(x,leaf=8192):
    m,n=x.shape
    ends=bounds(m,n,leaf)
    norm=np.max(np.abs(x))
    require(norm>0 and np.isfinite(norm),'nonzero finite input required')
    scale=np.float32(math.ldexp(1.,min(127,math.frexp(norm)[1])))
    a=x/scale
    _,r0=tsqr(a,leaf,False)
    v,_=qr(r0.T,mode='economic')
    # Reduction length n, never m. Chunk columns to limit host memory.
    av=np.vstack([project(v,a[k:k+2048].T) for k in range(0,m,2048)])
    q1,r1=tsqr(av,leaf)
    q2,_=qr(r1@r1.T,mode='economic')
    b=q2.T@r1
    j,s,wt=svd(b.astype(np.float64),full_matrices=False)
    u=q1@(q2@j.astype(np.float32))
    vt=wt.astype(np.float32)@v.T
    sigma=s.astype(np.float32)*scale
    ref=x.astype(np.float64)
    exact=svd(ref,full_matrices=False)
    err=accuracy((ref,*exact),sigma,u,vt)
    require(err['s_max']<1e-3 and max(err[k] for k in
            ['reconstruction','u_orth','v_orth'])<5e-5 and not err['uv_sign_mismatches'],
            'failed CPU reference '+str(err))
    return dict(partition=ends,accuracy=err)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('csv','generator','spool','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case-ids',type=int,nargs='+')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    digest=sha(a.generator)
    for name,r in records(a):
        dest=a.out/(r['case_id']+'.json')
        folder,input_sha=verify(a,r,digest)
        require(not dest.exists(),'output already present')
        result=model(raw(folder/'A_batch.bin',(int(r['m']),int(r['n']))))
        result.update(source=r,scope='cpu_tsqr_composition',input_sha256=input_sha,
                      generator=digest,script=sha(Path(__file__)))
        dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        print(name,result['partition'],result['accuracy']['s_max'],flush=True)


if __name__=='__main__':
    main()
