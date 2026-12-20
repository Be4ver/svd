#!/usr/bin/env python3
"""Compare isolated AIV Gram corrections/rotations bit for bit on CANN CAModel."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from benchmark_balance import sha
from check_camodel import simulate


def cases(d,cp,half=False,only_cross=False,light=False):
    """Alternating full and cross jobs include spurious and real Gram candidates."""
    n=d//2
    tol=np.float32(2.5*2**-23)
    rng=np.random.default_rng(68314+d)
    count=6 if light else 14
    x=np.zeros((count,d,cp),np.float32)
    g=np.empty((count,d,d),np.float32)
    for job in range(count):
        group=job//2
        cross=only_cross or job%2
        diag=np.geomspace(1.,.1,d,dtype=np.float32)
        x[job,:,:d]=np.diag(diag)
        if group==5:
            x[job,:,:d]+=rng.standard_normal((d,d))*(.2/np.sqrt(d))
        pairs=[]
        for p in range([0,1,1,8,9,0,4][group]):
            i=n-1-p
            j=n+(3*p+n-1)%n
            if not cross and p%2==0:
                i,j=2*n-2-2*p,2*n-1-p*2
            # The simulated Gram may have a spurious entry or wrong sign.
            # Refinement must read the frozen FP32 row data to correct it.
            factor=[0,0,-2.5,1.4,1.1,0,.75][group]
            if half: factor=.05/tol
            x[job,j,i]=factor*tol*diag[j]
            pairs.append((i,j))
        a=x[job].astype(float)
        g[job]=a@a.T
        for i,j in pairs:
            if not half:
                g[job,i,j]=g[job,j,i]=1.75*tol*diag[i]*diag[j]
        if group==6 and not half:
            g[job,0,n]=g[job,n,0]=.999999*tol*diag[0]*diag[n]
    return x,g


def check(a,d):
    cp=max(1024 if d==128 else d,a.width)
    x,g=cases(d,cp,a.half,a.cross,a.light)
    signature=f"d{d}_k{cp}"+('_half' if a.half else '')+('_cross' if a.cross else '')+('_light' if a.light else '')
    params=['pairs',d,cp,len(x),int(a.cross),int(a.half)]
    last=None
    for binary in a.binaries:
        tag=binary.parent.name+'_'+signature
        print('checking',tag,flush=True)
        with tempfile.TemporaryDirectory(prefix='svd-rotation-') as td:
            work=Path(td)
            x.tofile(work/'A_batch.bin')
            g.tofile(work/'G.bin')
            out=simulate(SimpleNamespace(binary=binary,timeout=a.timeout,msprof=a.msprof),work,a.out,tag,params)
            out.update(scope='camodel_only',binary_sha256=sha(binary),rows=sha(work/'A_batch.bin'),
                       gram=sha(work/'G.bin'),rotation=sha(work/'R.bin'),flags=sha(work/'flags.bin'))
            flags=np.fromfile(work/'flags.bin',np.float32).reshape(len(x),8)
            r=np.fromfile(work/'R.bin',np.float16 if a.half else np.float32).reshape(g.shape).astype(float)
            if not np.isfinite(r).all() or np.any(flags!=flags[:,0,None]):
                raise ValueError('non-finite rotations or inconsistent flags')
            if not a.half and (np.any(flags[:4]) or not np.all(flags[4:6]==1)):
                raise ValueError('wrong correction of spurious/real candidates')
            if not np.array_equal(r[0],np.eye(d)) or not np.array_equal(r[1],np.eye(d)):
                raise ValueError('inactive jobs must be identity transforms')
            orth=np.linalg.norm(r@r.transpose(0,2,1)-np.eye(d),axis=(1,2))/np.sqrt(d)
            if orth.max()>(.05 if a.half else 1e-5):
                raise ValueError('non-orthogonal rotation')
            out.update(orth=orth.tolist(),active=flags[:,0].tolist())
            print(tag,out['model_ticks'],out['errors'],orth.max(),out['rotation'][:12],flush=True)
            (a.out/(tag+'.json')).write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
            hashes=(out['rotation'],out['flags'])
            if last is not None and last!=hashes:
                raise ValueError('rotation or status changed')
            last=hashes


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binaries',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dims',type=int,choices=[32,64,128],nargs='+',default=[32,64])
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--half',action='store_true')
    p.add_argument('--cross',action='store_true')
    p.add_argument('--light',action='store_true')
    p.add_argument('--msprof',action='store_true',help='export msprof op simulator instruction counts')
    p.add_argument('--timeout',type=int,default=5400)
    a=p.parse_args()
    if not (32<=a.width<=8192 and not a.width%32): p.error('invalid width')
    a.out.mkdir(exist_ok=True,parents=True)
    for d in a.dims: check(a,d)
