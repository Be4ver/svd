#!/usr/bin/env python3
"""Exercise the exact digit streams, including multiple carries and padded DMA tails."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from check_camodel import simulate, sha
from reference_projection import expand


def vectors(m,n,mode,digits,large):
    cases=np.array([0.,1.,-1.,.5/64,-.5/64,127.5/64/256,0x7f7f80/2**30,0x7f7f7f/2**30],dtype='f4')
    u=np.r_[cases,np.nextafter(cases,np.float32(1)),np.nextafter(cases,np.float32(-1))]
    a=np.random.default_rng(64*m+n).uniform(-1,1,(m,n)).astype('f4')
    length=min(a.size,len(u))
    a.flat[:length]=np.clip(u[:length],-1,1)
    if large:
        a*=2
    y=expand(a,digits,large)
    if mode==1:
        y=y[::-1]
    elif mode==3:
        y=y.transpose(1,0,2)
    elif mode==4:
        if m!=n:
            raise ValueError('right basis must be square')
        buf=np.zeros((digits,n,digits,n),dtype='i1')
        for i in range(digits):
            buf[i,:,i:]=y[:digits-i].transpose(1,0,2)
        y=buf
    return a,np.ascontiguousarray(y)


def probe(a,m,n,mode,large):
    name=f'd{a.digits}_{m}_{n}_mode{mode}_large{int(large)}'
    print('checking',name,flush=True)
    x,y=vectors(m,n,mode,a.digits,large)
    with tempfile.TemporaryDirectory(prefix='svd-encoding-') as folder:
        root=Path(folder)
        x.tofile(root/'A_batch.bin')
        params=['digits',m,n,mode,int(large),0,a.digits]
        r=simulate(a,root,a.out,name,params)
        actual=sha(root/'digits.bin')
        if actual!=hashlib.sha256(y.tobytes()).hexdigest():
            raise ValueError('different signed digits '+name)
        r.update(scope='simulator_only',binary=sha(a.binary),input_sha256=sha(root/'A_batch.bin'),
                 size=y.size,output_sha256=actual)
    (a.out/(name+'.json')).write_text(json.dumps(r,allow_nan=False)+'\n')
    print(name,r['size'],r['model_ticks'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out','binary'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--digits',type=int,choices=(6,7),required=True)
    p.add_argument('--timeout',type=int,default=14400)
    p.add_argument('--large',type=int,choices=(0,1),nargs='+',default=[0,1])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for large in a.large:
        for m,n,mode in [(1,13,0),(173,127,1),(320,64,3),(64,64,4),
                         (576,320,3),(320,320,4),(577,321,0)]:
            probe(a,m,n,mode,large)
