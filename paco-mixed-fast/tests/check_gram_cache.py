#!/usr/bin/env python3
"""Compare the two CUBE Gram layouts and the assembled AIV input bit for bit."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from check_camodel import simulate, sha


def check(a, d, cp, rnd, pattern):
    b=d//2
    tag=f'd{d}_k{cp}_r{rnd}'
    method=('compare','full','store','reuse').index(pattern)
    if method:
        tag+='_'+pattern
    rng=np.random.default_rng(cp+d+rnd)
    x=rng.standard_normal((4,b,cp)).astype(np.float32)
    x*=np.geomspace(1.,1e-5,4*b).astype('f4').reshape(4,b,1)
    with tempfile.TemporaryDirectory(prefix='svd-gram-') as td:
        data=Path(td)
        x.tofile(data/'A_batch.bin')
        rec=simulate(a,data,a.out,tag,['gram',d,cp,rnd,method&1,method>>1])
        rec['pattern']=pattern
        g=np.fromfile(data/'G.bin',np.float32).reshape(7,d,d)
        merged=np.fromfile(data/'assembled.bin',np.float32).reshape(2,d,d)
        cache=g[6].reshape(4,b,b)
        errors=[]
        for i in range(4):
            start=i%2*b
            if cache[i].tobytes()!=g[i//2,start:start+b,start:start+b].tobytes():
                raise ValueError('cache storage does not match original diagonal')
        for p in range(2):
            i=p if rnd==1 else p*2
            j=i^(rnd+1)
            z=np.vstack((x[i],x[j])).astype(float)
            ref=z@z.T
            expected=g[4+p]
            if not np.isfinite(expected).all() or not np.isfinite(merged[p]).all():
                raise ValueError('missing Gram panel')
            if merged[p].tobytes()!=expected.tobytes():
                diff=np.abs(merged[p]-expected)
                where=np.unravel_index(diff.argmax(),diff.shape)
                raise ValueError(f'assembled Gram differs at {p} {where} by {diff[where]}')
            if g[2+p].ravel()[:b*b].tobytes()!=expected[:b,b:].tobytes():
                raise ValueError('compact cross term mismatch')
            if not np.isnan(g[2+p].ravel()[b*b:]).all():
                raise ValueError('overran compact cross term')
            errors.append(float(np.linalg.norm(expected-ref)/np.linalg.norm(ref)))
        if max(errors)>2e-5:
            raise ValueError('bad full Gram against FP64')
        rec.update(scope='simulator_only',binary=sha(a.binary),rows=sha(data/'A_batch.bin'),
                   merged=sha(data/'assembled.bin'),gram_error=max(errors),bitwise=True)
        print(tag,max(errors),rec['model_ticks'],flush=True)
        (a.out/(tag+'.json')).write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--widths',type=int,nargs='+',default=[1024,1056,8000])
    p.add_argument('--dims',type=int,nargs='+',choices=[64,128],default=[64,128])
    p.add_argument('--timeout',type=int,default=5400)
    p.add_argument('--msprof',action='store_true',help='export the mixed CUBE/vector simulator dump')
    p.add_argument('--rounds',type=int,nargs='+',choices=[1,2],default=[1,2])
    p.add_argument('--patterns',nargs='+',choices=['compare','full','store','reuse'],default=['compare'])
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for width in args.widths:
        if width<=0 or width>8192 or width%32:
            p.error('expected a positive multiple of 32 through 8192')
        for dim in args.dims:
            for rnd in args.rounds:
                for pattern in args.patterns:
                    check(args,dim,width,rnd,pattern)
