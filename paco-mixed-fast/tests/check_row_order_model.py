#!/usr/bin/env python3
"""Test one inverse-permutation publisher and all Q row consumers in CAModel."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from check_camodel import simulate, sha

LAYOUTS=('map','tall','wide')


def inputs(m,batch,layout,seed):
    if not (8<=m<=8192 and 1<=batch<=8 and (layout=='map' or m<=320)):
        raise ValueError('orders 8..8192, batches 1..8, Q tests limited to 320 rows')
    rng=np.random.default_rng(seed)
    norms=np.stack([rng.permutation(m)+1 for _ in range(batch)]).astype('f4')
    width=(m+63)//64*64 if layout=='tall' else m
    source=None
    if layout!='map':
        source=np.arange(1,1+batch*width**2,dtype='f4').reshape(batch,width,width)
    return norms,source


def compare(norms,source,order,inverse,restored):
    batch,m=norms.shape
    expected=(-norms).argsort(axis=1)
    reverse=expected.argsort(axis=1)
    a=dict(order_misses=int((order!=expected).sum()),inverse_misses=int((inverse!=reverse).sum()))
    if source is not None:
        # Deliberately compute the oracle from the norms, not the device map.
        wanted=np.take_along_axis(source[:,:m,:],reverse[:,None,:],axis=2)
        a.update(q_misses=int((restored!=wanted).sum()),
                 repeated_first=int((restored==source[:,:m,:1]).sum()),
                 elements=int(wanted.size))
    return a


def run(args,m,batch,layout):
    name=f'order_{m}_{batch}_{layout}'
    norms,source=inputs(m,batch,layout,args.seed)
    mp=((m+63)//64)*64
    print(name,flush=True)
    with tempfile.TemporaryDirectory(prefix='svd-order-') as td:
        data=Path(td)
        norms.tofile(data/'A_batch.bin')
        if source is not None:
            source.tofile(data/'init.bin')
        stats=simulate(args,data,args.out,name,['order',m,batch,LAYOUTS.index(layout),0,0])
        order,inverse=[np.fromfile(data/f,'i4').reshape(batch,mp)[:,:m]
                       for f in ('order.bin','inverse.bin')]
        q=None
        if source is not None:
            q=np.fromfile(data/'Q.bin','f4').reshape(batch,m,m)
        errors=compare(norms,source,order,inverse,q)
        stats.update(scope='camodel',m=m,batch=batch,layout=layout,seed=args.seed,
                     binary=sha(args.binary),source=sha(Path(__file__)),**errors)
        (args.out/(name+'.json')).write_text(json.dumps(stats,indent=2)+'\n')
        print(name,errors,flush=True)
        if any(v for k,v in errors.items() if k.endswith('_misses')):
            raise ValueError('incorrect row order or recovery')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['85x1xtall','43x2xwide','128x1xtall',
                                             '65x3xwide','2049x2xmap','8192x1xmap'])
    p.add_argument('--timeout',type=int,default=5400)
    p.add_argument('--seed',type=int,default=2108)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        m,b,layout=case.split('x')
        if layout not in LAYOUTS:
            p.error('layout must be map, tall or wide')
        run(args,int(m),int(b),layout)


if __name__=='__main__':
    main()
