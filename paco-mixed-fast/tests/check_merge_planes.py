#!/usr/bin/env python3
"""Require bitwise-identical compensated projections under CAModel."""
import argparse
import json
import math
from pathlib import Path
import re
import tempfile
from check_camodel import sha, simulate


def shape(text):
    match=re.fullmatch(r'([1-9]\d*)x([1-9]\d*)',text)
    if not match:
        raise argparse.ArgumentTypeError('use MxN')
    m,n=map(int,match.groups())
    if max(m,n)>8192:
        raise argparse.ArgumentTypeError('unsupported dimension')
    return m,n


def check(a,m,n,cancel):
    name=f'{a.mode}_{m}_{n}_{int(cancel)}'
    params=[a.mode,m,n,int(cancel),0,0]
    record=dict(scope='camodel_with_cpu_reference_ops',binary=sha(a.binary))
    print('checking',name,flush=True)
    with tempfile.TemporaryDirectory(prefix='svd-projection-') as folder:
        record.update(simulate(a,Path(folder),a.out,name,params))
    text=(a.out/(name+'.log')).read_text()
    label='right' if a.mode=='projection' else a.mode
    prefix=f'{label},{m},{n},{int(cancel)},'
    match=re.findall(r'^'+re.escape(prefix)+r'([^,]+),0,0,bitwise_equal$',text,re.M)
    if len(match)!=1:
        raise ValueError('projection comparison did not complete')
    error=float(match[0])
    if not math.isfinite(error) or not 0<=error<=(2e-4 if cancel else 3e-7):
        raise ValueError('invalid reference error')
    record.update(bitwise=True,relative_frobenius=error)
    (a.out/(name+'.json')).write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')
    print(name,record['model_ticks'],error,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mode',choices=('stacked','projection','packed-columns'),default='stacked')
    p.add_argument('--shapes',nargs='+',type=shape,required=True)
    p.add_argument('--timeout',type=int,default=7200)
    p.add_argument('--cancellation',nargs='+',type=int,choices=(0,1),default=[0,1])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for m,n in a.shapes:
        for value in a.cancellation:
            check(a,m,n,bool(value))
