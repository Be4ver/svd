#!/usr/bin/env python3
"""Check input permutation, thin/full Q, R-only and tail panels on logical NPU 1."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from balance_guard import run_cli
from benchmark_aspect import raw
from benchmark_balance import cases_from_csv, make_input, sha
from validate_mixed import preflight


QR_EDGES=('gen4_65_33_463','gen6_129_63_464','gen4_385_129_465','gen6_2049_193_466',
          'gen4_4097_65_467','gen4_6145_95_468','gen4_8192_129_469',
          'gen8_193_65_470','gen6_127_95_471','gen4_129_129_472')


def check(a,m,n,data,sort,form,out,log):
    want=form!='r'
    result=out/form
    cmd=[str(a.probe.resolve()),'1',str(m),str(n),'1','40','100',
         '--precision','mixed','--input-dir',str(data),'--output-dir',str(result),
         '--repeat','4','--qr-row-order',sort,'--qr-q',form if want else 'auto']
    if not want: cmd.append('--r-only')
    preflight(log)
    start=log.tell()
    run_cli(cmd,log)
    log.flush()
    with open(log.name,'rb') as f:
        f.seek(start)
        s=f.read().decode(errors='replace')
    samples=[(int(x),float(y)) for x,y in re.findall(r'thin=(\d) device_ms=([0-9.e+E-]+)',s)]
    if len(samples)!=4 or not all(x==(form=='thin') and math.isfinite(y) and y>0 for x,y in samples):
        raise ValueError('missing QR times')
    x=raw(data/'A_batch.bin',(m,n)).astype(float)
    r=raw(result/'R.bin',(n,n)).astype(float)
    record=dict(m=m,n=n,sort=sort,form=form,samples_ms=[t[1] for t in samples],
                device_ms=median(t[1] for t in samples[1:]),sha_r=sha(result/'R.bin'))
    if sort=='norm':
        order=np.fromfile(result/'order.bin',np.uint32)
        if not np.array_equal(np.sort(order),np.arange(m)):
            raise ValueError('invalid permutation')
        norm=np.linalg.norm(x[order],axis=1)
        if np.any(np.diff(norm)>norm.max()*2e-6):
            raise ValueError('not sorted by row norm')
        record['sha_order']=sha(result/'order.bin')
    g=x.T@x
    err=np.linalg.norm(r.T@r-g)/np.linalg.norm(g)
    if np.any(np.tril(r,-1)) or not err<5e-5:
        raise ValueError(f'incorrect R or large Gram discrepancy {err}')
    record['gram_error']=err
    if want:
        q=raw(result/'Q.bin',(m,n)).astype(float)
        recon=np.linalg.norm(q@r-x)/np.linalg.norm(x)
        orth=np.linalg.norm(q.T@q-np.eye(n))/math.sqrt(n)
        if not recon<5e-5 or not orth<5e-5:
            raise ValueError(f'QR verification failed {recon} {orth}')
        record.update(reconstruction=recon,orthogonality=orth)
    elif (result/'Q.bin').exists():
        raise ValueError('R-only produced Q')
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('probe','generator','csv','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--case-ids',type=int,nargs='+',default=[4,545,1987,1988])
    p.add_argument('--tails',action='store_true',help='also use generated nonmultiple edge cases')
    p.add_argument('--orders',nargs='+',choices=('norm','none'),default=['norm','none'])
    a=p.parse_args()
    names=[x[0] for x in cases_from_csv(a.csv,a.case_ids)]
    if a.tails:
        names.extend(QR_EDGES)
    a.out.mkdir(parents=True,exist_ok=True)
    for name in names:
        record=dict(input=name,binary_sha256=sha(a.probe),generator_sha256=sha(a.generator),trials=[])
        with TemporaryDirectory(prefix='qr-test-') as td, (a.out/(name+'.log')).open('w') as log:
            data,m,n=make_input(name,Path(td),a.generator,None)
            record['input_sha256']=sha(data/'A_batch.bin')
            for sort in a.orders:
                trials=[check(a,m,n,data,sort,form,Path(td)/sort,log) for form in ('full','thin','r')]
                for key in ('sha_r','sha_order'):
                    if len({item.get(key) for item in trials})!=1:
                        raise ValueError(f'{name} different {key} across Q options')
                record['trials']+=trials
                print(name,sort,[x['device_ms'] for x in trials],trials[1]['reconstruction'],flush=True)
        (a.out/(name+'.json')).write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
