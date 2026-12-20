#!/usr/bin/env python3
"""Track the spread of row correlations at fixed bases. No device timing."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
HISTORY=HERE.parents[1]/'evidence/aspect/history8000/fixed_basis.csv'
TOL=2.5*2**-23


def correlations(w):
    """One entry for i<j. Rank the rows only for measuring distance here."""
    n=w.shape[0]
    if w.shape!=(n,n) or n<8 or n%8:
        raise ValueError('expected a square matrix of order divisible by 8')
    lengths=np.linalg.norm(w.astype('f8'),axis=1)
    if not (np.isfinite(lengths).all() and np.all(lengths>0)):
        raise ValueError('nonpositive or nonfinite norm')
    order=np.argsort(-lengths,kind='stable')
    z=w[order].astype('f8')/lengths[order,None]
    # In-place absolute value keeps the largest scratch matrix at n*n.
    g=z@z.T
    np.abs(g,out=g)
    del z
    counts=np.zeros(n,'i8')
    squares=np.zeros(n,'f8')
    for d in range(1,n):
        x=g.diagonal(d)
        counts[d]=np.count_nonzero(x>TOL)
        squares[d]=np.dot(x,x)
    count=int(counts.sum())
    if not count:
        raise ValueError('unexpected empty off-diagonal for this spectrum')
    cdf=np.cumsum(counts)
    ans=dict(active=count,near=int(cdf[n//8]),far=int(count-cdf[n//4]),
             median=int(1+np.count_nonzero(cdf[1:]<.5*count)),
             p95=int(1+np.count_nonzero(cdf[1:]<.95*count)),
             squares=float(squares.sum()),near_squares=float(squares[:n//8+1].sum()))
    return ans


def measure(a):
    from experiment import Solver, make_input, sha, prepare, economic
    solver=Solver(a.library,a.workers)
    a.out.mkdir(parents=True,exist_ok=True)
    n=8000
    for row in csv.DictReader(a.fixed.read_text().splitlines()):
        k=int(row['kappa_target'])
        if k not in a.kappa:
            continue
        name=f"gen{int(math.log10(k))}_{n}_{n}_{row['seed']}"
        with tempfile.TemporaryDirectory(prefix='svd-spacing-') as d:
            root=Path(d)
            make_input(name,root,a.generator,None)
            src=root/'A_batch.bin'
            digest=sha(src)
            if digest!=row['input_sha256']:
                raise ValueError('generated input differs from the fixed-basis record')
            x=np.fromfile(src,'f4').reshape(n,n)
        x/=np.float32(2.**math.frexp(float(np.max(np.abs(x))))[1])
        for sort in (False,True):
            cfg=dict(scope='cpu_work_only',n=n,kappa=k,seed=int(row['seed']),sort=sort,
                     input_sha256=digest,seed_block=64,tol=TOL,solver_sha256=sha(a.library),
                     generator_sha256=sha(a.generator),source_sha256=sha(Path(__file__)),
                     model_sha256=sha(HERE/'experiment.py'))
            out=a.out/f"{k}_{int(sort)}.json"
            if out.exists():
                if json.loads(out.read_text())['config']!=cfg:
                    raise ValueError('incompatible prior run')
                continue
            left,w=prepare(solver,x,64,sort,'circle')
            del left
            steps=[]
            for step in range(1,6):
                if step>1:
                    q=economic(w@w.T)[0]
                    w=q.T@w
                    del q
                r=correlations(w)
                steps.append(r)
                print(k,sort,step,r['active'],r['near'],r['far'],r['p95'],flush=True)
            temp=out.with_suffix('.part')
            temp.write_text(json.dumps(dict(config=cfg,steps=steps),sort_keys=True,allow_nan=False)+'\n')
            temp.replace(out)
            del w


def report(a):
    rows=[]
    common=set()
    fixed=list(csv.DictReader(a.fixed.read_text().splitlines()))
    for row in fixed:
        k=int(row['kappa_target'])
        for sort in (False,True):
            obj=json.loads((a.out/f"{k}_{int(sort)}.json").read_text())
            cfg=obj['config']
            common.add(tuple(cfg[s] for s in ['seed','solver_sha256','generator_sha256',
                                               'source_sha256','model_sha256']))
            n=cfg['n']
            total=n*(n-1)//2
            if (n!=8000 or cfg['scope']!='cpu_work_only' or cfg['seed_block']!=64
                    or cfg['sort']!=sort or cfg['tol']!=TOL or cfg['kappa']!=k
                    or cfg['input_sha256']!=row['input_sha256'] or cfg['seed']!=int(row['seed'])
                    or len(obj['steps'])!=5):
                raise ValueError('inconsistent spacing data')
            for step,r in enumerate(obj['steps'],1):
                count=r['active']
                if not (0<count<=total and 0<=r['near']<=count-r['far']<=count
                        and 1<=r['median']<=r['p95']<n and 0<=r['near_squares']<=r['squares']<=total
                        and r['squares']>=count*TOL*TOL):
                    raise ValueError('inconsistent histogram')
                rows.append(dict(target=k,seed=cfg['seed'],row_order='norm' if sort else 'none',
                    steps=step,active=count,active_pct=round(100*count/total,5),
                    rank_distance_median=r['median'],rank_distance_p95=r['p95'],
                    within_1000=r['near'],beyond_2000=r['far'],
                    rms=round(math.sqrt(r['squares']/total),10),
                    within_1000_energy_pct=round(100*r['near_squares']/r['squares'],6)))
    if len(rows)!=40 or len(common)!=1 or any(len(d)!=64 for d in next(iter(common))[1:]):
        raise ValueError('incomplete or mixed study')
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    result=a.out/'spacing.csv'
    data=f.getvalue().encode()
    if a.write:
        result.write_bytes(data)
    if result.read_bytes()!=data:
        raise ValueError('out of date spacing results')
    print(len(rows),'CPU correlation measurements verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE.parents[1]/'evidence/aspect/spacing')
    p.add_argument('--fixed',type=Path,default=HISTORY)
    p.add_argument('--library',type=Path)
    p.add_argument('--generator',type=Path)
    p.add_argument('--kappa',type=int,nargs='+',choices=(100,10000,1000000,100000000),
                   default=[100,10000,1000000,100000000])
    p.add_argument('--workers',type=int,default=4,choices=range(1,21))
    p.add_argument('--write',action='store_true',help='refresh summary from all eight JSON records')
    a=p.parse_args()
    if a.library or a.generator:
        if not a.library or not a.generator or a.write:
            p.error('use --library and --generator together to measure, then --write to summarize')
        measure(a)
    else:
        report(a)
