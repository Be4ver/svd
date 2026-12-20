#!/usr/bin/env python3
"""Measure the effect of retaining the short-side basis through extra iterations.

Only work counts and errors. The CPU QR, rounded FP64 projection and blocked
Jacobi model are shared with compact_trial. The 64-column runs assess seed
quality, not the cost of the AIV ring finish, which has a different schedule.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import tempfile

import numpy as np

import experiment as ex
from compact_trial import CompactSolver


def plans(n):
    if n==64:
        # Test cheap seeds separately from delaying the right multiplication.
        return {p+'_retained': (p,True,1) for p in ('qr','gram','prefix','fold')}
    if n==320:
        return {f'{p}_{form}_{k}':(p,form=='retained',k)
                for p in ('anti','qr') for form in ('restored','retained') for k in (1,2)}
    raise ValueError('expected short dimension of 64 or 320')


def right_bases(x,solver,b):
    m,n=x.shape
    r=ex.economic(x)[1]
    if n==320:
        vt=solver.solve(r,b,True,seed=True)
        u=ex.economic(r@vt.T)[0]
        yield 'anti',ex.economic((u.T@r).T)[0]
    yield 'qr',ex.economic(r.T)[0]
    if n==64:
        yield 'gram',ex.economic(x.T@x)[0]
        # The first two panels alone can miss a subspace supported later.
        # These two projections are diagnostics, not automatic policies.
        yield 'prefix',ex.economic(ex.economic(x[:2*n])[1].T)[0]
        folded=x[:2*n].copy()
        for i in range(2*n,m,2*n):
            chunk=x[i:i+2*n]
            folded[:len(chunk)]+=chunk
        yield 'fold',ex.economic(ex.economic(folded)[1].T)[0]


def compare(x,ref,scale,solver,seed_block,block):
    m,n=x.shape
    plan=plans(n)
    prefix=(4,8) if n==320 else (0,1)
    for seed,v in right_bases(x,solver,seed_block):
        product=(x.astype('f8')@v.astype('f8')).astype('f4')
        q,r=ex.economic(product)
        for label,(origin,retained,steps) in plan.items():
            if seed!=origin:
                continue
            # Only the short-side output needs V when retained. The
            # post-refresh QR of B B^T acts entirely on the left.
            work=r if retained else r@v.T
            left=q
            for _ in range(1,steps):
                z=ex.economic(work@work.T)[0]
                work=z.T@work
                left=left@z
            stats,(basis,s,vt)=solver.solve(work,block,prefix,vectors=True)
            u=left@basis
            if retained:
                vt=vt@v.T
            metrics=ex.accuracy(ref,s*scale,u,vt)
            if not all(math.isfinite(v) for v in metrics.values()):
                raise ValueError('non-finite accuracy metric')
            stats.update(variant=label,seed_policy=seed,retained=retained,steps=steps,
                         accuracy=metrics)
            yield stats


def run(a,solver,case,row,prior):
    key,m,n,c,seed=(int(row[k]) for k in ('case_id','m','n','cond_exp','seed'))
    if m<=n or m%64 or m<2*n and n==64:
        raise ValueError('expected an aligned tall benchmark input')
    meta=dict(scope='cpu_work_only',case_id=key,case=case,m=m,n=n,cond_exp=c,seed=seed,
              seed_block=prior['seed_block'],finish_block=prior['finish_block'],
              source_sha256=ex.sha(Path(__file__)),solver_sha256=ex.sha(a.library),
              experiment_sha256=ex.sha(Path(ex.__file__)),generator_sha256=ex.sha(a.generator),
              input_sha256=prior['input_sha256'])
    path=a.out/f'{key}.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if any(saved[k]!=v for k,v in meta.items()) or set(saved['results'])!=set(plans(n)):
            raise ValueError(f'incompatible result {key}')
        return
    with tempfile.TemporaryDirectory(prefix='svd-retain-') as td:
        folder=Path(td)
        ex.make_input(case,folder,a.generator,None)
        if ex.sha(folder/'A_batch.bin')!=meta['input_sha256']:
            raise ValueError(f'wrote an input different from case {key}')
        ref=ex.reference(folder,m,n)
        x=ref[0].astype('f4')
        scale=np.float32(math.ldexp(1.,min(127,math.frexp(float(np.abs(x).max()))[1])))
        x/=scale
        results={r['variant']:r for r in compare(x,ref,scale,solver,meta['seed_block'],meta['finish_block'])}
        if set(results)!=set(plans(n)):
            raise ValueError(f'incomplete comparison for {key}')
        meta['results']=results
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(meta,sort_keys=True,allow_nan=False)+'\n')
        tmp.replace(path)
        print(key,[(k,r['b_updates'],float('%.3g'%r['accuracy']['s_max']))
                   for k,r in results.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('csv','generator','library','history','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case-ids',nargs='+',required=True,type=int)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    model=CompactSolver(args.library,args.workers)
    with gzip.open(args.history,'rt') as stream:
        history={int(r['source_row']['case_id']):r for r in map(json.loads,stream)}
    for tag,source in ex.cases_from_csv(args.csv,args.case_ids):
        run(args,model,tag,source,history[int(source['case_id'])])
