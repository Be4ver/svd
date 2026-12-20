#!/usr/bin/env python3
"""Paired host study for middle widths, not an estimate of NPU time.

Use the original QR and solver model, retaining the short-side basis when
specified. Compare the same default 4-pass compact prefix for all four
variants. All variants have an FP64 reference for the same FP32 bytes.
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
    if not 576<=n<=5184:
        raise ValueError('expected mid-sized benchmark')
    steps=3 if n<2048 else 4
    # The control matches the original aspect preset on these sizes.
    return {'aspect':('anti',False,steps),'factor':('anti',True,steps),
            'qr':('qr',True,steps),'short':('qr',True,steps-1)}


def right_bases(x,solver,b):
    r=ex.economic(x)[1]
    vt=solver.solve(r,b,True,seed=True)
    u=ex.economic(r@vt.T)[0]
    yield 'anti',ex.economic((u.T@r).T)[0]
    yield 'qr',ex.economic(r.T)[0]


def compare(x,ref,scale,solver,seed_block,block):
    m,n=x.shape
    plan=plans(n)
    prefix=(4,16)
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
    if m<=n or m%64 or n%64:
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
    with tempfile.TemporaryDirectory(prefix='svd-medium-') as td:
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
