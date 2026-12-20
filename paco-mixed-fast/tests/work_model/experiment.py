#!/usr/bin/env python3
"""Offline estimates of Jacobi work. Never measure or predict device time here."""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.linalg import qr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from benchmark_aspect import accuracy, reference
from benchmark_balance import cases_from_csv, make_input, sha


@contextmanager
def single_blas():
    # Keep the generator at its original thread count. Tiny independent
    # SGEMMs during the solver compete with each other if BLAS also fans out.
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        lib=next((Path(np.__file__).resolve().parents[1]/'numpy.libs').glob('*openblas*'))
        blas=ct.CDLL(str(lib))
        threads=blas.openblas_get_num_threads64_()
        try:
            blas.openblas_set_num_threads64_(1)
            yield
        finally:
            blas.openblas_set_num_threads64_(threads)
    else:
        with threadpool_limits(limits=1,user_api='blas'):
            yield


class Solver:
    def __init__(self,library,workers):
        self.workers=workers
        self.lib=ct.CDLL(str(library.resolve()))
        fp=np.ctypeslib.ndpointer(dtype=np.float32,ndim=3,flags='C_CONTIGUOUS')
        ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        i=ct.c_int
        self.lib.pairing.argtypes=[i,i,i,ip,ip]
        self.lib.pairing.restype=None
        self.lib.rotate_pairs.argtypes=[fp,fp,i,i,i,ct.c_float,ip,fp,i,i]
        self.lib.rotate_pairs.restype=i

    @lru_cache(maxsize=16)
    def schedule(self,nb,anti,seed):
        idx=np.empty((nb-1,nb//2,2),np.int32)
        order=np.empty((nb-1)*(nb//2)+1,np.int32)
        self.lib.pairing(nb,anti,seed,idx,order)
        # Parallel updates require disjoint rows. Check both disjointness
        # and complete coverage before releasing the GIL inside the workers.
        if not np.all(np.sort(idx.reshape(nb-1,nb))==np.arange(nb)):
            raise ValueError('an endpoint occurs more than once in a round')
        pair=np.sort(idx,axis=2)
        if np.unique(pair[:,:,0]*nb+pair[:,:,1]).size!=nb*(nb-1)//2:
            raise ValueError('pair order has gaps')
        return idx,order[:-1].reshape(nb-1,nb//2),int(order[-1])

    def rotate(self,x,q,ids,b,cross,seed,refine):
        z=x[ids]
        g=z@z.transpose(0,2,1)
        if not np.isfinite(g).all():
            raise ValueError('non-finite input Gram')
        rotations=np.empty_like(g)
        stats=np.empty((len(g),2),np.int32)
        if self.lib.rotate_pairs(g,rotations,len(g),b,cross,.01 if seed else 2.5*2**-23,
                                 stats,z,x.shape[1],refine):
            raise ValueError('unsupported pivot width')
        active=stats[:,0]>0
        if active.any():
            ids=ids[active]
            t=rotations[active]
            if seed:
                t=t.astype('f2').astype('f4')
            update=t@z[active]
            x[ids]=update.astype('f2') if seed else update
            if q is not None:
                q[ids]=t@q[ids]
        return stats

    def solve(self,matrix,b,anti,seed=False,vectors=False,cap=40):
        n=matrix.shape[0]
        if matrix.shape!=(n,n) or not 1<=n<=8192 or b not in (16,32,64):
            raise ValueError('expected a square short-side problem for the blocked solver')
        nb=2*((n+2*b-1)//(2*b))
        x=np.zeros((nb*b,n),'f4')
        scale=np.max(np.abs(matrix))
        x[:n]=matrix*(np.float32(1)/scale)
        if seed:
            x=x.astype('f2').astype('f4')
        q=np.eye(nb*b,dtype='f4') if vectors else None
        idx,offsets,shift=self.schedule(nb,anti,seed)
        versions=np.zeros(nb,np.int32)
        checked=np.full((nb-1,nb//2),-1,np.int32)
        grams,changes,hits,rounds,pivots=np.zeros((5,20),np.int64)
        history=[]
        cache=(not seed and b in (32,64) and 4<=nb<=256 and n>=1024)
        threads=min(self.workers,1+n//1024,nb//2)
        with ThreadPoolExecutor(max_workers=threads) as pool,single_blas():
            for sweep in range(1 if seed else cap):
                old=int(changes.sum())
                for r,(ij,slots) in enumerate(zip(idx,offsets)):
                    epoch=sweep*(nb-1)+r
                    newest=versions[ij].max(axis=1)
                    need=checked[r]<newest
                    if not need.any():
                        continue
                    checked[r]=newest
                    pairs=ij[need]
                    cores=(slots[need]+shift*sweep)%20
                    ids=(pairs[:,:,None]*b+np.arange(b)).reshape(-1,2*b)
                    np.add.at(grams,cores,1)
                    if cache and r and sweep:
                        np.add.at(hits,cores[newest[need]<epoch],1)
                    cross=int(r!=0)
                    refine=int(not seed and (cross or sweep>0))
                    if threads==1 or len(ids)<2*threads:
                        stats=self.rotate(x,q,ids,b,cross,seed,refine)
                    else:
                        batches=np.array_split(ids,threads)
                        futures=[pool.submit(self.rotate,x,q,t,b,cross,seed,refine) for t in batches]
                        stats=np.concatenate([f.result() for f in futures])
                    active=stats[:,0]>0
                    versions[pairs[active]]=epoch+1
                    np.add.at(changes,cores[active],1)
                    np.add.at(pivots,cores,stats[:,0])
                    np.add.at(rounds,cores,stats[:,1])
                count=int(changes.sum())-old
                history.append(count)
                if not count:
                    break
        lengths=np.linalg.norm(x,axis=1)
        ix=np.argsort(-lengths,kind='stable')[:n]
        if seed:
            return x[ix]/np.maximum(lengths[ix,None],1e-32)
        if (lengths[ix]<=0).any():
            raise ValueError('unexpected rank loss')
        stats=dict(active_history=history,converged=history[-1]==0,sweeps=len(history))
        for key,total in [('gram',grams),('b_updates',changes),('diagonal_hits',hits),
                          ('rounds',rounds),('pivots',pivots)]:
            stats[key]=int(total.sum())
            stats[key+'_by_core']=total.tolist()
        if vectors:
            return stats,(q[ix,:n].T,lengths[ix]*scale,x[ix]/lengths[ix,None])
        return stats,None


# Parameters are (sort before QR, seed order, FP32 order, extra steps).
VARIANTS={
    'base':(False,'circle',False,0), 'anti':(False,'anti',True,0),
    'norm':(True,'circle',False,0), 'norm_anti':(True,'anti',True,0),
    'seed_only':(False,'anti',False,0), 'finish_only':(False,'circle',True,0),
    'extra':(False,'circle',False,1), 'anti_extra':(False,'anti',True,1),
    'qr':(False,'qr',False,0), 'qr_anti':(False,'qr',True,0),
    'norm_qr':(True,'qr',False,0), 'qr_extra':(False,'qr',False,1),
}


def economic(a):
    return qr(a,mode='economic',check_finite=False)


def prepare(solver,x,block,sort,seed):
    # QR on FP32, then refresh from the original input. FP64 modeled
    # projection is rounded to FP32 once. This is not a CUBE emulation.
    m,n=x.shape
    perm=np.argsort(-np.linalg.norm(x,axis=1),kind='stable') if sort else np.arange(m)
    q0,r=economic(x[perm])
    if seed=='qr':
        if m==n:
            raise ValueError('QR-only seed requires a tall input')
        v=economic(r.T)[0]
    else:
        approx=solver.solve(r,block,seed=='anti',seed=True)
        u=economic(r@approx.T)[0]
        if m==n:
            left=np.empty_like(q0)
            left[perm]=q0@u
            work=(left.astype('f8').T@x.astype('f8')).astype('f4')
            return left,work
        v=economic((u.T@r).T)[0]
    t=(x.astype('f8')@v.astype('f8')).astype('f4')
    left,r2=economic(t)
    return left,r2@v.T

def run_case(args,solver,case,row,prior):
    key=int(row['case_id'])
    m,n=int(row['m']),int(row['n'])
    if n<64 or n%64:
        raise ValueError('work study targets the aligned blocked cases from the benchmark')
    seed_block,block=prior['seed_block'],prior['finish_block']
    baseline=next(p for p in prior['withU'] if p['variant']=='candidate')
    inputs=dict(scope='cpu_work_only',case=case,case_id=key,m=m,n=n,
                cond_exp=int(row['cond_exp']),seed=int(row['seed']),
                seed_block=seed_block,finish_block=block,previous_sweeps=baseline['sweeps'][1],
                generator_sha256=sha(args.generator),source_sha256=sha(Path(__file__)),
                solver_sha256=sha(args.library),reference=args.reference)
    with tempfile.TemporaryDirectory(prefix='svd-work-') as d:
        dest=Path(d)
        make_input(case,dest,args.generator,None)
        path=dest/'A_batch.bin'
        inputs['input_sha256']=sha(path)
        if inputs['input_sha256']!=prior['input_sha256']:
            raise ValueError('matrix bytes differ from the historical GPU/NPU run')
        ref=reference(dest,m,n) if args.reference else None
        x=np.fromfile(path,'f4').reshape(m,n)
    scale=np.float32(2.**min(127,math.frexp(float(np.max(np.abs(x))))[1]))
    x/=scale
    print('input',key,m,n,inputs['cond_exp'],inputs['input_sha256'][:12],flush=True)
    standard=1 if n<512 else 3 if n<2048 or n>=8192 else 4
    # Group plans so every schedule comparison reuses the same prepared
    # matrix for a given QR order and seed. Never cache inputs on disk.
    plans={}
    for variant in args.variants:
        sort,seed,anti,extra=VARIANTS[variant]
        target=args.out/f'{key}_{variant}.json'
        if target.exists():
            old=json.loads(target.read_text())
            if any(old[k]!=v for k,v in inputs.items()) or old['variant']!=variant:
                raise ValueError(f'incompatible previous record {target}')
            continue
        plans.setdefault((sort,seed),[]).append((standard+extra,anti,variant,target))
    for (sort,seed),items in plans.items():
        left,work=prepare(solver,x,seed_block,sort,seed)
        current=1
        for steps,anti,variant,target in sorted(items):
            while current<steps:
                z=economic(work@work.T)[0]
                work=z.T@work
                if ref is not None:
                    left=left@z
                current+=1
            stats,factors=solver.solve(work,block,anti,vectors=ref is not None)
            stats.update(inputs,variant=variant,steps=steps,sort=sort,
                         seed_policy=seed,finish_policy='anti' if anti else 'circle')
            if factors is not None:
                basis,s,vt=factors
                metrics=accuracy(ref,s*scale,left@basis,vt)
                if not all(math.isfinite(v) for v in metrics.values()):
                    raise ValueError('non-finite relative errors')
                stats['accuracy']=metrics
                del factors,basis,s,vt
            print('work',key,variant,*(stats[k] for k in
                  ('sweeps','b_updates','gram','diagonal_hits','converged')),flush=True)
            tmp=target.with_suffix('.part')
            tmp.write_text(json.dumps(stats,sort_keys=True,allow_nan=False)+'\n')
            tmp.replace(target)
        del left,work


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('csv','generator','library','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--history',type=Path,default=HERE.parents[1]/'evidence/balance/full/trials.jsonl.gz')
    p.add_argument('--case-ids',type=int,nargs='+',required=True)
    p.add_argument('--workers',type=int,default=2,help='CPU threads for independent pairs')
    p.add_argument('--reference',action='store_true',help='also form U and Vt and compare to DGESDD')
    p.add_argument('--variants',choices=VARIANTS,nargs='+',default=['base','anti','norm','norm_anti'])
    a=p.parse_args()
    if not 1<=a.workers<=20 or len(set(a.variants))!=len(a.variants):
        p.error('choose 1..20 workers and a list of distinct variants')
    solver=Solver(a.library,a.workers)
    a.out.mkdir(exist_ok=True,parents=True)
    with gzip.open(a.history,'rt') as f:
        previous={int(r['source_row']['case_id']):r for r in map(json.loads,f)}
    for case,row in cases_from_csv(a.csv,a.case_ids):
        run_case(a,solver,case,row,previous[int(row['case_id'])])


if __name__=='__main__':
    main()
