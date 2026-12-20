#!/usr/bin/env python3
"""Measure work with shortened matchings, full re-entry and the original pivot tests."""
import argparse
import ctypes as ct
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
import experiment as ex


def experiments():
    # Preserve the original seed and QR when comparing FP32 schedules.
    return {prefix+name:(False,seed,policy,extra)
            for prefix,seed,extra in (('','anti',0),('extra_','anti',1),('qr_','qr',0))
            for name,policy in (('anti',(0,1)),('p2d8',(2,8)),('p4d8',(4,8)),
                                ('p4d16',(4,16)),('p4d32',(4,32)),('p6d16',(6,16)))}


class CompactSolver(ex.Solver):
    def __init__(self,library,workers):
        super().__init__(library,workers)
        ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        self.lib.compact_layout.argtypes=[ct.c_int]*3+[ip]*3
        self.lib.compact_layout.restype=ct.c_int
        self.source=ex.sha(Path(__file__))
        self.layout_source=ex.sha(Path(__file__).with_name('compact_layout.cpp'))

    @lru_cache(maxsize=32)
    def prefix(self,nb,passes,width):
        pairs=np.empty((2*width,nb//2,2),np.int32)
        real=np.empty(pairs.shape[:2],np.int32)
        ownership=np.empty(40,np.int32)
        if self.lib.compact_layout(nb,passes,width,pairs,real,ownership)!=2*width:
            raise ValueError('invalid configuration for compact prefix')
        if not np.all(np.sort(pairs.reshape(-1,nb))==np.arange(nb)):
            raise ValueError('repeated or missing endpoint')
        real=real.astype(bool)
        a,b=pairs[real].T
        i,j=np.triu_indices(nb,1)
        inside=j-i<=width
        if not np.array_equal(np.sort(nb*a+b),(nb*i+j)[inside]):
            raise ValueError('band coverage mismatch')
        return pairs,real,ownership

    def solve(self,matrix,b,anti,seed=False,vectors=False,cap=40):
        if seed:
            return super().solve(matrix,b,anti,seed=True)
        passes,divider=anti
        n=matrix.shape[0]
        nb=2*((n+2*b-1)//(2*b))
        width=max(1,nb//divider) if passes else 0
        if not 4<=nb<=256 or not passes<cap<=40:
            raise ValueError('expected 4..256 blocks and at least one complete sweep')
        if not passes:
            stats,factors=super().solve(matrix,b,True,vectors=vectors,cap=cap)
        else:
            stats,factors=self.finish(matrix,b,nb,passes,width,vectors,cap)
        slots=(nb//2)*(2*width*passes+(nb-1)*(stats['sweeps']-passes))
        stats.update(passes=passes,radius=width,slots=slots,padding=passes*width*(width+1)//2,
                     compact_source=self.source,layout_source=self.layout_source)
        return stats,factors

    def finish(self,matrix,b,nb,passes,width,vectors,cap):
        n=matrix.shape[0]
        scale=np.abs(matrix).max()
        x=np.zeros((nb*b,n),'f4')
        x[:n]=matrix*(np.float32(1)/scale)
        q=np.eye(nb*b,dtype='f4') if vectors else None
        prefix,valid,ownership=self.prefix(nb,passes,width)
        complete,offsets,_=self.schedule(nb,True,False)
        versions=np.zeros(nb,np.int32)
        # A newly changed row receives a greater generation than every
        # previous one. Thus max(a,b) changes whenever either row changes.
        last=np.full((2,nb,nb),-1,np.int32)
        grams,changes,hits,rounds,pivots=np.zeros((5,20),np.int64)
        history=[]
        epoch=0
        threads=min(self.workers,1+n//1024,nb//2)
        with ex.ThreadPoolExecutor(max_workers=threads) as pool,ex.single_blas():
            for sweep in range(cap):
                old=int(changes.sum())
                initial=sweep<passes
                for r,ij in enumerate(prefix if initial else complete):
                    cross=int(r>0)
                    lo,hi=ij.min(axis=1),ij.max(axis=1)
                    newest=versions[ij].max(axis=1)
                    need=last[cross,lo,hi]<newest
                    if initial:
                        need&=valid[r]
                    elif sweep==passes and r==0:
                        need[:]=True
                    epoch+=1
                    if not need.any():
                        continue
                    last[cross,lo[need],hi[need]]=newest[need]
                    pairs=ij[need]
                    cores=(offsets[r,need]+ownership[sweep])%20
                    np.add.at(grams,cores,1)
                    if not initial and r and b in (32,64) and n>=1024:
                        np.add.at(hits,cores[newest[need]<epoch-1],1)
                    ids=(pairs[:,:,None]*b+np.arange(b)).reshape(-1,2*b)
                    recheck=int(cross or sweep>0)
                    if threads==1 or len(ids)<2*threads:
                        stats=self.rotate(x,q,ids,b,cross,False,recheck)
                    else:
                        work=[pool.submit(self.rotate,x,q,t,b,cross,False,recheck)
                              for t in np.array_split(ids,threads)]
                        stats=np.concatenate([f.result() for f in work])
                    active=stats[:,0]>0
                    versions[pairs[active]]=epoch
                    np.add.at(changes,cores[active],1)
                    np.add.at(pivots,cores,stats[:,0])
                    np.add.at(rounds,cores,stats[:,1])
                history.append(int(changes.sum())-old)
                if not initial and not history[-1]:
                    break
        stats=dict(active_history=history,converged=history[-1]==0 and len(history)>passes,sweeps=len(history))
        for key,total in (('gram',grams),('b_updates',changes),('diagonal_hits',hits),
                          ('rounds',rounds),('pivots',pivots)):
            stats[key]=int(total.sum())
            stats[key+'_by_core']=total.tolist()
        if not vectors:
            return stats,None
        lengths=np.linalg.norm(x,axis=1)
        ix=np.argsort(-lengths,kind='stable')[:n]
        if not np.all(lengths[ix]>0):
            raise ValueError('unexpected rank loss')
        return stats,(q[ix,:n].T,lengths[ix]*scale,x[ix]/lengths[ix,None])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('csv','generator','library','history','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case-ids',nargs='+',required=True,type=int)
    p.add_argument('--variants',nargs='+',choices=experiments(),default=['anti','p4d8','p4d16'])
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.reference=True
    solver=CompactSolver(a.library,a.workers)
    with gzip.open(a.history,'rt') as stream:
        prev={int(r['source_row']['case_id']):r for r in map(json.loads,stream)}
    ex.VARIANTS.update(experiments())
    for tag,row in ex.cases_from_csv(a.csv,a.case_ids):
        ex.run_case(a,solver,tag,row,prev[int(row['case_id'])])
