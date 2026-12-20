#!/usr/bin/env python3
"""Compare widening and constant prefixes with the compact pair cache and FP64 references."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from compact_trial import CompactSolver
import experiment as ex


def experiments():
    # "d" is the divisor of the block count for the maximum radius.
    return {name:(False,'anti',divisors,0) for name,divisors in {
        'p4d16':(16,)*4,'p6d16':(16,)*6,
        'grow6d8':(64,32,16,8,8,8),'grow6d16':(128,64,32,16,16,16),
    }.items()}


class GrowingSolver(CompactSolver):
    def solve(self,matrix,b,anti,seed=False,vectors=False,cap=40):
        if seed:
            return super().solve(matrix,b,anti,seed=True)
        passes=len(anti)
        n=matrix.shape[0]
        nb=2*((n+2*b-1)//(2*b))
        width=[max(1,nb//d) for d in anti]
        if not 66<=nb<=256 or b!=32 or not 0<passes<cap<=40:
            raise ValueError('expected a balanced FP32 solve with 66..256 blocks of width 32')
        stats,factors=self.finish(matrix,b,nb,passes,width,vectors,cap)
        slots=(nb//2)*(2*sum(width)+(nb-1)*(stats['sweeps']-passes))
        stats.update(passes=passes,radius=width,slots=slots,padding=sum(w*(w+1)//2 for w in width),
                     growth_source=ex.sha(Path(__file__)),compact_source=self.source,layout_source=self.layout_source)
        return stats,factors

    def finish(self,matrix,b,nb,passes,width,vectors,cap):
        n=matrix.shape[0]
        scale=np.abs(matrix).max()
        x=np.zeros((nb*b,n),'f4')
        x[:n]=matrix*(np.float32(1)/scale)
        q=np.eye(nb*b,dtype='f4') if vectors else None
        complete,_,_=self.schedule(nb,True,False)
        versions=np.zeros(nb,np.int32)
        # A newly changed row receives a greater generation than every
        # previous one. Thus max(a,b) changes whenever either row changes.
        last=np.full((nb,nb),-1,np.int32)
        mode=np.full((nb,nb),-1,np.int32)
        grams,changes,hits,rounds,pivots=np.zeros((5,20),np.int64)
        history=[]
        epoch=0
        threads=min(self.workers,1+n//1024,nb//2)
        with ex.ThreadPoolExecutor(max_workers=threads) as pool,ex.single_blas():
            for sweep in range(cap):
                old=int(changes.sum())
                initial=sweep<passes
                if initial:
                    prefix,valid,_=self.prefix(nb,passes,width[sweep])
                for r,ij in enumerate(prefix if initial else complete):
                    cross=int(r>0)
                    lo,hi=ij.min(axis=1),ij.max(axis=1)
                    newest=versions[ij].max(axis=1)
                    need=(last[lo,hi]<newest)|(mode[lo,hi]!=cross)
                    if initial:
                        need&=valid[r]
                    elif sweep==passes and r==0:
                        need[:]=True
                    epoch+=1
                    if not need.any():
                        continue
                    last[lo[need],hi[need]]=newest[need]
                    mode[lo[need],hi[need]]=cross
                    pairs=ij[need]
                    # 20 AICs, two workers per core, advance the queue by
                    # exactly nb/2 slots per round, including all padding.
                    cores=(np.flatnonzero(need)+(epoch-1)*(nb//2))%20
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
    p.add_argument('--variants',nargs='+',choices=experiments(),default=list(experiments()))
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.reference=True
    solver=GrowingSolver(a.library,a.workers)
    with gzip.open(a.history,'rt') as stream:
        prev={int(r['source_row']['case_id']):r for r in map(json.loads,stream)}
    ex.VARIANTS.update(experiments())
    for tag,row in ex.cases_from_csv(a.csv,a.case_ids):
        ex.run_case(a,solver,tag,row,prev[int(row['case_id'])])
