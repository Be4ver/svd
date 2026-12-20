#!/usr/bin/env python3
"""Record per-pair pivot counts from the CPU model. No device timings or factors."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from compact_trial import CompactSolver
import experiment as ex


class Recorder(CompactSolver):
    def solve(self,matrix,b,anti,seed=False,vectors=False,cap=40):
        if seed:
            return super().solve(matrix,b,anti,seed=True)
        n=len(matrix)
        nb=2*((n+2*b-1)//(2*b))
        if b!=32 or nb%4!=2 or not 66<=nb<=256 or vectors:
            raise ValueError('expected a non-dyadic balanced FP32 trace from the aligned grid')
        passes=anti[0]
        width=max(1,nb//16)
        complete,_,_=self.schedule(nb,True,False)
        if passes:
            prefix,real,_=self.prefix(nb,passes,width)
        else:
            prefix=complete[:0]
        x=np.zeros((nb*b,n),'f4')
        x[:n]=matrix*(np.float32(1)/np.abs(matrix).max())
        checked=np.zeros((nb,nb),'i4')
        latest=np.zeros(nb,'i4')
        history=[]
        log=[]
        epoch=0
        workers=min(self.workers,1+n//1024,nb//2)
        with ex.ThreadPoolExecutor(max_workers=workers) as pool,ex.single_blas():
            for sweep in range(cap):
                changed=0
                early=sweep<passes
                pairs=prefix if early else complete
                # A pair skipped before Gram is (-1,-1). A computed pair
                # with no rotation is (0,0). Positive rows record pivots
                # and the number of local rounds containing a pivot.
                jobs=np.full((len(pairs),nb//2,2),-1,'i2')
                for r,ij in enumerate(pairs):
                    lo,hi=ij.min(axis=1),ij.max(axis=1)
                    stamp=checked[lo,hi]
                    cross=int(r>0)
                    need=((stamp&3)!=cross+1)|(latest[ij].max(axis=1)>(stamp>>2))
                    if early:
                        need&=real[r]
                    elif sweep==passes and not r:
                        need[:]=True
                    if need.any():
                        ids=(ij[need,:,None]*b+np.arange(b)).reshape(-1,2*b)
                        opts=(b,cross,False,int(cross or sweep>0))
                        if workers==1 or len(ids)<2*workers:
                            stats=self.rotate(x,None,ids,*opts)
                        else:
                            work=[pool.submit(self.rotate,x,None,t,*opts) for t in np.array_split(ids,workers)]
                            stats=np.concatenate([f.result() for f in work])
                        jobs[r,need,:]=stats
                        active=stats[:,0]>0
                        latest[ij[need][active]]=epoch+1
                        checked[lo[need][~active],hi[need][~active]]=4*epoch+cross+1
                        changed+=int(active.sum())
                    epoch+=1
                log.append(jobs)
                history.append(changed)
                if not early and not changed:
                    break
        if history[-1] or len(history)<=passes:
            raise RuntimeError('queue study did not converge')
        trace=np.concatenate(log,axis=0)
        np.savez_compressed(self.target,complete=complete.astype('u2'),prefix=prefix.astype('u2'),
                            hist=history,log=trace,block=b,passes=passes,n=n,anti=1)
        return dict(sweeps=len(history),active_history=history,b_updates=sum(history),
                    gram=int((trace[:,:,0]>=0).sum()),diagonal_hits=None,
                    rounds=int(trace[:,:,1].clip(min=0).sum()),pivots=int(trace[:,:,0].clip(min=0).sum()),
                    converged=True,queue_sha=ex.sha(self.target)),None


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('csv','generator','library','history','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=5,choices=range(1,21))
    p.add_argument('--case-ids',type=int,nargs='+')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with gzip.open(a.history,'rt') as stream:
        prior={int(r['source_row']['case_id']):r for r in map(json.loads,stream)}
    if a.case_ids is None:
        a.case_ids=[i for i,r in prior.items() if r['source_row']['m']==r['source_row']['n']
                    and int(r['source_row']['n'])>=2112 and int(r['source_row']['cond_exp']) in (2,8)]
    a.reference=False
    solver=Recorder(a.library,a.workers)
    ex.VARIANTS.update(anti=(False,'anti',(0,),0),p4d16=(False,'anti',(4,),0))
    for tag,row in ex.cases_from_csv(a.csv,a.case_ids):
        case=int(row['case_id'])
        for variant in ('anti','p4d16'):
            solver.target=a.out/f'{case}_{variant}.npz'
            a.variants=[variant]
            ex.run_case(a,solver,tag,row,prior[case])
