"""Compare complete parallel factorisations on the same post-projection matrix."""
import sys, argparse, json, gzip, math, tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'tests/work_model'))
import experiment as ex

from experiment import ThreadPoolExecutor, single_blas
class OrderSolver(ex.Solver):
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
        partial=0;den=1;start=0
        if isinstance(anti,str):
            if anti!='anti':
                partial,den,start=map(int,anti.split('-'))
            anti=True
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
                band=start<=sweep<start+partial
                deferred=False
                for r,(ij,slots) in enumerate(zip(idx,offsets)):
                    epoch=sweep*(nb-1)+r
                    newest=versions[ij].max(axis=1)
                    need=checked[r]<newest
                    if band and r:
                        outside=np.abs(ij[:,0]-ij[:,1])>max(1,nb//den)
                        deferred|=np.any(need&outside)
                        need&=~outside
                    if not need.any():
                        continue
                    checked[r,need]=newest[need]
                    pairs=ij[need]
                    cores=(slots[need]+shift*sweep)%20
                    ids=(pairs[:,:,None]*b+np.arange(b)).reshape(-1,2*b)
                    np.add.at(grams,cores,1)
                    if cache and r and sweep>start+partial:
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
                if not count and not deferred:
                    break
        lengths=np.linalg.norm(x,axis=1)
        ix=np.argsort(-lengths,kind='stable')[:n]
        if seed:
            return x[ix]/np.maximum(lengths[ix,None],1e-32)
        if (lengths[ix]<=0).any():
            raise ValueError('unexpected rank loss')
        stats=dict(active_history=history,converged=history[-1]==0 and not deferred,sweeps=len(history))
        for key,total in [('gram',grams),('b_updates',changes),('diagonal_hits',hits),
                          ('rounds',rounds),('pivots',pivots)]:
            stats[key]=int(total.sum())
            stats[key+'_by_core']=total.tolist()
        if vectors:
            return stats,(q[ix,:n].T,lengths[ix]*scale,x[ix]/lengths[ix,None])
        return stats,None

def case(a,solver,tag,row,p):
    k=int(row['case_id']);m,n=int(row['m']),int(row['n']);block=p['finish_block']
    methods=[name for name in a.variants if not (a.out/f'{k}_{name}.json').exists()]
    if not methods:return
    with tempfile.TemporaryDirectory(prefix='svd-order-') as folder:
        dest=Path(folder);ex.make_input(tag,dest,a.generator,None)
        path=dest/'A_batch.bin'
        assert ex.sha(path)==p['input_sha256']
        ref=ex.reference(dest,m,n) if a.reference else None
        x=np.fromfile(path,'f4').reshape(m,n)
        scale=np.float32(2.**min(127,math.frexp(float(np.max(np.abs(x))))[1]))
        x/=scale
        seed='anti'
        left,work=ex.prepare(solver,x,p['seed_block'],False,seed)
        steps=1 if n<512 else 3 if n<2048 or n>=8192 else 4
        for _ in range(1,steps):
            z=ex.economic(work@work.T)[0]
            work=z.T@work
            if ref is not None:left=left@z
        for name in methods:
            stats,factors=solver.solve(work,block,name,vectors=ref is not None)
            stats.update(case=tag,case_id=k,scope='cpu_work_only',m=m,n=n,
                seed=row['seed'],cond_exp=int(row['cond_exp']),seed_block=p['seed_block'],
                finish_block=block,sort=False,variant=name,steps=steps,seed_policy=seed,
                finish_policy=name,reference=a.reference,input_sha256=p['input_sha256'],
                solver_sha256=ex.sha(a.library),generator_sha256=ex.sha(a.generator),
                source_sha256=ex.sha(Path(__file__)),base_sha256=ex.sha(Path(ex.__file__)))
            if ref is not None:
                u,s,vt=factors
                stats['accuracy']=ex.accuracy(ref,s*scale,left@u,vt)
                assert all(math.isfinite(v) for v in stats['accuracy'].values())
            print(k,name,stats['sweeps'],stats['b_updates'],stats['gram'],stats['pivots'],stats['converged'],flush=True)
            target=a.out/f'{k}_{name}.json'
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(stats,allow_nan=False,sort_keys=True)+'\n')
            tmp.replace(target)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('csv','generator','library','history','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case-ids',nargs='+',required=True,type=int)
    p.add_argument('--variants',nargs='+',default='anti 2-4-0 4-4-0 6-4-0 2-8-0 4-8-0 6-8-0 3-2-0 5-2-0 4-8-1 4-4-1'.split())
    p.add_argument('--reference',action='store_true')
    p.add_argument('--workers',default=2,type=int)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    solver=OrderSolver(a.library,a.workers)
    with gzip.open(a.history,'rt') as f:
        prev={int(r['source_row']['case_id']):r for r in map(json.loads,f)}
    for tag,row in ex.cases_from_csv(a.csv,a.case_ids):
        case(a,solver,tag,row,prev[int(row['case_id'])])
