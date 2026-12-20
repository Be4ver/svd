#!/usr/bin/env python3
"""CPU work and accuracy on 128/256-column tall matrices, excluding timings.

Use the staged original FP32 input. The scalar block solver predicts work,
not exact NPU rounding or execution time. Use the signed-digit AV contraction
and compare every variant to the same FP64 decomposition.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import svd

import experiment as ex
from benchmark_aspect import accuracy,raw
from benchmark_balance import sha
from benchmark_supplement import records,require,verify
from reference_projection import project


def candidates(x,solver):
    m,n=x.shape
    _,r0=ex.economic(x)
    for seed in ('fp16','qr'):
        if seed=='fp16':
            v0=solver.solve(r0,16,False,seed=True)
            u0=ex.economic(r0@v0.T)[0]
            v=ex.economic((u0.T@r0).T)[0]
        else:
            v=ex.economic(r0.T)[0]
        av=np.vstack([project(v,x[k:k+2048].T) for k in range(0,m,2048)])
        q,r=ex.economic(av)
        yield seed+'_restored',q,r@v.T,None
        yield seed+'_factor',q,r,v
        z=ex.economic(r@r.T)[0]
        yield seed+'_factor2',q@z,z.T@r,v


def evaluate(a,solver,name,row):
    m,n,k=(int(row[field]) for field in ('m','n','cond_exp'))
    require(n in (128,256) and 16*n<=m<=8192 and m%64==0 and int(row['seed'])==2108,
            'requires a supported 128/256-column tall input')
    folder,digest=verify(a,row,sha(a.generator))
    out=a.out/(row['case_id']+'.json')
    meta=dict(source=row,case=name,input_sha256=digest,scope='cpu_work_only',
              script=sha(Path(__file__)),experiment=sha(Path(ex.__file__)),
              generator=sha(a.generator),library=sha(a.library),block=16,digits=7)
    if out.exists():
        saved=json.loads(out.read_text())
        require(all(saved.get(t)==v for t,v in meta.items()) and
                len(saved['results'])==6,'incompatible record')
        return
    x=raw(folder/'A_batch.bin',(m,n))
    original=x.astype(np.float64)
    ref=(original,*svd(original,full_matrices=False))
    scale=np.float32(math.ldexp(1.,min(math.frexp(np.max(np.abs(x)))[1],127)))
    results={}
    for label,left,b,v in candidates(x/scale,solver):
        stats,(j,s,vt)=solver.solve(b,16,False,vectors=True)
        if v is not None:
            vt=vt@v.T
        audit=accuracy(ref,s*scale,left@j,vt)
        require(stats['converged'] and all(math.isfinite(t) for t in audit.values())
                and audit['s_max']<1.e-3 and max(audit[k] for k in
                ('u_orth','v_orth','reconstruction'))<=5.e-5 and
                not audit.get('uv_sign_mismatches',0) and
                ('cluster_size' in audit)==(k==0),f'{name} {label} numerical failure {audit}')
        stats.update(accuracy=audit)
        results[label]=stats
    meta.update(results=results)
    out.write_text(json.dumps(meta,allow_nan=False,indent=2)+'\n')
    print(name,*[f"{k}={v['sweeps']}/{v['b_updates']}" for k,v in results.items()],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('csv','generator','spool','out','library'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case-ids',type=int,nargs='+')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    solver=ex.Solver(a.library,1)
    for name,row in records(a):
        if int(row['n']) in (128,256) and int(row['m'])>int(row['n']):
            evaluate(a,solver,name,row)


if __name__=='__main__':
    main()
