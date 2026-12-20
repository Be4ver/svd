#!/usr/bin/env python3
"""Fixed-basis square comparisons with the original input generator. CPU work, no timing."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import svd

import experiment as ex
from compact_trial import CompactSolver

BLOCKS={320:(16,16,1),1088:(32,32,3),8000:(64,32,4)}


def correlations(x):
    """Count unique row pairs in FP64 without storing a second dense Gram."""
    a=x.astype('f8')
    n=len(x)
    scale=np.linalg.norm(a,axis=1)
    if not np.isfinite(scale).all() or not np.all(scale>0):
        raise ValueError('expected nonzero finite rows')
    a/=scale[:,None]
    count,peak=0,0.
    for start in range(0,n,512):
        stop=min(start+512,n)
        gram=np.abs(a[start:stop]@a[:stop].T)
        gram[:,start:]=np.tril(gram[:,start:],-1)
        count+=int((gram>2.5*2**-23).sum())
        peak=max(peak,float(gram.max()))
    return dict(count=count,fraction=count/(n*(n-1)/2),peak=peak)


def load_input(args,g,row):
    n,seed,e=(int(row[k]) for k in ('n','seed','cond_exp'))
    p=args.spool/row['case_id']
    expected=None
    try:
        item=json.loads((p/'input.json').read_text())
        if item['generator']!=ex.sha(args.generator) or item['row']!=dict(row,diagnostic_seed='fixed'):
            raise ValueError('wrong staged metadata')
        expected=item['sha256']
        x=np.fromfile(p/'A_batch.bin',np.float32).reshape(n,n)
    except FileNotFoundError:
        # A completed hardware measurement consumes the staged file. Regenerate
        # with the same generator and validate against its recorded digest.
        if not args.measured:
            raise
        saved=json.loads((args.measured/'cases'/(row['case_id']+'.json')).read_text())
        if saved['source_row']!=dict(row,diagnostic_seed='fixed'):
            raise ValueError('wrong measurement')
        expected=saved['input_sha256']
        x=g.generate_batch(n,n,1,10**e,seed=seed,dtype=np.float32,verbose=False)[0][0]
    if hashlib.sha256(x.tobytes()).hexdigest()!=expected:
        raise ValueError('input digest mismatch')
    return x,expected


def work(args,solver,g,row):
    n,e=int(row['n']),int(row['cond_exp'])
    if (row['suite']!='supplement' or n not in BLOCKS or n!=int(row['m']) or int(row['seed'])!=2108
            or e not in (0,2,3,4,5,6,7,8) or int(row['cond'])!=10**e or int(row['batch'])!=1):
        raise ValueError('unsupported fixed-basis input')
    output=args.out/(row['case_id']+'.json')
    if output.exists():
        raise FileExistsError(output)
    x,sha=load_input(args,g,row)
    b0,b,steps=BLOCKS[n]
    print('input',row['case_id'],n,e,sha[:12],flush=True)
    a=x.astype('f8')
    ref=(a,*svd(a,full_matrices=False,check_finite=False,lapack_driver='gesdd'))
    mag=float(np.max(np.abs(x)))
    f=np.float32(math.ldexp(1.,min(127,math.frexp(mag)[1])))
    x=x/f
    q,r=ex.prepare(solver,x,b0,False,'anti')
    first=correlations(r)
    for _ in range(1,steps):
        z=ex.economic(r@r.T)[0]
        r=z.T@r
        q=q@z
    final=correlations(r) if steps>1 else first
    stats,(j,s,vt)=solver.solve(r,b,(4,16),vectors=True)
    err=ex.accuracy(ref,s*f,q@j,vt)
    if not all(math.isfinite(v) and v>=0 for v in err.values()):
        raise ValueError('nonfinite accuracy')
    if ('cluster_size' in err)!=(e==0):
        raise ValueError('cluster mismatch')
    stats.update(scope='cpu_work_only',source_row=row,first=first,final=final,
                 accuracy=err,input_sha256=sha,seed_block=b0,finish_block=b,steps=steps,
                 generator_sha256=ex.sha(args.generator),source_sha256=ex.sha(Path(__file__)),
                 solver_sha256=ex.sha(args.library),experiment_sha256=ex.sha(Path(ex.__file__)))
    path=output.with_suffix('.part')
    path.write_text(json.dumps(stats,sort_keys=True,allow_nan=False)+'\n')
    path.replace(output)
    print(row['case_id'],first['fraction'],final['fraction'],stats['b_updates'],
          stats['sweeps'],stats['converged'],err['s_max'],err['reconstruction'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('library','generator','csv','spool','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--measured',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--case-ids',nargs='+',type=int,required=True)
    args=p.parse_args()
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',args.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    with args.csv.open(encoding='utf-8-sig') as f:
        rows={int(x['case_id']):x for x in csv.DictReader(f)}
    args.out.mkdir(exist_ok=True,parents=True)
    solver=CompactSolver(args.library,args.workers)
    for i in args.case_ids:
        work(args,solver,g,rows[i])


if __name__=='__main__':
    main()
