#!/usr/bin/env python3
"""Replay the most ill-conditioned members of a generated batch in CAModel.

No device-time claim. The subset is chosen by the FP64 spectrum of the
original FP32 inputs, independent of the candidate SVD output. It need not
coincide with the largest relative error of any other solver.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from benchmark_micro_batch import read_f32, reference, require
from check_camodel import simulate


def difficult(x,count):
    n=x.shape[-1]
    require(2<=count<=min(len(x),40) and x.ndim==3 and x.shape[1]==n,'invalid sample count')
    conditions=[]
    for lo in range(0,len(x),128):
        s=np.linalg.svd(x[lo:lo+128].astype(np.float64),compute_uv=False)
        require(np.isfinite(s).all() and np.all(s[:,-1]>0),'rank deficient reference')
        conditions.extend((s[:,0]/s[:,-1]).tolist())
    indices=np.argsort(-np.array(conditions),kind='stable')[:count]
    return indices.tolist(),[conditions[i] for i in indices]


def sample(a,g,r):
    i=int(r['case_id'])
    n,b,seed,cond=(int(r[k]) for k in ['n','batch','seed','cond'])
    require(r['suite']=='batch' and int(r['m'])==n and n in (8,16,24,32)
            and r['dtype']=='float32' and cond==10**8,'requires a high-condition batch')
    x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
    require(x.shape==(b,n,n) and x.dtype==np.float32 and x.flags.c_contiguous,'generator mismatch')
    full=hashlib.sha256(x).hexdigest()
    if a.expected:
        require(a.expected==full,'batch SHA-256 mismatch')
    idx,estimate=difficult(x,a.take)
    subset=x[idx]
    del x
    print(i,'selected',idx,'condition range',estimate[-1],estimate[0],flush=True)
    name=f'hardest_{i}_{a.take}'
    dest=a.out/(name+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(prefix='svd-microtail-') as t:
        folder=Path(t)
        subset.tofile(folder/'A_batch.bin')
        if a.batch_baseline:
            cmd=[n,n,a.take,'--compute-q','--repeat',1,'--max-sweeps',200,'--tol','1.1920929e-7',
                 '--sort','--input-dir','.','--output-dir','.']
        else:
            cmd=['graph',n,n,a.take,40,100,'--precision','mixed','--preset','aspect',
                 '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
        result=simulate(a,folder,a.out,name,cmd)
        meta=json.loads((folder/'metrics.json').read_text())
        s=read_f32(folder/'sigma.bin',(a.take,n))
        u=read_f32(folder/'Q.bin',subset.shape)
        vt=read_f32(folder/'Vt.bin',subset.shape)
        if a.batch_baseline:
            require(meta['batch']==meta['completed_matrices']==a.take and meta['converged']
                    and meta['launch_aiv']==40 and meta['compute_q'] and meta['sort_enabled']
                    and meta['stream_ms']==[0],'baseline model or convergence')
            order=np.fromfile(folder/'Q_order.bin',np.int32).reshape(a.take,n)
            require((np.sort(order,axis=1)==np.arange(n)).all(),'invalid permutation')
            # BatchedGesvdj stores the unsorted left factor transposed.
            u=np.take_along_axis(u,order[:,:,None],axis=1).transpose(0,2,1)
            sweeps=meta['total_sweeps']
            result['schedule']=meta['schedule']
        else:
            step,=meta['runs']
            require(meta['batch']==meta['aiv']==a.take and meta['aic']==0 and meta['converged']
                    and step['converged_matrices']==a.take and meta['accurate_tail'],'did not converge')
            sweeps=step['stage3_total_sweeps']
        require((s>=0).all() and (np.diff(s,axis=1)<=0).all(),'invalid spectrum')
        require(a.batch_baseline or (s>0).all(),'degenerate spectrum')
        err=reference(subset,s,u,vt)
        # Keep difficult baseline cases (including a zero computed singular value)
        # in the paired report. Never select cases using the computed errors.
        for k in (('reconstruction_max','u_orth_max') if a.batch_baseline else
                  ('reconstruction_max','u_orth_max','vt_orth_max')):
            require(err[k]<5.e-5,'invalid factors '+str(err))
        individual=[]
        for j in range(a.take):
            sl=slice(j,j+1)
            one=reference(subset[sl],s[sl],u[sl],vt[sl])
            individual.append(dict(index=idx[j],**one))
        result.update(source=r,input_sha256=full,scope='camodel',subset_sha256=sha(folder/'A_batch.bin'),
                      indices=idx,conditions=estimate,binary=sha(a.binary),script=sha(Path(__file__)),
                      generator=sha(a.generator),accuracy=err,per_matrix=individual,
                      total_sweeps=sweeps,solver='batch_baseline' if a.batch_baseline else 'compensated',
                      outputs={f.name:sha(f) for f in folder.glob('*.bin') if f.name!='A_batch.bin'})
    dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(i,'s_max',err['s_max'],'u_max',err['u_max'],'recon',err['reconstruction_max'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','out','generator','csv'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--batch-baseline',action='store_true',
                   help='use BatchedGesvdj/tests/camodel_tail.cpp on the very same subset')
    p.add_argument('--case-id',type=int,required=True)
    p.add_argument('--expected',help='SHA-256 of the whole FP32 input')
    p.add_argument('--take',type=int,default=8)
    p.add_argument('--timeout',type=int,default=14400)
    a=p.parse_args()
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    a.out.mkdir(parents=True,exist_ok=True)
    with a.csv.open(encoding='utf-8-sig',newline='') as f:
        r,=[r for r in csv.DictReader(f) if int(r['case_id'])==a.case_id]
    sample(a,g,r)


if __name__=='__main__':
    main()
