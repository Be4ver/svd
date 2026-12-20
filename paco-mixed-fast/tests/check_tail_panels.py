#!/usr/bin/env python3
"""Replay complete original AIV panels, keeping the companions of eight hard cases.

CPU simulator only. Select by the original FP32 input spectra, never by
computed errors. The old kernel and the grouped mixed kernel get identical
subsets. This is a deliberately enriched sample, not a population estimate.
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
from benchmark_micro_batch import read_f32,reference,require
from check_camodel import simulate
from check_micro_tail import difficult


def panels(batch,n,hard):
    """Choose 40 distinct complete cyclic panels, one per test AIV."""
    width={8:16,16:16,24:8,32:8}[n]
    hop=40*width
    bases=[p+r for p in range(0,batch,hop) for r in range(40)
           if p+r+40*(width-1)<batch]
    wanted=[i//hop*hop+i%40 for i in hard]
    require(len(set(wanted))<=40 and set(wanted)<=set(bases),
            'a requested index belongs to an incomplete panel')
    # Include all required panels, then sample the remaining complete
    # panels at regular spacings in increasing start-index order.
    keep=sorted(set(wanted))
    rest=[i for i in bases if i not in keep]
    need=40-len(keep)
    require(len(rest)>=need,'too few disjoint full panels')
    keep.extend(rest[(2*j+1)*len(rest)//(2*need)] for j in range(need))
    members=[i+40*t for t in range(width) for i in keep]
    require(len(set(members))==hop and max(members)<batch and
            set(hard)<=set(members),'invalid panel membership')
    return members,width


def evaluate(a,r,x):
    cid=int(r['case_id'])
    b,n,_=x.shape
    require(x.shape==(int(r['batch']),n,n) and x.dtype==np.float32 and x.flags.c_contiguous,
            'generator mismatch')
    full=hashlib.sha256(x).hexdigest()
    require(full==a.expected,'full input hash mismatch')
    hard,cond=difficult(x,8)
    indices,width=panels(b,n,hard)
    subset=x[indices]
    take=len(indices)
    tag=f'panels_{cid}'
    dest=a.out/(tag+'.json')
    require(not dest.exists(),'existing record')
    print(cid,a.solver,take,'hard members',hard,flush=True)
    with tempfile.TemporaryDirectory(prefix='svd-panels-') as t:
        folder=Path(t)
        source=folder/'A_batch.bin'
        subset.tofile(source)
        subset_hash=sha(source)
        if a.solver=='batch':
            cmd=[n,n,take,'--compute-q','--repeat',1,'--max-sweeps',200,
                 '--tol','1.1920929e-7','--sort','--input-dir','.','--output-dir','.']
        else:
            cmd=['graph',n,n,take,40,100,'--precision','mixed','--preset','aspect',
                 '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
        result=simulate(a,folder,a.out,tag,cmd)
        require(sha(source)==subset_hash,'input overwritten')
        meta=json.loads((folder/'metrics.json').read_text())
        s=read_f32(folder/'sigma.bin',(take,n))
        u=read_f32(folder/'Q.bin',subset.shape)
        vt=read_f32(folder/'Vt.bin',subset.shape)
        require(meta['batch']==take and meta['converged'] and
                (s>=0).all() and (np.diff(s,axis=1)<=0).all(),'bad spectrum or convergence')
        if a.solver=='batch':
            require(meta['launch_aiv']==40 and meta['stream_ms']==[0] and meta['compute_q']
                    and meta['sort_enabled'] and meta['completed_matrices']==take
                    and meta['worker_completed_counts']==[width]*40,'baseline assignment')
            order=np.fromfile(folder/'Q_order.bin',np.int32).reshape(take,n)
            require((np.sort(order,axis=1)==np.arange(n)).all(),'Q order')
            u=np.take_along_axis(u,order[:,:,None],axis=1).transpose(0,2,1)
            sweeps=meta['total_sweeps']
            result.update(schedule=meta['schedule'],worker_width=width)
        else:
            step,=meta['runs']
            require(meta['aiv']==40 and meta['aic']==0 and meta['accurate_tail']
                    and step['converged_matrices']==take and meta['grouped_matrices']==take
                    and meta['group_capacity']==(8 if n==8 else 4),'group assignment')
            sweeps=step['stage3_total_sweeps']
            result.update(group_capacity=meta['group_capacity'],grouped_matrices=take)
        acc=reference(subset,s,u,vt)
        require(max(acc[k] for k in ('reconstruction_max','u_orth_max'))<5e-5,'factor integrity')
        individual=[]
        for j,index in enumerate(indices):
            sl=slice(j,j+1)
            one=reference(subset[sl],s[sl],u[sl],vt[sl])
            individual.append(dict(index=index,hard=index in hard,
                                   smin=float(s[j,-1]),smin_error=one['smin_rel_max'],
                                   s_max=one['s_max'],u_max=one['u_max'],
                                   vt_joint_max=one['vt_joint_max'],actual_cond=one['actual_cond_max'],
                                   reconstruction=one['reconstruction_max']))
        result.update(scope='camodel_panel',solver=a.solver,source=r,input_sha256=full,
                      generator=sha(a.generator),binary=sha(a.binary),script=sha(Path(__file__)),
                      subset_sha256=subset_hash,subset=take,hard=hard,conditions=cond,
                      total_sweeps=sweeps,accuracy=acc,per_matrix=individual,
                      outputs={p.name:sha(p) for p in folder.glob('*.bin') if p!=source})
    dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(cid,'s_max',acc['s_max'],'u_max',acc['u_max'],'recon',acc['reconstruction_max'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','out','generator','csv'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case-id',type=int,required=True)
    p.add_argument('--expected',required=True)
    p.add_argument('--solver',choices=('batch','grouped'),required=True)
    p.add_argument('--timeout',type=int,default=30000)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with a.csv.open(encoding='utf-8-sig',newline='') as f:
        r,=[r for r in csv.DictReader(f) if int(r['case_id'])==a.case_id]
    n,b,seed,cond=(int(r[k]) for k in ('n','batch','seed','cond'))
    require(r['suite']=='batch' and n in (8,16,24,32) and n==int(r['m'])
            and r['dtype']=='float32' and cond==10**8,'unsupported input')
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    evaluate(a,r,g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0])


if __name__=='__main__':
    main()
