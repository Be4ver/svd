#!/usr/bin/env python3
"""Replay a complete original batch with one CAModel executable. No timings.

Use the original FP32 byte digest. Preserve matrix order, final short panels
and the joint U, V sign convention. Output is a summary, not matrix data.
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
from benchmark_micro_batch import reference, read_f32, require
from check_camodel import simulate


def grouped_members(n,b,lanes=40):
    width=8 if n==8 else 4
    if b<lanes:
        return 0
    load=[len(range(i,b,lanes)) for i in range(lanes)]
    return sum(k-(k%width if k%width<3 else 0) for k in load)


def historical_hash(folder):
    # The archived withU runs use this order, including the unsorted
    # left transformation. Never substitute the postprocessed U.
    h=hashlib.sha256()
    for name in ('sigma','Vt','B_rot','Q','Q_order'):
        h.update((folder/(name+'.bin')).read_bytes())
    return h.hexdigest()


def distribution(x,s,u,vt):
    acc=reference(x,s,u,vt)
    # Preserve exactly which matrices crossed each threshold, so that a
    # successful outlier cannot hide another one moving the other way.
    keys=('smin_rel_max','s_max','u_max','vt_joint_max','reconstruction_max')
    rows=[]
    for i in range(len(x)):
        sl=slice(i,i+1)
        one=reference(x[sl],s[sl],u[sl],vt[sl])
        rows.append([one[k] for k in keys])
    by_matrix=np.asarray(rows)
    require(np.isfinite(by_matrix).all() and min(acc.values())>=0,'invalid reference')
    summaries={}
    for j,k in enumerate(keys):
        v=by_matrix[:,j]
        require(abs(float(v.max())-acc[k])<=2*float(np.spacing(acc[k])),
                'per-matrix maximum mismatch '+k)
        summaries[k]=dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),
                          worst=int(v.argmax()),over_pct=np.flatnonzero(v>.01).tolist())
    # Recreate fp64.py's normalized, values-only comparison for the
    # historical tail, separately from the unscaled paired references.
    old=[]
    for i in range(0,len(x),256):
        sl=slice(i,i+256)
        a=x[sl].astype(np.float64)
        scale=np.abs(a).max((1,2))
        require(np.all(scale>0),'unexpected zero matrix')
        truth=np.linalg.svd(a/scale[:,None,None],compute_uv=False)[:,-1]
        require(np.all(truth>0),'invalid reference spectrum')
        old.extend((np.abs(s[sl,-1]/scale-truth)/truth).tolist())
    norm=np.linalg.norm(vt.astype(np.float64),axis=2)
    lost=(s>0)&(norm==0)
    summary=dict(missing_positive_rows=int(lost.sum()),
                 missing_in=np.flatnonzero(lost.any(axis=1)).tolist(),
                 zero_sigma=int(np.count_nonzero(s==0)),
                 positive_nonunit=int(np.count_nonzero((s>0)&(np.abs(norm-1)>5e-5))),
                 historical_smin_p50=float(np.median(old)),historical_smin_max=max(old))
    return acc,summaries,summary


def run(a,r,g):
    cid=int(r['case_id'])
    n,b,seed,cond=(int(r[k]) for k in ('n','batch','seed','cond'))
    require(r['suite']=='batch' and n in (8,16,24,32) and n==int(r['m']) and
            r['dtype']=='float32' and cond in (100,10000,10**6,10**8) and 2<=b<=2048,
            'expected a stored square batch with an archived output digest')
    name=f'full_{cid}'
    dest=a.out/(name+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
    require(x.dtype==np.float32 and x.shape==(b,n,n) and x.flags.c_contiguous
            and hashlib.sha256(x).hexdigest()==a.expected,'input mismatch')
    mixed=a.solver=='grouped'
    if mixed:
        cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
             '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
    else:
        cmd=[n,n,b,'--compute-q','--repeat',1,'--max-sweeps',200,
             '--tol','1.1920929e-7','--sort','--input-dir','.','--output-dir','.']
    with tempfile.TemporaryDirectory(prefix='svd-full-batch-') as tmp:
        folder=Path(tmp)
        src=folder/'A_batch.bin'
        x.tofile(src)
        rec=simulate(a,folder,a.out,name,cmd)
        require(sha(src)==a.expected,'input modified')
        meta=json.loads((folder/'metrics.json').read_bytes())
        s=read_f32(folder/'sigma.bin',(b,n))
        u=read_f32(folder/'Q.bin',x.shape)
        vt=read_f32(folder/'Vt.bin',x.shape)
        require(meta['batch']==b and meta['converged'] and
                (s>=0).all() and (np.diff(s,axis=1)<=0).all(),'invalid spectrum or convergence')
        if mixed:
            step,=meta['runs']
            grouped=grouped_members(n,b)
            require(meta['aiv']==40 and meta['aic']==0 and meta['accurate_tail']
                    and step['converged_matrices']==b and meta['grouped_matrices']==grouped,
                    'incorrect mixed group assignment')
            rec.update(grouped=grouped,sweeps=step['stage3_total_sweeps'])
        else:
            counts=meta['worker_completed_counts']
            require(meta['launch_aiv']==40 and meta['stream_ms']==[0] and meta['compute_q']
                    and meta['sort_enabled'] and meta['completed_matrices']==b
                    and (meta.get('vt_normalization')=='positive_norm')==(a.solver=='fixed')
                    and sum(counts)==b and len(counts)==40 and max(counts)-min(counts)<=1,
                    'unexpected batch dispatch')
            order=np.fromfile(folder/'Q_order.bin',np.int32).reshape(b,n)
            require((np.sort(order,axis=1)==np.arange(n)).all(),'invalid Q permutation')
            u=np.take_along_axis(u,order[:,:,None],axis=1).transpose(0,2,1)
            rec.update(schedule=meta['schedule'],assigned=counts,sweeps=meta['total_sweeps'],
                       output_sha256=historical_hash(folder))
        accuracy,summary,rows=distribution(x,s,u,vt)
        rec.update(scope='camodel_full_batch',solver=a.solver,source=r,input_sha256=a.expected,
                   script=sha(Path(__file__)),generator=sha(a.generator),binary=sha(a.binary),
                   reference_script=sha(Path(__file__).with_name('benchmark_micro_batch.py')),
                   accuracy=accuracy,summary=summary,rows=rows,
                   outputs={p.name:sha(p) for p in folder.glob('*.bin') if p!=src})
    dest.write_text(json.dumps(rec,allow_nan=False,indent=2)+'\n')
    print(cid,a.solver,b,'lost',rows['missing_positive_rows'],'s_min',accuracy['smin_rel_max'],
          'recon',accuracy['reconstruction_max'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','generator','csv','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--solver',choices=('legacy','fixed','grouped'),required=True)
    p.add_argument('--case-id',type=int,required=True)
    p.add_argument('--expected',required=True,help='SHA-256 of the original FP32 batch')
    p.add_argument('--timeout',type=int,default=30000)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with a.csv.open(encoding='utf-8-sig',newline='') as f:
        r,=[s for s in csv.DictReader(f) if int(s['case_id'])==a.case_id]
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    run(a,r,g)


if __name__=='__main__':
    main()
