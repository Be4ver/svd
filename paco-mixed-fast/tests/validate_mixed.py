#!/usr/bin/env python3
"""Run the real NPU executable and check its public SVD outputs in FP64."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import scipy.linalg as la

ROOT=Path(__file__).resolve().parents[1]

def preflight(log):
    for attempt in range(30):
        for cmd in (['npu-smi','info'],['python3',str(ROOT/'scripts/check_npu7_idle.py')]):
            p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            log.write(p.stdout); log.flush()
            if p.returncode: break
        if p.returncode==0: return
        if attempt==29: p.check_returncode()
        log.write('NPU preflight refused; retrying without starting a device process.\n'); log.flush()
        time.sleep(2)

def execute(n,input_dir,output,flags,block=64,repeat=1,compute_u=True,max_sweeps=60,binary=None):
    output.mkdir(parents=True,exist_ok=True)
    cmd=[str(binary) if binary is not None else os.environ.get('JACOBI_BINARY',str(ROOT/'build/jacobi_svd_main')),'1',str(n),str(n),'1','40',str(max_sweeps),
         '--block',str(block),'--qr','off','--repeat',str(repeat),
         '--input-dir',str(input_dir),'--output-dir',str(output)]
    if compute_u: cmd+=['--compute-u']
    cmd+=flags
    with (output/'run.log').open('w') as log:
        preflight(log); log.write('COMMAND '+repr(cmd)+'\n'); log.flush()
        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        proc.check_returncode()
    return json.loads((output/'metrics.json').read_text())

def verify(a,output,ref_s=None,limit=1e-5):
    m,n=a.shape; k=min(m,n); a64=a.astype(np.float64)
    s=np.fromfile(output/'sigma.bin',np.float32).astype(np.float64)
    vt=np.fromfile(output/'Vt.bin',np.float32).reshape(k,n).astype(np.float64)
    metrics={}
    if ref_s is not None:
        metrics['rel_s']=float(la.norm(s-ref_s)/max(la.norm(ref_s),np.finfo(float).tiny))
        metrics['max_relative_s']=float(np.max(np.abs(s-ref_s)/np.maximum(ref_s,np.finfo(float).tiny)))
    gram=vt@vt.T; gram.flat[::k+1]-=1
    metrics['orth_v']=float(la.norm(gram)/np.sqrt(k))
    if (output/'Q.bin').exists():
        q_data=np.fromfile(output/'Q.bin',np.float32).astype(np.float64)
        order=np.fromfile(output/'Q_order.bin',np.int32)
        run_metrics=output/'metrics.json'
        metadata=json.loads(run_metrics.read_text()) if run_metrics.exists() else {}
        # qr1_precision identifies the V_low ABI. Historical mixed-auto can
        # also record precision=mixed-toms25 and has a square transposed Q.
        thin_u=(metadata.get("q_layout")=="thin_u" or
                metadata.get("precision") in ("mixed-toms25","mixed") and
                metadata.get('qr1_precision') in ('fp16','fp32'))
        assert order.size==k and np.all(order>=0) and np.all(order<m) and \
            np.unique(order).size==k, 'invalid Q order'
        if thin_u:
            # V_low mixed returns the conventional thin left factor directly.
            u=q_data.reshape(m,k)
        else:
            # Legacy pipelines return the accumulated square Q^T and its row map.
            q=q_data.reshape(m,m)
            u=q[order].T
        reconstruction=(u*s)@vt
        norm_a=max(la.norm(a64),np.finfo(float).tiny)
        metrics['recon']=float(la.norm(reconstruction-a64)/norm_a)
        gram=u.T@u; gram.flat[::k+1]-=1
        metrics['orth_u']=float(la.norm(gram)/np.sqrt(k))
        if thin_u:
            metrics['qa_residual']=metrics['recon']
        else:
            qa=q@a64
            metrics['qa_residual']=float(la.norm(qa[order]-s[:,None]*vt)/norm_a)
        b_rot=np.fromfile(output/'B_rot.bin',np.float32).astype(np.float64)
        assert b_rot.size==m*n, f'invalid B_rot size: {b_rot.size}, expected {m*n}'
        b_rot=b_rot.reshape(m,n)
        # B_rot follows physical Q rows; Q_order applies only when forming
        # the sorted thin U paired with sigma/Vt. Mixed outputs use identity
        # Q_order, while the unchanged pure ABI can return any permutation.
        if thin_u: qa=reconstruction
        assert qa.shape==b_rot.shape, f'Q_final @ A shape {qa.shape} does not match B_rot {b_rot.shape}'
        metrics['qa_b_rot']=float(la.norm(qa-b_rot)/norm_a)
    assert all(np.isfinite(v) for v in metrics.values()), metrics
    (output/'accuracy.json').write_text(json.dumps(metrics,indent=2))
    if limit is not None:
        assert all(metrics[k]<limit for k in ('rel_s','recon','orth_u','orth_v','qa_b_rot') if k in metrics),metrics
    return metrics

def init_tests(base,sizes):
    results=[]
    for n in sizes:
        rng=np.random.default_rng(42+n)
        a=rng.standard_normal((n,n),dtype=np.float32)
        q=la.qr(rng.standard_normal((n,n)),mode='economic')[0].astype(np.float32)
        b=(q.astype(np.float64)@a.astype(np.float64)).astype(np.float32)
        path=base/str(n); path.mkdir(parents=True,exist_ok=True)
        direct=path/'direct'; direct.mkdir(exist_ok=True)
        seeded=path/'seeded'; seeded.mkdir(exist_ok=True)
        a.tofile(direct/'A_batch.bin'); b.tofile(seeded/'A_batch.bin'); q.tofile(seeded/'initQ.bin')
        ref=la.svdvals(a.astype(np.float64))
        for block in (32,64):
            for kind,inp,flags in [('fp32',direct,['--precision','fp32']),
                ('fp16',direct,['--precision','fp16']),
                ('init',seeded,['--precision','fp32','--init-q',str(seeded/'initQ.bin')])]:
                out=path/f'{kind}_b{block}'
                timing=execute(n,inp,out,flags,block)
                accuracy=verify(a,out,ref,limit=None if kind=='fp16' else 1e-5)
                if kind!='fp16':
                    assert max(accuracy[k] for k in ('rel_s','recon','orth_u','orth_v'))<1e-5,accuracy
                results.append(dict(n=n,block=block,kind=kind,timing=timing,accuracy=accuracy))
                (base/'results.json').write_text(json.dumps(results,indent=2))
                print(n,block,kind,accuracy,flush=True)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--sizes',nargs='+',type=int,default=[128,1024])
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/init_tests')
    args=p.parse_args(); init_tests(args.output.resolve(),args.sizes)
