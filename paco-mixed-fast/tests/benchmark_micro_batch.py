#!/usr/bin/env python3
"""Measure the small-matrix mixed AIV path, including both sides of the 40-lane boundary.

Use the supplied generator only. Each matrix is scaled independently.
All reference work uses the rounded FP32 input. No GPU times enter dispatch.
"""
import argparse
import csv
import gzip
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from balance_guard import matched_group
from benchmark_aspect import OUTPUTS
from benchmark_balance import sha
from benchmark_balance_full import Resident


def require(ok, message):
    if not ok:
        raise ValueError(message)


def entries(args):
    if args.edges:
        for n in (8,16,24,32):
            for b in (2,39,40,41,81):
                yield dict(case_id=f'edge{n}_{b}', m=n,n=n,batch=b,cond=10**4,
                           cond_exp=4,seed=10000*n+b)
    elif args.mid:
        for n in (8,16,24,32):
            for b in (96,192,384,768):
                for e in (2,4,6,8):
                    yield dict(case_id=f'mid{n}_{b}_{e}',m=n,n=n,batch=b,cond=10**e,
                               cond_exp=e,seed=39000+1000*n+b+e)
    else:
        with args.csv.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['suite']=='batch' and (not args.case_ids or int(r['case_id']) in args.case_ids):
                    yield r


def read_f32(path,shape):
    require(path.stat().st_size==4*math.prod(shape),'wrong size '+path.name)
    values=np.memmap(path,dtype=np.float32,shape=shape,mode='r')
    require(np.isfinite(values).all(),'nonfinite '+path.name)
    return values


def reference(x,s,u,vt):
    """Chunk DGESDD to avoid allocating several full-batch FP64 matrices."""
    n=x.shape[1]
    eye=np.eye(n)
    samples={}
    for lo in range(0,len(x),128):
        sl=slice(lo,lo+128)
        a=x[sl].astype(np.float64)
        truth,y,z=np.linalg.svd(a,full_matrices=False)
        sigma=s[sl].astype(np.float64)
        left=u[sl].astype(np.float64)
        right=vt[sl].astype(np.float64)
        norm=np.linalg.norm(a,axis=(1,2))
        nz=norm>0
        require(np.all(sigma[~nz]==0),'nonzero spectrum for zero matrix')
        require(np.all(y[nz]>0),'rank deficient reference')
        errs=np.abs(sigma[nz]-y[nz])/y[nz]
        dot=np.einsum('bij,bij->bj',left[nz],truth[nz])
        signs=np.where(dot<0,-1.,1.)
        ud=np.linalg.norm(left[nz]*signs[:,None,:]-truth[nz],axis=1)
        vd=np.linalg.norm(right[nz]*signs[:,:,None]-z[nz],axis=2)
        rec=np.linalg.norm((left*sigma[:,None,:])@right-a,axis=(1,2))
        rec=rec/np.where(nz,norm,1.)
        orth=lambda q:np.linalg.norm(q.transpose(0,2,1)@q-eye,axis=(1,2))/math.sqrt(n)
        for key,arr in [('s',errs),('u',ud),('vt_joint',vd),('smin_rel',errs[:,-1]),
                        ('u_orth',orth(left)),('vt_orth',orth(right)),
                        ('reconstruction',rec),('actual_cond',y[nz,0]/y[nz,-1])]:
            samples.setdefault(key,[]).append(arr.ravel())
    out={}
    for key,parts in samples.items():
        values=np.concatenate(parts)
        if not values.size:
            continue
        require(np.isfinite(values).all(),'nonfinite '+key)
        out.update({key+'_mean':float(values.mean()),key+'_max':float(values.max())})
        if key=='smin_rel':
            out['smin_rel_p50']=float(np.median(values))
    out['zero_inputs']=int(np.count_nonzero(np.max(np.abs(x),axis=(1,2))==0))
    return out


def solve(worker,log,case,data,x,mode,args):
    b,n,_=x.shape
    with tempfile.TemporaryDirectory(prefix='micro-out-') as tmp:
        dest=Path(tmp)
        want_u,want_v=OUTPUTS[mode]
        cmd=[str(worker.path),'1',str(n),str(n),str(b),'40','100','--precision','mixed',
             '--input-dir',str(data),'--output-dir',tmp,'--no-b-rot','--preset','aspect',
             '--repeat',str(args.hot+args.warmups),'--compute-vt','on' if want_v else 'off']
        if want_u:
            cmd+=['--compute-u']
        if args.sort_rows:
            cmd+=['--qr-row-order','norm']
        print(case,mode,file=log,flush=True)
        worker.solve(cmd,log)
        worker.guard.sample()
        worker.guard.verify()
        meta=json.loads((dest/'metrics.json').read_text())
        require(meta['batch']==b and meta['rows']==meta['cols']==n and meta['aic']==0 and
                meta['aiv']==min(40,b) and meta['converged'] and meta['matrix_schedule']=='cyclic'
                and meta['compute_u']==want_u and meta['compute_vt']==want_v and meta['b_rows']==0
                and meta['precision']=='mixed' and meta['algorithm']=='aiv_givens_compensated'
                and meta['qr_preprocess'] and meta['qr_row_norm_order']==args.sort_rows
                and (b==1 or meta['scale_per_matrix']) and meta['accurate_tail']
                and math.isclose(meta['tolerance'],2.5*2**-23,rel_tol=1e-7),'invalid mixed settings')
        times=meta['stream_ms']
        runs=meta['runs']
        require(len(times)==len(runs)==args.hot+args.warmups and all(
            k['converged_matrices']==b and k['stage3_converged'] and k['fused_ms']==t
            and k['total_stream_ms']==t and math.isfinite(t) and t>0 for k,t in zip(runs,times))
            and len({(k['stage3_sweeps'],k['stage3_total_sweeps']) for k in runs})==1,
            'missing timing or unstable iteration')
        files={'sigma.bin'}
        if want_u or want_v:
            files.add('Q_order.bin')
            order=np.fromfile(dest/'Q_order.bin',dtype=np.int32).reshape(b,n)
            require((order==np.arange(n)).all(),'unsorted factor')
        if want_u:
            files.add('Q.bin')
        if want_v:
            files.add('Vt.bin')
        require({p.name for p in dest.glob('*.bin')}==files,'factor set mismatch')
        s=read_f32(dest/'sigma.bin',(b,n))
        require((s>=0).all() and (np.diff(s,axis=1)<=0).all(),'invalid spectrum')
        u=read_f32(dest/'Q.bin',x.shape) if want_u else None
        vt=read_f32(dest/'Vt.bin',x.shape) if want_v else None
        result=dict(metrics=meta,median_ms=median(times[args.warmups:]),
                    output_sha256={k:sha(dest/k) for k in sorted(files)})
        if want_u and want_v:
            acc=reference(x,s,u,vt)
            for key in ('u_orth_max','vt_orth_max','reconstruction_max'):
                require(acc[key]<5e-5,f'{case} failed {key} {acc[key]}')
            result['accuracy']=acc
        return result


def run_one(a,g,r,worker,log,identity):
    case=str(r['case_id'])
    require(case.replace('_','').isalnum(),'invalid case name')
    path=a.out/'cases'/(case+'.json')
    if path.exists():
        prev=json.loads(path.read_text())
        require(prev['identity']==identity and prev['source']==r,'stale result')
        return
    n,b,cond,seed=(int(r[k]) for k in ('n','batch','cond','seed'))
    require(n==int(r['m']) and n in (8,16,24,32) and 1<=b<=16384,'unsupported benchmark')
    with tempfile.TemporaryDirectory(prefix='micro-in-') as tmp:
        data=Path(tmp)
        x=g.generate_batch(n,n,b,cond,seed=seed,verbose=False)[0]
        require(x.dtype==np.float32 and x.shape==(b,n,n),'generator contract')
        if a.edges:
            # Each AIV should be able to consume a zero matrix and then
            # a different exponent. Avoid exactly repeating a work group.
            x*=np.exp2(np.resize(np.array([-60,0,60],dtype=np.float32),b))[:,None,None]
            x[0]=0
        x.tofile(data/'A_batch.bin')
        digest=sha(data/'A_batch.bin')
        modes=list(OUTPUTS) if a.edges else ['withU','noU']
        if (seed^(seed>>1))&1:
            modes.reverse()

        def trial():
            results={k:solve(worker,log,case,data,x,k,a) for k in modes}
            for key in ('sigma.bin','Q.bin','Vt.bin'):
                distinct={v['output_sha256'][key] for v in results.values() if key in v['output_sha256']}
                require(len(distinct)==1,f'{case} {key} depends on output selection')
            return results

        results=matched_group(trial,log,worker.close)
        require(sha(data/'A_batch.bin')==digest,'input changed')
        record=dict(identity=identity,source=r,input_sha256=digest,modes=results)
        part=path.with_suffix('.tmp')
        part.write_text(json.dumps(record,allow_nan=False,sort_keys=True)+'\n')
        part.replace(path)
        err=results['withU']['accuracy']
        print(case,*[round(results[k]['median_ms'],6) for k in ('withU','noU')],
              'smax=%.3g umax=%.3g'%(err['s_max'],err['u_max']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('worker','generator','csv','out'):
        p.add_argument('--'+name,type=Path,required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--case-ids',nargs='+',type=int)
    group.add_argument('--mid',action='store_true')
    group.add_argument('--edges',action='store_true')
    p.add_argument('--sort-rows',action='store_true')
    p.add_argument('--warmups',type=int,default=3)
    p.add_argument('--hot',type=int,default=10)
    a=p.parse_args()
    require(a.hot>0 and a.warmups>=1 and a.hot+a.warmups<=100,'invalid repetitions')
    os.umask(0o077)
    (a.out/'cases').mkdir(exist_ok=True,parents=True)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    worker=Resident(a.worker)
    rows=list(entries(a))
    require(len(rows)==(20 if a.edges else 64 if a.mid else len(set(a.case_ids))
                        if a.case_ids else 240),'unexpected benchmark size')
    require(len({r['case_id'] for r in rows})==len(rows),'duplicate case')
    identity=dict(worker=worker.digest,generator=sha(a.generator),csv=sha(a.csv),
                  sort_rows=a.sort_rows,mid=a.mid,edges=a.edges,script=sha(Path(__file__)),
                  warmups=a.warmups,hot=a.hot,physical=7,logical=1)
    with (a.out/'device.log').open('a') as log:
        try:
            for i,row in enumerate(rows):
                run_one(a,g,row,worker,log,identity)
                if (i+1)%24==0:
                    worker.close()
        finally:
            worker.close()
    blob=b''.join((a.out/'cases'/(str(r['case_id'])+'.json')).read_bytes() for r in rows)
    (a.out/'samples.jsonl.gz').write_bytes(gzip.compress(blob,mtime=0))
    print('verified',len(rows),'cases',flush=True)


if __name__=='__main__':
    main()
