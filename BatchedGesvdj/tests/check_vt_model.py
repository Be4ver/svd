#!/usr/bin/env python3
"""Check finalization and ordering on the batch executable in CAModel.

This diagnostic uses powers of two to isolate the final reciprocal from
the Jacobi iteration. Only the first three members are full rank. The
other two exercise exact zero rows and zero matrix handling. No timing.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from check_camodel import simulate
from right_vectors import check_positive_rows, right_errors


def diagonal(n):
    # Every nonzero column has one exactly representable entry. Even
    # after scaling, the smallest nonzero squared norm stays normal.
    spectrum=np.exp2(-np.rint(np.linspace(0.,31.,n))).astype(np.float32)
    x=np.eye(n,dtype=np.float32)[None]*spectrum[None,:,None]
    x=x*np.exp2(np.array([-60,0,60,0,0],dtype=np.float32))[:,None,None]
    x[3,1::2]=0.
    x[4]=0.
    return np.ascontiguousarray(x[:,::-1,:])


def require(ok,why):
    if not ok:
        raise ValueError(why)


def run(a,n):
    x=diagonal(n)
    if a.full_rank:
        x=x[:3]
    b=len(x)
    name=('positive_' if a.full_rank else '')+f'{a.route}_n{n}'
    target=a.out/(name+'.json')
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix='svd-right-') as tmp:
        d=Path(tmp)
        src=d/'A_batch.bin'
        x.tofile(src)
        h=sha(src)
        cmd=[n,n,b,'--compute-q','--repeat',1,'--max-sweeps',200,
             '--tol','1.1920929e-7','--sort','--input-dir','.','--output-dir','.']
        if a.route=='queue':
            require(n==32,'queue probe uses order 32')
            cmd.extend(['--legacy-square','--order32-route','queue'])
        rec=simulate(a,d,a.out,name,cmd)
        meta=json.loads((d/'metrics.json').read_bytes())
        require(meta['completed_matrices']==b and meta['converged'] and meta['sort_enabled']
                and meta['compute_q'] and meta['batch']==b and meta['stream_ms']==[0]
                and sha(src)==h,'wrong launch')
        if a.route=='queue':
            require(meta['order32_route']==2,'queue dispatch')
        fixed=meta.get('vt_normalization')=='positive_norm'
        require(fixed==a.corrected,'unexpected kernel policy')
        s=np.fromfile(d/'sigma.bin',np.float32).reshape(b,n)
        vt=np.fromfile(d/'Vt.bin',np.float32).reshape(x.shape)
        rot=np.fromfile(d/'B_rot.bin',np.float32).reshape(x.shape)
        order=np.fromfile(d/'Q_order.bin',np.int32).reshape(b,n)
        q=np.fromfile(d/'Q.bin',np.float32).reshape(x.shape)
        truth=np.sort(np.max(np.abs(x),axis=2),axis=1)[:,::-1]
        require(np.array_equal(s,truth),'diagonal spectrum changed')
        full=right_errors(s[:3],vt[:3],rot[:3],order[:3])
        deficient=None if a.full_rank else right_errors(s[3:],vt[3:],rot[3:],order[3:])
        require((a.full_rank or deficient['zero_sigma']==n+n//2) and np.isfinite(q).all(),'zero rows')
        expected=(truth>0)&(truth<=truth[:,:1]*1.e-6)
        if fixed:
            check_positive_rows(full)
            if deficient is not None:
                check_positive_rows(deficient)
                require(deficient['zero_vt_rows']==deficient['zero_sigma'],'bad zero norms')
            require(full['vt_orth_max']<1e-6 and full['vt_rotated_row_rel_max']<1e-6,
                    'bad full right factor')
        else:
            lost=(s>0)&(np.linalg.norm(vt.astype(float),axis=2)==0)
            require(np.array_equal(lost,expected) and lost.any(),'cutoff mismatch')
        u=np.take_along_axis(q,order[:,:,None],axis=1).transpose(0,2,1)
        xr=x.astype(float)
        norm=np.linalg.norm(xr,axis=(1,2))
        err=np.linalg.norm((u.astype(float)*s[:,None,:])@vt-xr,axis=(1,2))/np.where(norm,norm,1.)
        require(float(err.max())<5.e-5,'reconstruction failed')
        rec.update(scope='camodel_exact_diagonals',n=n,b=b,route=a.route,corrected=fixed,
                   script=sha(Path(__file__)),validator=sha(Path(__file__).with_name('right_vectors.py')),
                   input_sha256=h,binary=sha(a.binary),schedule=meta['schedule'],
                   launch_aic=meta['launch_aic'],launch_aiv=meta['launch_aiv'],
                   total_sweeps=meta['total_sweeps'],full=full,deficient=deficient,
                   reconstruction_max=float(err.max()),
                   outputs={p.name:sha(p) for p in d.glob('*.bin') if p!=src})
        target.write_text(json.dumps(rec,allow_nan=False,indent=2)+'\n')
        print(name,fixed,full['missing_positive_rows'],full['vt_orth_max'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--orders',nargs='+',type=int,choices=(8,16,24,32),default=[8,16,24,32])
    p.add_argument('--route',choices=('resident','queue'),default='resident')
    p.add_argument('--corrected',action='store_true')
    p.add_argument('--full-rank',action='store_true')
    p.add_argument('--timeout',type=int,default=9000)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for n in a.orders:
        run(a,n)


if __name__=='__main__':
    main()
