#!/usr/bin/env python3
"""Compare grouped and independent compensated small-matrix solves in CAModel.

Stress the actual row interleave and cyclic addressing, including initial zero
members and tails. Store only checksums and differences, never the input matrices.
No simulated clock is converted to a time or used as hardware evidence.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_balance import sha
from benchmark_micro_batch import read_f32, reference, require
from check_camodel import simulate
from check_micro_tail import difficult


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def stress(g,n,b):
    x=g.generate_batch(n,n,b,10**8,seed=10000*n+b,verbose=False)[0]
    x*=np.exp2(np.resize(np.array([-60,0,60],dtype=np.float32),b))[:,None,None]
    x[0]=0
    return x


def hard(g,prior):
    """Place each difficult member at each offset of a vector group."""
    r=prior['source']
    n,b,seed=(int(r[k]) for k in ('n','batch','seed'))
    width=8 if n==8 else 4
    x=g.generate_batch(n,n,b,int(r['cond']),seed=seed,verbose=False)[0]
    require(fingerprint(x)==prior['input_sha256'],'full batch changed')
    indices,_=difficult(x,8)
    require(indices==prior['indices'] and fingerprint(x[indices])==prior['subset_sha256'],
            'ill-conditioned members changed')
    # AIV i owns positions i, i+40, ... . Shift the selected inputs by
    # one member per offset, then fill the remaining lanes with originals.
    positions=np.arange(40*width).reshape(width,40)
    for j,row in enumerate(positions):
        row[:8]=np.roll(indices,j)
    return x[positions.ravel()],positions[:,:8].tolist()


def solve(args,x,label):
    b,n,_=x.shape
    cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
         '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
    with tempfile.TemporaryDirectory(prefix='svd-pack-') as tmp:
        data=Path(tmp)
        x.tofile(data/'A_batch.bin')
        r=simulate(args,data,args.out,label,cmd)
        meta=json.loads((data/'metrics.json').read_text())
        step,=meta['runs']
        require(r['errors']==r['ldp_diagnostics']==0 and meta['aiv']==40 and meta['aic']==0
                and meta['batch']==b and meta['converged'] and meta['scale_per_matrix']
                and meta['matrix_schedule']=='cyclic' and not meta['qr_row_norm_order']
                and step['converged_matrices']==b and sha(data/'A_batch.bin')==fingerprint(x),
                'invalid packed execution')
        require(not (data/'B_rot.bin').exists() and
                (np.fromfile(data/'Q_order.bin',dtype='i4').reshape(b,n)==np.arange(n)).all(),
                'invalid output set or permutation')
        s=read_f32(data/'sigma.bin',(b,n))
        u=read_f32(data/'Q.bin',x.shape)
        vt=read_f32(data/'Vt.bin',x.shape)
        nz=np.max(np.abs(x),axis=(1,2))>0
        require((s[nz]>0).all() and (np.diff(s,axis=1)<=0).all(),'invalid spectrum')
        err=reference(x,s,u,vt)
        require(err['s_max']<1e-3 and max(err[k] for k in (
            'u_orth_max','vt_orth_max','reconstruction_max'))<5e-5,'bad factors '+str(err))
        r.update(accuracy=err,binary=sha(args.binary),total_sweeps=step['stage3_total_sweeps'],
                 outputs={f.name:sha(f) for f in data.glob('*.bin') if f.name!='A_batch.bin'})
        return r,(s,u,vt)


def differences(before,after):
    out={}
    for k,x,y in zip(('sigma','u','vt'),before,after):
        diff=(x.view('u4')!=y.view('u4')).reshape(len(x),-1).any(axis=1)
        delta=np.abs(x.astype('f8')-y)
        changed=np.flatnonzero(diff).tolist()
        out[k]=dict(different_matrices=len(changed),first_indices=changed[:20],
                    max_abs=float(delta.max()),max_scaled=float(
                        (delta/np.maximum(np.abs(x.astype('f8')),1e-300)).max()) if k=='sigma' else None)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','out','generator'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--hard',type=Path,help='original check_micro_tail.py output')
    p.add_argument('--case',help='stress order x batch, such as 8x321')
    p.add_argument('--timeout',type=int,default=21600)
    a=p.parse_args()
    if bool(a.hard)==bool(a.case) or (a.case and not a.baseline):
        p.error('specify --hard or both --case and --baseline')
    a.out.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    report=dict(scope='camodel',generator=sha(a.generator),script=sha(Path(__file__)))
    if a.hard:
        prior=json.loads(a.hard.read_bytes())
        require(prior['generator']==report['generator'],'generator changed')
        x,indices=hard(g,prior)
        name='pack_hard_'+str(prior['source']['case_id'])
        report.update(prior=sha(a.hard),indices=indices)
    else:
        n,b=map(int,a.case.split('x'))
        require(n in (8,16,24,32) and 80<b<=384,'unsupported probe')
        x=stress(g,n,b)
        name=f'pack_{n}_{b}'
    dest=a.out/(name+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    report.update(n=x.shape[1],batch=len(x),input_sha256=fingerprint(x))
    print(name,'input',report['input_sha256'],flush=True)
    r,outputs=solve(a,x,name)
    report['packed']=r
    if a.hard:
        s,u,vt=outputs
        first=np.arange(8)
        args=np.asarray([40*j+np.roll(first,-j) for j in range(len(indices))])
        require(np.all(x[args]==x[first]),'index mismatch')
        checks={}
        for k,z in zip(('sigma.bin','Q.bin','Vt.bin'),outputs):
            checks[k]=dict(same_within_group=all(fingerprint(z[sl])==fingerprint(z[first]) for sl in args),
                           same_as_single=fingerprint(z[first])==prior['outputs'][k])
        report['factor_checks']=checks
        report['hard_accuracy']=reference(x[first],s[first],u[first],vt[first])
    if a.baseline:
        a.binary=a.baseline
        report['baseline'],original=solve(a,x,name+'_baseline')
        report['delta']=differences(original,outputs)
    dest.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print(name,r['accuracy']['s_max'],report.get('factor_checks',{}),report.get('delta',{}),flush=True)


if __name__=='__main__':
    main()
