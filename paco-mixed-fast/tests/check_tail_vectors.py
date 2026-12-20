#!/usr/bin/env python3
"""Check tail corrections on exactly replayed FP32 outputs.

Model runs and CPU experiments only. The update uses A and the computed
triplets. The FP64 reference is reserved for scoring the resulting FP32
factors. No CPU postprocessing is counted as a device-time improvement.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.linalg import svd
from benchmark_aspect import accuracy, sha
from benchmark_micro_batch import read_f32, require
from check_camodel import simulate


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def f32(x):
    return x.astype(np.float32).astype(np.float64)


def trial(a, s, u, vt, rounding=0, take=8):
    # For a tail vector x and its partner y with value t, the residual
    # is A x - t y. Remove only its projection onto the dominant modes,
    # for which division by sigma_j is well conditioned. A change in a
    # partner contributes t * delta, much smaller than the leading term.
    v=vt.T
    n=len(s)
    require(min(a.shape)==n and u.shape==(len(a),n) and vt.shape==(n,a.shape[1]),
            'factor shape')
    tail=np.arange(max(0,n-take),n)
    tail=tail[(s[tail]>0)&(s[tail]<s[0]/1024)]
    def update(a,x,y):
        out=x.copy()
        basis=s>=s[0]/128
        if not basis.any():
            return out
        for i in tail:
            b=y[:,i]*s[i]
            start=x[:,i]
            r=a@start-b
            # Never use the reference factors or the reference singular values.
            d=x[:,basis]@((y[:,basis].T@r)/s[basis])
            z=f32(start-d)
            if rounding:
                # CPU control. One coordinate at a time, using only changes
                # between representable FP32 values. Restrict the change to a
                # single rounding step at that coordinate per iteration.
                for _ in range(rounding):
                    r0=a@z-b
                    g=a.T@r0
                    up=np.nextafter(z.astype(np.float32),
                                    np.where(g<0,np.inf,-np.inf).astype(np.float32))
                    dc=up.astype(float)-z
                    change=(2*g+(a*a).sum(axis=0)*dc)*dc
                    j=int(change.argmin())
                    if change[j]>=0:
                        break
                    z[j]+=dc[j]
            if (np.linalg.norm(z-start)<=2.e-6 and
                    np.linalg.norm(a@z-b)<np.linalg.norm(r)):
                out[:,i]=z
        return out
    un=update(a.T,u,v)
    vn=update(a,v,u)
    for i in tail:
        def score(l,r):
            return np.array([np.linalg.norm(a@r[:,i]-l[:,i]*s[i]),
                             np.linalg.norm(a.T@l[:,i]-r[:,i]*s[i])])
        if np.any(score(un,vn)>score(u,v)*(1+2.e-6)):
            un[:,i]=u[:,i]
            vn[:,i]=v[:,i]
    return un,vn.T


def compare(a,s,u,vt):
    ref=(a,*svd(a,full_matrices=False,lapack_driver='gesdd'))
    rows={}
    for label,k in [('original',None),('correct',0),('round1',1),('round4',4)]:
        l,r=(u,vt) if k is None else trial(a,s,u,vt,k)
        require(np.array_equal(l,f32(l)) and np.array_equal(r,f32(r)),'FP32 output')
        metrics=accuracy(ref,s,l,r)
        metrics.update(u_updates=int((u!=l).any(axis=0).sum()),vt_updates=int((vt!=r).any(axis=1).sum()),
                       u_move=float(np.linalg.norm(l-u,axis=0).max()),
                       v_move=float(np.linalg.norm(r-vt,axis=1).max()))
        require(not metrics['uv_sign_mismatches'] and max(metrics[t] for t in
                ('v_orth','u_orth','reconstruction'))<5.e-5,'bad factor')
        rows[label]=metrics
    return rows


def run(a):
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    a.out.mkdir(parents=True,exist_ok=True)
    n=a.n
    with gzip.open(a.source,'rt') as f:
        rows=[d for d in map(json.loads,f) if int(d['source_row']['n'])==n]
    require(len(rows)==4 and {int(d['source_row']['cond_exp']) for d in rows}=={2,4,6,8},
            'four original inputs required')
    inputs=[]
    for d in rows:
        r=d['source_row']
        require(r['suite']=='batch' and int(r['m'])==n and int(r['batch'])==1,'shape')
        x=g.generate_batch(n,n,1,int(r['cond']),seed=int(r['seed']),dtype=np.float32,verbose=False)[0]
        require(digest(x)==d['input_sha256'],'input changed')
        inputs.append(x[0])
    b=len(rows)
    name=f'vectors_{n}'
    dest=a.out/(name+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(prefix='svd-vectors-') as tmp:
        folder=Path(tmp)
        np.array(inputs).tofile(folder/'A_batch.bin')
        cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
             '--compute-u','--compute-vt','on','--no-b-rot','--input-dir','.','--output-dir','.']
        result=simulate(a,folder,a.out,name,cmd)
        meta=json.loads((folder/'metrics.json').read_text())
        require(meta['converged'] and meta['batch']==meta['aiv']==b and not meta['aic']
                and not meta.get('grouped_matrices',0) and not meta['qr_row_norm_order'],'dispatch')
        s=read_f32(folder/'sigma.bin',(b,n))
        u=read_f32(folder/'Q.bin',(b,n,n))
        vt=read_f32(folder/'Vt.bin',(b,n,n))
        info=[]
        for k,(x,d) in enumerate(zip(inputs,rows)):
            key=int(d['source_row']['case_id'])
            obs=d['variants']['fast']['withU']
            h={file+'.bin':digest(factor) for file,factor in
               [('sigma',s[k]),('Q',u[k]),('Vt',vt[k])]}
            match=all(obs['output_sha256'][file]==value for file,value in h.items())
            scores=compare(*(z.astype(float) for z in (x,s[k],u[k],vt[k])))
            info.append(dict(case_id=key,input_sha256=digest(x),outputs=h,exact=match,scores=scores))
            print(key,match,*[(label,round(v['av_tail_max'],5),round(v['atu_tail_max'],5))
                              for label,v in scores.items()],flush=True)
        result.update(factor_residual_check=meta.get('factor_residual_check',False),
                      changed_u_columns=meta['runs'][0].get('changed_u_columns',0),
                      changed_v_columns=meta['runs'][0].get('changed_v_columns',0),
                      scope='CAModel_and_CPU',cases=info,binary=sha(a.binary),script=sha(Path(__file__)),
                      generator=sha(a.generator),source=sha(a.source),n=n)
        dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','binary','generator','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--n',type=int,choices=[8,16,24,32],required=True)
    p.add_argument('--timeout',type=int,default=10800)
    run(p.parse_args())
