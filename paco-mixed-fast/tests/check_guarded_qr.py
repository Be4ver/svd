#!/usr/bin/env python3
"""Check 64-column post-projection QR, including the device-local fallback."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile

import numpy as np

from benchmark_aspect import cases_from_csv, raw, sha
from benchmark_balance import make_input
from check_camodel import simulate
from reference_projection import project


# Case names and expected decisions. Generated panels may legitimately fall
# back. Validate such results against the same kernel without the fast path.
KINDS={'random':1,'graded':1,'spread':3,'near':2,'duplicate':2,'zero':2,'tiny':2}


def synthetic(kind,m):
    if m<128 or m>8192 or m%64:
        raise ValueError('panel must have 2 to 128 complete tiles')
    x=np.random.default_rng(1729+m).normal(size=(m,64)).astype('f4')
    x/=np.float32(math.sqrt(m))
    if kind=='spread':
        # Each 2x2 block passes the pivot test. Taken together the
        # normalized inverse norm is much too large for this fast path.
        x[:]=0
        x[:64]=np.eye(64)
        x[:,1::2]=x[:,::2]+np.float32(.25)*x[:,1::2]
    elif kind=='graded':
        x*=np.geomspace(1,1e-8,64,dtype='f4')
    elif kind=='near':
        x[:,-1]=x[:,0]+np.float32(1e-6)*x[:,1]
    elif kind=='duplicate':
        x[:,-1]=x[:,0]
    elif kind=='zero':
        x[:,-1]=0
    elif kind=='tiny':
        x[:,-1]*=np.float32(1e-14)
    elif kind!='random':
        raise ValueError(kind)
    return x


def check_factors(x,r,q,accepted):
    x=x.astype(float)
    r=r.astype(float)
    if not np.isfinite(r).all() or np.any(np.tril(r,-1)) or (accepted and not (r.diagonal()>0).all()):
        raise ValueError('invalid R')
    norm=np.linalg.norm(x,axis=0)
    norm[norm==0]=1.
    scaled=x/norm
    cov=x.T@x
    target=scaled.T@scaled
    metrics=dict(gram_residual=float(np.linalg.norm(r.T@r-cov)/np.linalg.norm(cov)),
                 scaled_gram=float(np.linalg.norm((r/norm).T@(r/norm)-target)/np.linalg.norm(target)))
    if q is not None:
        q=q.astype(float)
        diff=q@r-x
        metrics.update(reconstruction=float(np.linalg.norm(diff)/np.linalg.norm(x)),
                       max_col_residual=float((np.linalg.norm(diff,axis=0)/norm).max()),
                       u_orth=float(np.linalg.norm(q.T@q-np.eye(64))/8))
    if any(not (0<=v<2e-5) for v in metrics.values()):
        raise ValueError(f'inaccurate QR {metrics}')
    return metrics


def hardware(a,data,name,params):
    from balance_guard import run_cli
    from validate_mixed import preflight
    _,m,n,setting,want,_=params
    cmd=[str(a.binary.resolve()),'1',str(m),str(n),'1','40','100',
         '--precision','mixed','--input-dir',str(data),'--output-dir',str(data),
         '--repeat',str(a.repeat),'--qr-q','thin',
         '--tall-qr','guarded' if setting else 'householder']
    if not want:
        cmd.append('--r-only')
    log=a.out/(name+'.log')
    with log.open('w') as out:
        preflight(out)
        run_cli(cmd,out)
    times=[float(t) for t in re.findall(r'device_ms=([0-9.e+E-]+)',log.read_text())]
    if len(times)!=a.repeat or not all(math.isfinite(t) and t>0 for t in times):
        raise ValueError(f'invalid timing {name}')
    return dict(params=params,samples_ms=times,device_ms=median(times[1:]),log_hash=sha(log))


def probe(a,x,source,label,expected,want,setting):
    m,n=x.shape
    name=f'{label}_{m}_q{int(want)}_g{setting}'
    with tempfile.TemporaryDirectory(prefix='svd-panel-') as td:
        data=Path(td)
        matrix=data/'A_batch.bin'
        x.tofile(matrix)
        record=dict(scope='ascend910b3' if a.device else 'simulator_only',mode='panel',binary=sha(a.binary),
                    label=label,rows=m,cols=n,sha256=sha(matrix),**source)
        params=['qr',m,n,setting,int(want),1]
        record.update(hardware(a,data,name,params) if a.device else simulate(a,data,a.out,name,params))
        log=(a.out/(name+'.log')).read_text()
        if 'input_preserved=1' not in log or (not a.device and len(record['model_ticks'])!=1):
            raise ValueError(f'invalid single-panel test {name}')
        status=re.findall(r'^guarded_qr_status=([123])$',log,re.M)
        if len(status)!=int(setting==2)*(a.repeat if a.device else 1) or len(set(status))>1:
            raise ValueError(f'invalid panel status {name}')
        decision=int(status[0]) if status else 0
        if expected is not None and decision!=expected:
            raise ValueError(f'{name} chose {decision}, expected {expected}')
        r=raw(data/'R.bin',(n,n))
        q=raw(data/'Q.bin',(m,n)) if want else None
        record.update(decision=decision,expected=expected,r_sha256=sha(data/'R.bin'),
                      q_sha256=sha(data/'Q.bin') if want else None,
                      **check_factors(x,r,q,decision==1))
        print(name,decision,record.get('model_ticks',record.get('device_ms')),record['scaled_gram'],flush=True)
        return name,record


def compare(a,x,label,expected=None,**source):
    for q in a.q:
        name,record=probe(a,x,source,label,expected,bool(q),2)
        if record['decision']!=1 or a.baseline:
            control,orig=probe(a,x,source,label,0,bool(q),0)
            same=all(orig[k]==record[k] for k in ('r_sha256','q_sha256'))
            if record['decision']!=1 and not same:
                raise ValueError(f'Householder fallback differs {name}')
            record.update(householder_equal=same,control=control)
            (a.out/(control+'.json')).write_text(json.dumps(orig,allow_nan=False)+'\n')
        (a.out/(name+'.json')).write_text(json.dumps(record,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('binary','out'):
        p.add_argument('--'+flag,required=True,type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--generator',type=Path)
    p.add_argument('--kinds',nargs='+',choices=KINDS)
    p.add_argument('--rows',nargs='+',type=int,default=[192])
    p.add_argument('--case-ids',nargs='+',type=int)
    p.add_argument('--q',nargs='+',choices=[0,1],type=int,default=[1,0])
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--msprof',action='store_true')
    p.add_argument('--device',action='store_true',help='use native_qr_probe on idle NPU 7 (ACL 1)')
    p.add_argument('--repeat',type=int,default=6,help='hardware samples, first discarded')
    p.add_argument('--timeout',type=int,default=18000)
    a=p.parse_args()
    if a.device and (a.msprof or a.repeat<2):
        p.error('use at least 2 hardware samples and omit simulator profiling')
    if a.case_ids and not (a.csv and a.generator):
        p.error('generated inputs require --csv and --generator')
    a.out.mkdir(parents=True,exist_ok=True)
    for m in a.rows:
        for kind in a.kinds or ([] if a.case_ids else KINDS):
            compare(a,synthetic(kind,m),kind,KINDS[kind])
    if not a.case_ids:
        return
    for case,row in cases_from_csv(a.csv,a.case_ids):
        m,n=int(row['m']),int(row['n'])
        if n!=64 or m<=64 or m%64 or m>8192:
            raise ValueError('expected a tall 64-column matrix')
        with tempfile.TemporaryDirectory(prefix='svd-projected-') as td:
            data=Path(td)
            make_input(case,data,a.generator,None)
            matrix=data/'A_batch.bin'
            x=raw(matrix,(m,n))
            scale=np.float32(math.ldexp(1.,min(127,math.frexp(float(np.abs(x).max()))[1])))
            x=x/scale
            # Model just the second QR. First QR and seed use NumPy.
            v=np.linalg.qr(np.linalg.qr(x,mode='r').T)[0]
            t=project(v,x.T)
            compare(a,t,'case'+str(row['case_id']),case=case,raw_sha256=sha(matrix),
                    generator=sha(a.generator),input_scale=float(scale))


if __name__=='__main__':
    main()
