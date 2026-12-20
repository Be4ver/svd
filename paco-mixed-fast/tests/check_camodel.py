#!/usr/bin/env python3
"""CPU-only CANN CAModel tests. Model ticks must never be compared to GPU wall time."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np

from benchmark_aspect import accuracy, cases_from_csv, raw, reference, sha
from benchmark_balance import make_input
from reference_projection import project


def simulate(a,data,dest,name,params):
    exe=a.binary.resolve()
    home=Path(os.environ['ASCEND_HOME_PATH'])
    libs=str(home/'tools/simulator/Ascend910B3/lib')+':'+str(home/'lib64')
    env=dict(os.environ,LD_LIBRARY_PATH=libs,CAMODEL_LOG_PATH=str(data))
    linked=subprocess.check_output(['ldd',exe],env=env,text=True)
    if ('libruntime_camodel.so' not in linked or 'not found' in linked or 'libascend_hal' in linked or
            ('libnpu_drv.so => '+libs.split(':')[0]+'/') not in linked or
            'libruntime.so' in linked or 'libascendcl' in linked):
        raise ValueError('expected CAModel only')
    log=dest/(name+'.log')
    # A missing code line can leave the simulator executing an endless
    # invalid loop. Stop only the child we launched and keep its log.
    cmd=[str(exe),*map(str,params)]
    with log.open('w') as fp, log.open('rb') as reader, subprocess.Popen(
            cmd,cwd=data,env=env,stdout=fp,stderr=subprocess.STDOUT) as child:
        deadline=time.monotonic()+a.timeout
        pending=b''
        try:
            while True:
                left=deadline-time.monotonic()
                if left<=0:
                    raise subprocess.TimeoutExpired(cmd,a.timeout)
                try:
                    code=child.wait(timeout=min(15,left))
                except subprocess.TimeoutExpired:
                    new=pending+reader.read()
                    if b'exec unknown instr' in new:
                        raise RuntimeError(f'invalid CAModel instruction, see {log}')
                    pending=new[-32:]
                    continue
                if code:
                    raise subprocess.CalledProcessError(code,cmd)
                break
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
    text=log.read_text()
    ticks=[int(x) for x in re.findall(r'Total tick:\s*(\d+)',text)]
    if not ticks or 'Model stopped successfully' not in text:
        raise ValueError('missing simulator completion')
    d=dict(params=params,model_ticks=ticks,errors=text.lower().count('[error]'),
           ldp_diagnostics=text.count('ldp_read_stb'),log_hash=sha(log))
    if d['errors']!=d['ldp_diagnostics']:
        raise RuntimeError(f'unexpected simulator error in {log}')
    if getattr(a,'msprof',False):
        from profile_model import export_single_aiv, export_team
        if params[0] in ('micro','finish64','pairs','dots'):
            d['profile']=export_single_aiv(data,dest,name)
        elif params[0] in ('qr','gram'):
            d['team']=export_team(data,1 if params[0]=='gram' else 20)
        else:
            raise ValueError('the simulator export requires a single launch')
    return d


def recover_right(a,data,name,wt,v,ref,s,u,source):
    # Compare the exact same computed W^T and V, without rerunning the SVD.
    # The three controls are CPU products. Only the candidate runs on CAModel.
    exact=wt.astype('f8')@v.astype('f8').T
    rounded=exact.astype('f4')
    ordinary=wt@v.T
    target=data/'right'
    target.mkdir()
    wt.tofile(target/'A_batch.bin')
    v.tofile(target/'init.bin')
    model=simulate(a,target,a.out,name+'_right',['right64',64,64,0,0,0])
    out=np.array(raw(target/'product.bin',(64,64)))
    err=lambda y:float(np.max(np.abs(y-exact)))
    source['right_product']=dict(**model,wt=sha(target/'A_batch.bin'),basis=sha(target/'init.bin'),
        output=sha(target/'product.bin'),max_error=err(out),cpu_max_error=err(ordinary),
        rounded_max_error=err(rounded),match_rounded=int((rounded==out).sum()),
        cpu=accuracy(ref,s,u,ordinary),rounded=accuracy(ref,s,u,rounded),
        double=accuracy(ref,s,u,exact))
    if not np.isfinite(out).all() or err(out)>err(rounded)+2e-9:
        raise ValueError('inaccurate compensated right product')
    return out


def probe(a,case,row):
    m,n=int(row['m']),int(row['n'])
    want_u,want_v=not a.no_u,not a.no_vt
    factor=a.mode in ('factor64','polish64')
    if factor and not (want_u and want_v):
        raise ValueError('factor comparison requires both sets of vectors')
    name=f"{row['case_id']}_{a.mode}_{int(a.sort)}_{int(want_u)}_{int(want_v)}_{a.block}"
    if a.normalized:
        name+='_normalized'
    if a.recover_right:
        name+='_right64'
    with tempfile.TemporaryDirectory(prefix='svd-model-') as d:
        data=Path(d)
        make_input(case,data,a.generator,None)
        matrix=data/'A_batch.bin'
        source=dict(case=case,sha256=sha(matrix),binary=sha(a.binary),
                    generator=sha(a.generator),scope='simulator_only',mode=a.mode)
        ref=reference(data,m,n)
        x=ref[0].astype(np.float32)
        scale=np.float32(1.)
        if a.normalized:
            _,exponent=math.frexp(float(np.abs(x).max()))
            scale=np.float32(math.ldexp(1.,min(127,exponent)))
            x/=scale
            x.tofile(matrix)
            source.update(input_scale=float(scale),scaled_sha256=sha(matrix))
        if a.mode.startswith('qr'):
            thin=a.mode in ('qr_thin','qr_thin_r')
            params=['qr',m,n,int(a.sort),int(not a.mode.endswith('_r')),int(thin)]
        elif a.mode=='micro':
            if m!=n or n not in (8,16,24,32):
                raise ValueError('unsupported small matrix')
            params=['micro',n,n,int(a.sort),int(want_u),int(want_v)]
        else:
            # Only the Jacobi kernel, the initial accumulator, and the final
            # reorder run under CAModel. QR, projection and input preparation
            # here are numerical references, not an end-to-end device solve.
            order=np.argsort(-np.linalg.norm(x,axis=1)) if a.sort else np.arange(m)
            r=np.linalg.qr(x[order],mode='r')
            v=np.linalg.qr(r.T)[0]
            if a.mode=='direct':
                work=project(x.T,v)
                init=v.T.copy()
                params=['stage',n,m,a.block,int(want_v),int(want_u)]
            elif a.mode in ('compact','finish64','cube64') or factor:
                if a.mode!='compact' and n!=64:
                    raise ValueError('the 64-column finish requires 64 input columns')
                t=project(v,x.T)
                base,r=np.linalg.qr(t)
                work=r if factor else r@v.T
                init=np.eye(n,dtype=np.float32)
                for _ in range(2 if a.mode=='compact' else 0):
                    z=np.linalg.qr(work@work.T)[0]
                    work=z.T@work
                    init=z.T@init
                params=(['finish64',n,n,2 if a.mode=='polish64' else 0,int(want_u),int(want_v)]
                        if a.mode=='finish64' or factor
                        else ['stage',n,n,a.block,int(want_u),int(want_v)])
            work.tofile(matrix)
            init.tofile(data/'init.bin')
            source.update(work_sha256=sha(matrix),init_sha256=sha(data/'init.bin'))
        print('running',name,params,flush=True)
        source.update(simulate(a,data,a.out,name,params))
        if params[0]=='stage':
            log=(a.out/(name+'.log')).read_text()
            count,=re.findall(r'^sweeps=(\d+)$',log,flags=re.M)
            source.update(sweeps=int(count),reuse_output_norms='reuse_output_norms=1' in log)
            if not 1<=source['sweeps']<=100:
                raise ValueError('invalid Jacobi stage count')
        if a.mode.startswith('qr'):
            marker=re.search(r'^input_preserved=1 aligned_io=([01])$',(a.out/(name+'.log')).read_text(),re.M)
            if marker:
                source.update(input_preserved=True,aligned_io=bool(int(marker[1])))
            r=raw(data/'R.bin',(n,n)).astype(float)
            x=x.astype(float)
            err=np.linalg.norm(x.T@x-r.T@r)/np.linalg.norm(x.T@x)
            if not err<2e-5 or np.any(np.tril(r,-1)):
                raise ValueError('invalid triangular factor')
            stats=dict(gram_residual=err,r_sha256=sha(data/'R.bin'))
            if a.sort:
                order=np.fromfile(data/'order.bin',np.uint32)[:m]
                if not np.array_equal(np.sort(order),np.arange(m)):
                    raise ValueError('invalid row order')
                norm=np.linalg.norm(x[order],axis=1)
                if np.any(np.diff(norm)>1e-6*norm.max()):
                    raise ValueError('increasing row norms')
                stats.update(permutation=True)
            if not a.mode.endswith('_r'):
                q=raw(data/'Q.bin',(m,n)).astype(float)
                stats.update(reconstruction=np.linalg.norm(q@r-x)/np.linalg.norm(x),
                             u_orth=np.linalg.norm(q.T@q-np.eye(n))/math.sqrt(n))
        else:
            s=raw(data/'sigma.bin',(n,))
            if np.any(np.diff(s)>0) or not np.all(s>0):
                raise ValueError('unordered or invalid sigma')
            if a.mode=='direct':
                u=raw(data/'Vt.bin',(n,m)).T if want_u else None
                vt=raw(data/'Q.bin',(n,n)) if want_v else None
            else:
                u=raw(data/'Q.bin',(n,n)) if want_u else None
                if (a.mode in ('compact','finish64','cube64') or factor) and want_u: u=base@u.T
                vt=raw(data/'Vt.bin',(n,n)) if want_v else None
                if a.recover_right:
                    vt=recover_right(a,data,name,vt,v,ref,s*scale,u,source)
                elif factor:
                    vt=vt@v.T
            stats=accuracy(ref,s*scale,u,vt)
            del s,u,vt  # close views of temporary files before cleanup on Windows
            if a.mode in ('micro','finish64') or factor:
                status=np.fromfile(data/'status.bin',np.int32)
                if status.size!=8 or tuple(status[:2])!=(0x4d535644,n) or status[3]!=1:
                    raise ValueError('micro SVD did not converge')
                source['sweeps']=int(status[2])
                source['refined_tail_rows']=int(status[4])
                if not 0<=status[4]<=(8 if a.mode=='polish64' else 0):
                    raise ValueError('invalid refinement count')
        if (not all(math.isfinite(v) for v in stats.values() if not isinstance(v,str))
                or stats.get('s_max',0)>1e-3 or stats.get('uv_sign_mismatches',0)):
            raise ValueError(f'invalid numerical result {stats}')
        source['metrics']=stats
        source['outputs']={p.name:sha(p) for p in data.glob('*.bin')
                           if p.name not in ('A_batch.bin','init.bin')}
        print(name,stats,flush=True)
        for key in ('reconstruction','u_orth','v_orth'):
            if key in stats and not stats[key]<5e-5:
                raise ValueError('failed '+key)
        (a.out/(name+'.json')).write_text(json.dumps(source,indent=2,allow_nan=False)+'\n')


def main():
    from check_aspect_qr import QR_EDGES

    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('generator','binary','out'):
        p.add_argument('--'+flag,required=True,type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--mode',choices=('qr_full','qr_thin','qr_r','qr_thin_r','micro','direct','compact',
                                     'finish64','cube64','factor64','polish64'),
                   required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--case-ids',nargs='+',type=int)
    group.add_argument('--qr-edges',nargs='+',choices=QR_EDGES,
                       help='extra QR padding and tail inputs from check_aspect_qr')
    p.add_argument('--block',type=int,choices=(16,32,64),default=16)
    p.add_argument('--sort',action='store_true')
    p.add_argument('--normalized',action='store_true',
                   help='match the mixed driver power-of-two input scaling and restore sigma')
    p.add_argument('--no-u',action='store_true')
    p.add_argument('--no-vt',action='store_true')
    p.add_argument('--recover-right',action='store_true',
                   help='include the AIV right product for a factor or polish probe with a graph binary')
    p.add_argument('--msprof',action='store_true',help='export a QR or micro kernel with msprof op simulator')
    p.add_argument('--timeout',type=int,default=5400)
    a=p.parse_args()
    if a.recover_right and (a.mode not in ('factor64','polish64') or a.msprof):
        p.error('right product requires factor64 or polish64 without single-kernel export')
    if a.msprof and not (a.mode.startswith('qr') or a.mode in ('micro','finish64','factor64','polish64')):
        p.error('the simulator export requires a single kernel')
    if a.qr_edges:
        if not a.mode.startswith('qr'):
            p.error('--qr-edges requires a QR mode')
        cases=[(name,dict(case_id=name,m=name.split('_')[1],n=name.split('_')[2])) for name in a.qr_edges]
    else:
        if not a.csv:
            p.error('--case-ids requires --csv')
        cases=cases_from_csv(a.csv,a.case_ids)
    a.out.mkdir(parents=True,exist_ok=True)
    for case,row in cases:
        probe(a,case,row)


if __name__=='__main__':
    main()
