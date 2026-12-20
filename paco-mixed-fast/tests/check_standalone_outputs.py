#!/usr/bin/env python3
"""Exercise the independent FP32/FP16 output switches in CAModel or on logical 1."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from balance_guard import run_cli
from benchmark_aspect import OUTPUTS,accuracy,raw,sha
from check_camodel import simulate
from validate_mixed import preflight

SELECT={'legacy':(True,True),**OUTPUTS}


def factors(folder,m,n,batch,want_u,want_v,rot):
    """Transform the legacy Q row permutation to the thin left factor."""
    k=min(m,n)
    expected={'sigma.bin'}
    if want_u:
        expected.update(('Q.bin','Q_order.bin'))
    if want_v:
        expected.add('Vt.bin')
    if rot:
        expected.add('B_rot.bin')
    if expected!={f.name for f in folder.glob('*.bin') if f.name!='A_batch.bin'}:
        raise ValueError('incorrect output set')
    s=np.array(raw(folder/'sigma.bin',(batch,k)),dtype='f8')
    if (s<0).any() or (np.diff(s,axis=1)>0).any() or not np.isfinite(s).all():
        raise ValueError('invalid spectrum')
    vt=np.array(raw(folder/'Vt.bin',(batch,k,n)),dtype='f8') if want_v else None
    u=None
    if want_u:
        q=np.array(raw(folder/'Q.bin',(batch,m,m)),dtype='f8')
        indices=np.fromfile(folder/'Q_order.bin',np.int32).reshape(batch,k)
        if np.any((indices<0)|(indices>=m)) or (np.diff(np.sort(indices),axis=1)==0).any():
            raise ValueError('invalid permutation')
        u=q[np.arange(batch)[:,None],indices].transpose(0,2,1)
    for z in (u,vt):
        if z is not None and not np.isfinite(z).all():
            raise ValueError('nonfinite factor')
    if rot and not np.isfinite(raw(folder/'B_rot.bin',(batch,m,n))).all():
        raise ValueError('nonfinite rotated matrix')
    return (s,u,vt),{k:sha(folder/k) for k in sorted(expected)}


def run(a,g,m,n,b,precision,qr,mode):
    name=f'{precision}_{m}_{n}_{b}_{qr}_{mode}'
    u,v=SELECT[mode]
    rot=mode=='legacy'
    print('checking',name,flush=True)
    with tempfile.TemporaryDirectory(prefix='standalone-') as td:
        data=Path(td)
        seed=(m*71+n*11+b)
        x=g.generate_batch(m,n,b,100,seed=seed,dtype=np.float32,verbose=False)[0]
        if x.shape!=(b,m,n) or x.dtype!=np.float32:
            raise ValueError('unexpected generated shape')
        x.tofile(data/'A_batch.bin')
        input_hash=sha(data/'A_batch.bin')
        # A previous job in the same output directory may have requested more factors.
        for f in ('Q.bin','Q_order.bin','B_rot.bin','Vt.bin'):
            (data/f).write_bytes(b'old')
        base='.' if a.simulator else td
        flags=['graph' if a.simulator else '1',str(m),str(n),str(b),'40','100',
               '--precision',precision,'--qr',qr,'--input-dir',base,'--output-dir',base,
               '--compute-vt','on' if v else 'off']
        if u:
            flags+=['--compute-u']
        if v and not rot:
            flags+=['--no-b-rot']
        if a.simulator:
            record=simulate(a,data,a.out,name,flags)
        else:
            with (a.out/(name+'.log')).open('w') as log:
                preflight(log)
                run_cli([str(a.binary.resolve()),*flags],log)
            record={}
        meta=json.loads((data/'metrics.json').read_text())
        trial,=meta['runs']
        if not (meta['precision']==precision and meta['converged'] and trial['stage3_converged']
                and meta['compute_vt']==v and meta['compute_u']==u and meta['b_rows']==(m if rot else 0)
                and meta['qr_preprocess']==(qr=='on') and input_hash==sha(data/'A_batch.bin')
                and meta['jacobi_accumulates_q']==(u or (m<n and v and qr=='on'))):
            raise ValueError('invalid dispatch / convergence / input mutation')
        (s,left,right),hashes=factors(data,m,n,b,u,v,rot)
        values=[]
        for j in range(b):
            matrix=x[j].astype('f8')
            ref=(matrix,*np.linalg.svd(matrix,full_matrices=False))
            err=accuracy(ref,s[j],left[j] if u else None,right[j] if v else None)
            if not all(math.isfinite(z) for z in err.values()):
                raise ValueError('invalid accuracy')
            if err['s_max']>(2.e-4 if precision=='fp32' else .12) or any(
                    err.get(k,0)>(5e-5 if precision=='fp32' else .035)
                    for k in ('reconstruction','u_orth','v_orth')) or err.get('uv_sign_mismatches',0):
                raise ValueError('failed standalone check '+str(err))
            values.append(err)
        record.update(scope='camodel' if a.simulator else 'ascend910b3',source=sha(Path(__file__)),
                      binary=sha(a.binary),generator=sha(a.generator),input_sha256=input_hash,
                      precision=precision,m=m,n=n,batch=b,qr=qr,mode=mode,seed=seed,cond=100,
                      output_sha256=hashes,accuracy=values,sweeps=trial['stage3_sweeps'])
        (a.out/(name+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(name,'s_max',max(e['s_max'] for e in values),flush=True)
        gain=bool(meta['fp16_block_scaled'] and meta['jacobi_accumulates_q'])
        return hashes,s,gain,trial['stage3_sweeps']


def compare_outputs(results):
    """Require exact shared factors within a fixed normalization path."""
    from itertools import combinations
    for one,two in combinations(results,2):
        x,a,scale_x,rounds_x=results[one]
        y,b,scale_y,rounds_y=results[two]
        if rounds_x!=rounds_y:
            raise ValueError('sweep count changed for '+one+' and '+two)
        if scale_x==scale_y:
            if any(x[k]!=y[k] for k in x.keys() & y.keys()):
                raise ValueError('common output changed for '+one+' and '+two)
        else:
            # FP16 NormalizeHalfFactors corrects B using the length of
            # each accumulated Q row. A values-only launch has no Q.
            # Both launches have already been checked against FP64.
            if a.shape!=b.shape or not np.allclose(a,b,rtol=.01,atol=0):
                raise ValueError('FP16 spectrum drift for '+one+' and '+two)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','generator','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--simulator',action='store_true')
    p.add_argument('--timeout',type=int,default=14400)
    p.add_argument('--cases',nargs='+',default=['64x64x1','85x43x1','43x85x2'])
    p.add_argument('--precision',nargs='+',choices=('fp32','fp16'),default=['fp32','fp16'])
    p.add_argument('--qr',nargs='+',choices=('off','on'),default=['off','on'])
    p.add_argument('--modes',nargs='+',choices=SELECT,default=list(SELECT))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    for text in a.cases:
        m,n,b=map(int,text.split('x'))
        if not 1<=min(m,n)<=max(m,n)<=320 or not 1<=b<=16:
            p.error('output probe expects 1..320 rows and columns, 1..16 matrices')
        for precision in a.precision:
            for qr in a.qr:
                # Without QR the row-only algorithm would need m-n exact zero rows
                # on tall cases. Test a full-rank square or wide input instead.
                if qr=='off' and m>n:
                    continue
                results={mode:run(a,g,m,n,b,precision,qr,mode) for mode in a.modes}
                compare_outputs(results)


if __name__=='__main__':
    main()
