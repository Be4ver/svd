#!/usr/bin/env python3
"""Validate the compiled small-batch graph on CAModel. No device-time estimate."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_aspect import OUTPUTS
from benchmark_balance import sha
from benchmark_micro_batch import read_f32, reference, require
from check_camodel import simulate


def run(a,g,n,b,mode):
    require(n in (8,16,24,32) and 2<=b<=384,'unexpected shape')
    name=f'n{n}_b{b}_{mode}_e{a.exponent}_s{int(a.sort_rows)}'
    record=a.out/(name+'.json')
    if record.exists():
        raise FileExistsError(record)
    want_u,want_v=OUTPUTS[mode]
    with tempfile.TemporaryDirectory(prefix='svd-microbat-') as tmp:
        data=Path(tmp)
        x=g.generate_batch(n,n,b,10**a.exponent,seed=10000*n+b,verbose=False)[0]
        x*=np.exp2(np.resize(np.array([-60,0,60],dtype=np.float32),b))[:,None,None]
        x[0]=0
        x.tofile(data/'A_batch.bin')
        cmd=['graph',n,n,b,40,100,'--precision','mixed','--preset','aspect',
             '--input-dir','.','--output-dir','.','--no-b-rot',
             '--compute-vt','on' if want_v else 'off']
        if want_u:
            cmd+=['--compute-u']
        if a.sort_rows:
            cmd+=['--qr-row-order','norm']
        rec=dict(scope='camodel',input_sha256=sha(data/'A_batch.bin'),generator=sha(a.generator),
                 binary=sha(a.binary),mode=mode,n=n,batch=b)
        rec.update(simulate(a,data,a.out,name,cmd))
        meta=json.loads((data/'metrics.json').read_text())
        run,=meta['runs']
        require(meta['aiv']==min(b,40) and meta['aic']==0 and meta['batch']==b and
                meta['converged'] and meta['scale_per_matrix'] and meta['matrix_schedule']=='cyclic'
                and run['converged_matrices']==b and meta['qr_row_norm_order']==a.sort_rows,
                'batch contract or convergence')
        s=read_f32(data/'sigma.bin',(b,n))
        require(not s[0].any() and (s[1:]>0).all() and (np.diff(s,axis=1)<=0).all(),'spectrum')
        u=read_f32(data/'Q.bin',x.shape) if want_u else None
        vt=read_f32(data/'Vt.bin',x.shape) if want_v else None
        if want_u or want_v:
            require((np.fromfile(data/'Q_order.bin',dtype='i4').reshape(b,n)==np.arange(n)).all(),'order')
        if want_u and want_v:
            err=reference(x,s,u,vt)
            require(all(err[k]<5e-5 for k in ('u_orth_max','vt_orth_max','reconstruction_max')),
                    'inaccurate graph '+str(err))
        else:
            truth=np.linalg.svd(x[1:].astype(np.float64),compute_uv=False)
            err=dict(s_max=float(np.max(np.abs(s[1:]-truth)/truth)))
        require(err['s_max']<=1e-3,'inaccurate spectrum')
        require(not (data/'B_rot.bin').exists() and (data/'Q.bin').exists()==want_u
                and (data/'Vt.bin').exists()==want_v,'unexpected output')
        rec.update(accuracy=err,total_sweeps=run['stage3_total_sweeps'],
                   outputs={f.name:sha(f) for f in data.glob('*.bin') if f.name!='A_batch.bin'})
        record.write_text(json.dumps(rec,allow_nan=False,indent=2))
        print(name,err['s_max'],flush=True)
        return rec['outputs']['sigma.bin']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('binary','generator','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--cases',nargs='+',required=True,help='order x batch, e.g. 8x41 32x2')
    p.add_argument('--modes',nargs='+',choices=OUTPUTS,default=['withU','noU'])
    p.add_argument('--sort-rows',action='store_true')
    p.add_argument('--exponent',type=int,choices=(2,4,6,8),default=4)
    p.add_argument('--timeout',type=int,default=14400)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    spec=importlib.util.spec_from_file_location('gen_matrix_batch',a.generator)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    for case in a.cases:
        n,b=map(int,case.split('x'))
        sigmas=[run(a,g,n,b,mode) for mode in a.modes]
        require(len(set(sigmas))==1,'output choice changed spectrum')


if __name__=='__main__':
    main()
